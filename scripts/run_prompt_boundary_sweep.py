from __future__ import annotations

import argparse
import csv
import importlib.util
import shutil
from pathlib import Path

import _bootstrap  # noqa: F401
from vocalbridge.anyaccomp_backend import generate_anyaccomp
from vocalbridge.audio_io import ensure_dir, export_mp3, read_json, write_json
from vocalbridge.mix_master import mix_pair
from vocalbridge.rhythm_metrics import compute_aside_rhythm_metrics


_SEGMENT_METRICS_PATH = Path(__file__).resolve().parent / "08d_compute_segment_rhythm_metrics.py"
_SEGMENT_SPEC = importlib.util.spec_from_file_location("segment_rhythm_metrics", _SEGMENT_METRICS_PATH)
if _SEGMENT_SPEC is None or _SEGMENT_SPEC.loader is None:
    raise ImportError(f"Could not load {_SEGMENT_METRICS_PATH}")
_SEGMENT_MODULE = importlib.util.module_from_spec(_SEGMENT_SPEC)
_SEGMENT_SPEC.loader.exec_module(_SEGMENT_MODULE)
compute_segment_metrics = _SEGMENT_MODULE.compute_segment_metrics


def _copy_candidate_inputs(src: Path, dst: Path) -> None:
    ensure_dir(dst)
    for name in ("metadata.json", "A_phrase.wav", "B_phrase.wav", "stitched_vocal.wav", "beat_grid.json", "click_track.wav"):
        src_path = src / name
        if src_path.exists():
            shutil.copy2(src_path, dst / name)


def _label_seconds(value: float) -> str:
    return f"{value:.2f}".replace(".", "p")


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = sorted({k for row in rows for k in row})
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", default="outputs/sessions/jishou_jounetsu_blank_sweep_20260531_224858")
    p.add_argument("--source-candidate", default="candidates/cand_gap_0p00s")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--anyaccomp-root", default=None)
    p.add_argument("--n-timesteps", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cfg-scale", type=float, default=3.0)
    p.add_argument("--left-values", nargs="+", type=float, default=[1.50, 1.77, 2.00, 2.25, 2.50])
    p.add_argument("--right-values", nargs="+", type=float, default=[2.00])
    p.add_argument("--no-fallback", action="store_true")
    args = p.parse_args()

    session_dir = Path(args.session)
    source_candidate = Path(args.source_candidate)
    if not source_candidate.is_absolute():
        source_candidate = session_dir / source_candidate
    out_root = ensure_dir(args.out_dir or session_dir / "prompt_boundary_sweep_prompt_only")
    rows = []

    for left in args.left_values:
        for right in args.right_values:
            label = f"L{_label_seconds(left)}_R{_label_seconds(right)}"
            variant_dir = ensure_dir(out_root / label)
            _copy_candidate_inputs(source_candidate, variant_dir)
            sample_dir = ensure_dir(variant_dir / "sample_00")
            write_json(
                variant_dir / "variant_config.json",
                {
                    "label": label,
                    "mode": "prompt_only_no_ilvr_no_freedom",
                    "seed": args.seed,
                    "n_timesteps": args.n_timesteps,
                    "cfg": args.cfg_scale,
                    "left_prompt_seconds": left,
                    "right_prompt_seconds": right,
                },
            )
            try:
                meta = generate_anyaccomp(
                    variant_dir / "stitched_vocal.wav",
                    sample_dir,
                    seed=args.seed,
                    anyaccomp_root=args.anyaccomp_root,
                    device=args.device,
                    n_timesteps=args.n_timesteps,
                    cfg=args.cfg_scale,
                    fallback_on_error=not args.no_fallback,
                    edit_modes=["none"],
                    left_prompt_seconds=left,
                    right_prompt_seconds=right,
                )
                mix_pair(variant_dir / "stitched_vocal.wav", sample_dir / "accompaniment.wav", sample_dir)
                shutil.copy2(sample_dir / "mixed_preview.mp3", variant_dir / "mixed_transition.mp3")
                export_mp3(sample_dir / "accompaniment.wav", variant_dir / "generated_accompaniment.mp3")
                aside = compute_aside_rhythm_metrics(
                    sample_dir,
                    variant_dir / "aside_rhythm_metrics",
                    prompt_seconds=left,
                    bpm=58.72691761363637,
                    rhythm_pattern="0,1,2,3",
                    bar_offset_seconds=0.0,
                    low_bins=16,
                )
                seg = compute_segment_metrics(
                    sample_dir,
                    variant_dir / "segment_metrics",
                    left_prompt_seconds=left,
                    right_prompt_seconds=right,
                    b_start_window_seconds=5.0,
                    low_bins=16,
                )
                b_start = seg["segments"]["B_start"]
                b_mid = seg["segments"]["B_mid"]
                row = {
                    "label": label,
                    "status": meta.get("status", "ok"),
                    "left_prompt_seconds": left,
                    "right_prompt_seconds": right,
                    "aside_energy_corr": aside["aside_lowband_energy_corr"],
                    "aside_onset_corr": aside["aside_lowband_onset_corr"],
                    "aside_rms": aside["qa"]["rms"],
                    "b_start_energy_corr": b_start["lowband_energy_corr"],
                    "b_start_onset_corr": b_start["lowband_onset_corr"],
                    "b_start_rms": b_start["rms"],
                    "b_mid_energy_corr": b_mid["lowband_energy_corr"],
                    "b_mid_onset_corr": b_mid["lowband_onset_corr"],
                    "b_mid_rms": b_mid["rms"],
                    "mixed_transition_mp3": str(variant_dir / "mixed_transition.mp3"),
                    "generated_accompaniment_mp3": str(variant_dir / "generated_accompaniment.mp3"),
                }
            except Exception as exc:
                row = {
                    "label": label,
                    "status": "failed",
                    "left_prompt_seconds": left,
                    "right_prompt_seconds": right,
                    "reason": str(exc),
                }
            rows.append(row)

    ranked = sorted(
        rows,
        key=lambda r: (
            r.get("status") == "ok",
            float(r.get("aside_energy_corr", -999.0)) + float(r.get("b_start_energy_corr", -999.0)),
            float(r.get("aside_onset_corr", -999.0)) + float(r.get("b_start_onset_corr", -999.0)),
        ),
        reverse=True,
    )
    csv_path = out_root / "ranked_prompt_boundary_sweep.csv"
    _write_csv(csv_path, ranked)
    write_json(out_root / "experiment_summary.json", {"csv": str(csv_path), "rows": ranked})
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
