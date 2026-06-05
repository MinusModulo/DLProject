from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import _bootstrap  # noqa: F401
from vocalbridge.anyaccomp_backend import generate_anyaccomp
from vocalbridge.audio_io import ensure_dir, export_mp3, read_json, write_json
from vocalbridge.mix_master import mix_pair
from vocalbridge.rhythm_metrics import compute_aside_rhythm_metrics


VARIANTS = [
    {
        "id": "X0",
        "label": "ilvr_light_baseline",
        "edit_modes": ["ilvr"],
        "freedom_scale": 0.0,
        "freedom_normalize_guidance": False,
        "freedom_eta": 0.0,
        "freedom_rhythm_weight": 0.0,
        "freedom_target_space": "xt",
        "freedom_rhythm_loss": "mse",
        "freedom_rhythm_non_target_weight": 0.05,
        "freedom_until_t": 0.0,
    },
    {
        "id": "X1",
        "label": "xt_rhythm_mse_legacy",
        "edit_modes": ["ilvr_freedom"],
        "freedom_scale": 0.008,
        "freedom_normalize_guidance": False,
        "freedom_eta": 0.0,
        "freedom_rhythm_weight": 0.8,
        "freedom_target_space": "xt",
        "freedom_rhythm_loss": "mse",
        "freedom_rhythm_non_target_weight": 0.05,
        "freedom_until_t": 0.55,
    },
    {
        "id": "X2",
        "label": "xhat_rhythm_mse_light",
        "edit_modes": ["ilvr_freedom"],
        "freedom_scale": 0.005,
        "freedom_normalize_guidance": True,
        "freedom_eta": 0.10,
        "freedom_rhythm_weight": 1.0,
        "freedom_target_space": "x_hat",
        "freedom_rhythm_loss": "mse",
        "freedom_rhythm_non_target_weight": 0.05,
        "freedom_until_t": 0.55,
    },
    {
        "id": "X3",
        "label": "xhat_rhythm_mse_medium",
        "edit_modes": ["ilvr_freedom"],
        "freedom_scale": 0.010,
        "freedom_normalize_guidance": True,
        "freedom_eta": 0.25,
        "freedom_rhythm_weight": 2.0,
        "freedom_target_space": "x_hat",
        "freedom_rhythm_loss": "mse",
        "freedom_rhythm_non_target_weight": 0.05,
        "freedom_until_t": 0.55,
    },
    {
        "id": "X4",
        "label": "xhat_rhythm_event_light",
        "edit_modes": ["ilvr_freedom"],
        "freedom_scale": 0.006,
        "freedom_normalize_guidance": True,
        "freedom_eta": 0.25,
        "freedom_rhythm_weight": 1.0,
        "freedom_target_space": "x_hat",
        "freedom_rhythm_loss": "event",
        "freedom_rhythm_non_target_weight": 0.05,
        "freedom_until_t": 0.55,
    },
    {
        "id": "X5",
        "label": "xhat_rhythm_event_medium",
        "edit_modes": ["ilvr_freedom"],
        "freedom_scale": 0.012,
        "freedom_normalize_guidance": True,
        "freedom_eta": 0.50,
        "freedom_rhythm_weight": 2.0,
        "freedom_target_space": "x_hat",
        "freedom_rhythm_loss": "event",
        "freedom_rhythm_non_target_weight": 0.05,
        "freedom_until_t": 0.55,
    },
    {
        "id": "X6",
        "label": "xhat_rhythm_event_strong_safe",
        "edit_modes": ["ilvr_freedom"],
        "freedom_scale": 0.018,
        "freedom_normalize_guidance": True,
        "freedom_eta": 0.75,
        "freedom_rhythm_weight": 3.0,
        "freedom_target_space": "x_hat",
        "freedom_rhythm_loss": "event",
        "freedom_rhythm_non_target_weight": 0.10,
        "freedom_until_t": 0.50,
    },
]


def _copy_candidate_inputs(src: Path, dst: Path) -> None:
    ensure_dir(dst)
    for name in ("metadata.json", "A_phrase.wav", "B_phrase.wav", "stitched_vocal.wav", "beat_grid.json", "click_track.wav"):
        src_path = src / name
        if src_path.exists():
            shutil.copy2(src_path, dst / name)


def _read_bpm(session_dir: Path, fallback: float = 120.0) -> float:
    beat = read_json(session_dir / "beat" / "A_beats.json", {})
    try:
        return float(beat.get("bpm", fallback))
    except Exception:
        return fallback


def _read_a_middle_beat_offset(session_dir: Path, source_candidate: Path, left_prompt_seconds: float, bpm: float) -> float:
    metadata = read_json(source_candidate / "metadata.json", {})
    a_phrase = metadata.get("A_phrase", {}) if isinstance(metadata, dict) else {}
    a_start = float(a_phrase.get("start", 0.0))
    middle_start_abs = a_start + max(0.0, float(left_prompt_seconds))
    beat = read_json(session_dir / "beat" / "A_beats.json", {})
    beats = [float(x) for x in beat.get("beat_times", [])]
    if not beats:
        return 0.0
    beat_seconds = 60.0 / max(float(bpm), 1e-6)
    candidates = [t - middle_start_abs for t in beats if t >= middle_start_abs - 1e-6]
    if candidates:
        offset = candidates[0]
    else:
        before = [t for t in beats if t < middle_start_abs]
        offset = (before[-1] - middle_start_abs) if before else 0.0
    while offset < 0:
        offset += beat_seconds
    while offset >= beat_seconds:
        offset -= beat_seconds
    return float(offset)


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
    p.add_argument("--left-prompt-seconds", type=float, default=2.0)
    p.add_argument("--right-prompt-seconds", type=float, default=2.0)
    p.add_argument("--rhythm-bpm", type=float, default=None)
    p.add_argument("--rhythm-tempo-mode", default="original", choices=["original", "half"])
    p.add_argument("--rhythm-pattern", default="0,1,2,3")
    p.add_argument("--bar-offset-seconds", type=float, default=None)
    p.add_argument("--no-fallback", action="store_true")
    p.add_argument("--normalize-guidance", action="store_true", help="force eta-normalized guidance for all non-baseline variants")
    args = p.parse_args()

    session_dir = Path(args.session)
    source_candidate = Path(args.source_candidate)
    if not source_candidate.is_absolute():
        source_candidate = session_dir / source_candidate
    out_root = ensure_dir(args.out_dir or session_dir / "xhat_rhythm_guidance_da_da_da_da_2s")
    base_bpm = float(args.rhythm_bpm if args.rhythm_bpm is not None else _read_bpm(session_dir))
    bpm = base_bpm * (0.5 if args.rhythm_tempo_mode == "half" else 1.0)
    bar_offset_seconds = (
        float(args.bar_offset_seconds)
        if args.bar_offset_seconds is not None
        else _read_a_middle_beat_offset(session_dir, source_candidate, args.left_prompt_seconds, bpm)
    )

    rows = []
    samples = []
    for variant in VARIANTS:
        variant_dir = ensure_dir(out_root / f"{variant['id']}_{variant['label']}")
        _copy_candidate_inputs(source_candidate, variant_dir)
        sample_dir = ensure_dir(variant_dir / "sample_00")
        config = {
            **variant,
            "normalize_guidance_override": args.normalize_guidance,
            "seed": args.seed,
            "n_timesteps": args.n_timesteps,
            "cfg": args.cfg_scale,
            "left_prompt_seconds": args.left_prompt_seconds,
            "right_prompt_seconds": args.right_prompt_seconds,
            "freedom_rhythm_bpm": bpm,
            "base_bpm": base_bpm,
            "rhythm_tempo_mode": args.rhythm_tempo_mode,
            "freedom_rhythm_pattern": args.rhythm_pattern,
            "freedom_rhythm_bar_offset_seconds": bar_offset_seconds,
            "ilvr": {"lambda_max": 0.08, "lambda_min": 0.01, "beta": 1.5, "pull_until_t": 0.5},
        }
        write_json(variant_dir / "variant_config.json", config)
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
                edit_modes=variant["edit_modes"],
                ilvr_lambda_max=0.08,
                ilvr_lambda_min=0.01,
                ilvr_beta=1.5,
                ilvr_pull_until_t=0.5,
                freedom_scale=variant["freedom_scale"],
                freedom_normalize_guidance=(args.normalize_guidance or variant["freedom_normalize_guidance"]),
                freedom_eta=variant["freedom_eta"],
                freedom_energy_weight=0.1,
                freedom_edge_weight=0.05,
                freedom_beat_weight=0.0,
                freedom_lowband_onset_weight=0.0,
                freedom_lowband_bins=32,
                freedom_lowband_onset_factor=2,
                freedom_rhythm_weight=variant["freedom_rhythm_weight"],
                freedom_target_space=variant["freedom_target_space"],
                freedom_rhythm_loss=variant["freedom_rhythm_loss"],
                freedom_rhythm_non_target_weight=variant["freedom_rhythm_non_target_weight"],
                freedom_rhythm_bpm=bpm,
                freedom_rhythm_bar_offset_seconds=bar_offset_seconds,
                freedom_rhythm_pattern=args.rhythm_pattern,
                freedom_rhythm_width_frames=1.5,
                freedom_anti_silence_weight=0.1,
                freedom_until_t=variant["freedom_until_t"],
                left_prompt_seconds=args.left_prompt_seconds,
                right_prompt_seconds=args.right_prompt_seconds,
            )
            mix_pair(variant_dir / "stitched_vocal.wav", sample_dir / "accompaniment.wav", sample_dir)
            shutil.copy2(sample_dir / "mixed_preview.mp3", variant_dir / "mixed_transition.mp3")
            export_mp3(sample_dir / "accompaniment.wav", variant_dir / "generated_accompaniment.mp3")
            metric = compute_aside_rhythm_metrics(
                sample_dir,
                variant_dir / "aside_rhythm_metrics",
                prompt_seconds=args.left_prompt_seconds,
                bpm=bpm,
                rhythm_pattern=args.rhythm_pattern,
                bar_offset_seconds=bar_offset_seconds,
                low_bins=16,
            )
            row = {
                "id": variant["id"],
                "label": variant["label"],
                "status": meta.get("status", "ok"),
                "target_space": variant["freedom_target_space"],
                "rhythm_loss": variant["freedom_rhythm_loss"],
                "freedom_scale": variant["freedom_scale"],
                "freedom_normalize_guidance": args.normalize_guidance or variant["freedom_normalize_guidance"],
                "freedom_eta": variant["freedom_eta"],
                "freedom_rhythm_weight": variant["freedom_rhythm_weight"],
                "aside_rhythm_target_corr": metric["aside_rhythm_target_corr"],
                "aside_lowband_onset_corr": metric["aside_lowband_onset_corr"],
                "aside_lowband_energy_corr": metric["aside_lowband_energy_corr"],
                "aside_peak_mean_abs_error_seconds": metric["aside_peak_mean_abs_error_seconds"],
                "rms": metric["qa"]["rms"],
                "clipping_fraction": metric["qa"]["clipping_fraction"],
                "mostly_silence": bool(metric["qa"]["rms"] < 1e-4),
                "mixed_transition_mp3": str(variant_dir / "mixed_transition.mp3"),
                "metrics_dir": str(variant_dir / "aside_rhythm_metrics"),
            }
            samples.append(str(sample_dir))
        except Exception as exc:
            row = {
                "id": variant["id"],
                "label": variant["label"],
                "status": "failed",
                "target_space": variant["freedom_target_space"],
                "rhythm_loss": variant["freedom_rhythm_loss"],
                "freedom_scale": variant["freedom_scale"],
                "freedom_rhythm_weight": variant["freedom_rhythm_weight"],
                "reason": str(exc),
            }
        rows.append(row)

    csv_path = out_root / "ranked_xhat_rhythm_metrics.csv"
    ok_rows = [r for r in rows if r.get("status") != "failed"]
    ranked = sorted(ok_rows, key=lambda r: float(r.get("aside_rhythm_target_corr", 0.0)), reverse=True)
    failed = [r for r in rows if r.get("status") == "failed"]
    output_rows = ranked + failed
    if output_rows:
        fieldnames = sorted({k for row in output_rows for k in row.keys()})
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(output_rows)
    write_json(
        out_root / "experiment_summary.json",
        {
            "session": str(session_dir),
            "source_candidate": str(source_candidate),
            "bpm": bpm,
            "base_bpm": base_bpm,
            "rhythm_tempo_mode": args.rhythm_tempo_mode,
            "rhythm_pattern": args.rhythm_pattern,
            "bar_offset_seconds": bar_offset_seconds,
            "csv": str(csv_path),
            "rows": output_rows,
            "sample_dirs": samples,
        },
    )
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
