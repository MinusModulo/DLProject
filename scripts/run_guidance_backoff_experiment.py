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
        "id": "B0",
        "label": "ilvr_light_baseline",
        "edit_modes": ["ilvr"],
        "freedom_eta": 0.0,
        "freedom_guidance_max_ratio": 0.0,
        "freedom_lowband_energy_weight": 0.0,
        "freedom_accent_weight": 0.0,
        "freedom_lowband_onset_weight": 0.0,
        "freedom_rhythm_weight": 0.0,
        "freedom_lowband_grad_only": False,
    },
    {
        "id": "B1",
        "label": "accent_tiny_energy_clamped",
        "edit_modes": ["ilvr_freedom"],
        "freedom_eta": 0.03,
        "freedom_guidance_max_ratio": 0.05,
        "freedom_lowband_energy_weight": 0.5,
        "freedom_accent_weight": 0.6,
        "freedom_lowband_onset_weight": 0.0,
        "freedom_rhythm_weight": 0.0,
        "freedom_lowband_grad_only": False,
    },
    {
        "id": "B2",
        "label": "accent_light_energy_clamped",
        "edit_modes": ["ilvr_freedom"],
        "freedom_eta": 0.05,
        "freedom_guidance_max_ratio": 0.08,
        "freedom_lowband_energy_weight": 0.5,
        "freedom_accent_weight": 0.8,
        "freedom_lowband_onset_weight": 0.0,
        "freedom_rhythm_weight": 0.0,
        "freedom_lowband_grad_only": False,
    },
    {
        "id": "B3",
        "label": "accent_medium_energy_clamped",
        "edit_modes": ["ilvr_freedom"],
        "freedom_eta": 0.08,
        "freedom_guidance_max_ratio": 0.10,
        "freedom_lowband_energy_weight": 1.0,
        "freedom_accent_weight": 1.0,
        "freedom_lowband_onset_weight": 0.0,
        "freedom_rhythm_weight": 0.0,
        "freedom_lowband_grad_only": False,
    },
    {
        "id": "B4",
        "label": "continuous_lowband_backoff",
        "edit_modes": ["ilvr_freedom"],
        "freedom_eta": 0.03,
        "freedom_guidance_max_ratio": 0.05,
        "freedom_lowband_energy_weight": 1.0,
        "freedom_accent_weight": 0.0,
        "freedom_lowband_onset_weight": 0.5,
        "freedom_rhythm_weight": 0.0,
        "freedom_lowband_grad_only": False,
    },
    {
        "id": "B5",
        "label": "halfbeat_rhythm_conservative",
        "edit_modes": ["ilvr_freedom"],
        "freedom_eta": 0.03,
        "freedom_guidance_max_ratio": 0.05,
        "freedom_lowband_energy_weight": 1.0,
        "freedom_accent_weight": 0.0,
        "freedom_lowband_onset_weight": 0.0,
        "freedom_rhythm_weight": 0.5,
        "freedom_lowband_grad_only": False,
    },
    {
        "id": "B6",
        "label": "accent_light_lowband_grad_only",
        "edit_modes": ["ilvr_freedom"],
        "freedom_eta": 0.05,
        "freedom_guidance_max_ratio": 0.08,
        "freedom_lowband_energy_weight": 0.5,
        "freedom_accent_weight": 0.8,
        "freedom_lowband_onset_weight": 0.0,
        "freedom_rhythm_weight": 0.0,
        "freedom_lowband_grad_only": True,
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
    beats = [float(x) for x in beat.get("beat_times", []) or beat.get("beats", [])]
    if not beats:
        return 0.0
    beat_seconds = 60.0 / max(float(bpm), 1e-6)
    candidates = [t - middle_start_abs for t in beats if t >= middle_start_abs - 1e-6]
    offset = candidates[0] if candidates else 0.0
    while offset < 0:
        offset += beat_seconds
    while offset >= beat_seconds:
        offset -= beat_seconds
    return float(offset)


def _write_rows(csv_path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = sorted({k for row in rows for k in row.keys()})
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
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
    p.add_argument("--left-prompt-seconds", type=float, default=2.0)
    p.add_argument("--right-prompt-seconds", type=float, default=2.0)
    p.add_argument("--rhythm-bpm", type=float, default=None)
    p.add_argument("--rhythm-tempo-mode", default="half", choices=["original", "half"])
    p.add_argument("--rhythm-pattern", default="0,1,2,3")
    p.add_argument("--bar-offset-seconds", type=float, default=None)
    p.add_argument("--no-fallback", action="store_true")
    args = p.parse_args()

    session_dir = Path(args.session)
    source_candidate = Path(args.source_candidate)
    if not source_candidate.is_absolute():
        source_candidate = session_dir / source_candidate
    out_root = ensure_dir(args.out_dir or session_dir / "xhat_guidance_backoff_listenable_2s")
    base_bpm = float(args.rhythm_bpm if args.rhythm_bpm is not None else _read_bpm(session_dir))
    bpm = base_bpm * (0.5 if args.rhythm_tempo_mode == "half" else 1.0)
    bar_offset_seconds = (
        float(args.bar_offset_seconds)
        if args.bar_offset_seconds is not None
        else _read_a_middle_beat_offset(session_dir, source_candidate, args.left_prompt_seconds, bpm)
    )

    rows = []
    for variant in VARIANTS:
        variant_dir = ensure_dir(out_root / f"{variant['id']}_{variant['label']}")
        _copy_candidate_inputs(source_candidate, variant_dir)
        sample_dir = ensure_dir(variant_dir / "sample_00")
        config = {
            **variant,
            "seed": args.seed,
            "n_timesteps": args.n_timesteps,
            "cfg": args.cfg_scale,
            "left_prompt_seconds": args.left_prompt_seconds,
            "right_prompt_seconds": args.right_prompt_seconds,
            "base_bpm": base_bpm,
            "rhythm_bpm": bpm,
            "rhythm_tempo_mode": args.rhythm_tempo_mode,
            "rhythm_pattern": args.rhythm_pattern,
            "bar_offset_seconds": bar_offset_seconds,
            "guidance": {
                "target_space": "x_hat",
                "eta_schedule": "cosine_down",
                "eta_min": 0.0,
                "until_t": 0.40,
                "normalize_guidance": True,
            },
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
                freedom_scale=0.0,
                freedom_normalize_guidance=True,
                freedom_eta=variant["freedom_eta"],
                freedom_eta_min=0.0,
                freedom_eta_schedule="cosine_down",
                freedom_guidance_max_ratio=variant["freedom_guidance_max_ratio"],
                freedom_energy_weight=0.02,
                freedom_lowband_energy_weight=variant["freedom_lowband_energy_weight"],
                freedom_edge_weight=0.03,
                freedom_beat_weight=0.0,
                freedom_lowband_onset_weight=variant["freedom_lowband_onset_weight"],
                freedom_lowband_bins=32,
                freedom_lowband_onset_factor=2,
                freedom_accent_weight=variant["freedom_accent_weight"],
                freedom_accent_quantile=0.80,
                freedom_accent_non_target_weight=0.03,
                freedom_rhythm_weight=variant["freedom_rhythm_weight"],
                freedom_target_space="x_hat",
                freedom_rhythm_loss="event",
                freedom_rhythm_non_target_weight=0.05,
                freedom_rhythm_bpm=bpm,
                freedom_rhythm_bar_offset_seconds=bar_offset_seconds,
                freedom_rhythm_pattern=args.rhythm_pattern,
                freedom_rhythm_width_frames=1.5,
                freedom_anti_silence_weight=0.1,
                freedom_until_t=0.40,
                freedom_lowband_grad_only=variant["freedom_lowband_grad_only"],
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
                "eta": variant["freedom_eta"],
                "max_ratio": variant["freedom_guidance_max_ratio"],
                "lowband_energy_weight": variant["freedom_lowband_energy_weight"],
                "accent_weight": variant["freedom_accent_weight"],
                "lowband_onset_weight": variant["freedom_lowband_onset_weight"],
                "rhythm_weight": variant["freedom_rhythm_weight"],
                "lowband_grad_only": variant["freedom_lowband_grad_only"],
                "aside_lowband_onset_corr": metric["aside_lowband_onset_corr"],
                "aside_rhythm_target_corr": metric["aside_rhythm_target_corr"],
                "aside_lowband_energy_corr": metric["aside_lowband_energy_corr"],
                "aside_peak_mean_abs_error_seconds": metric["aside_peak_mean_abs_error_seconds"],
                "rms": metric["qa"]["rms"],
                "clipping_fraction": metric["qa"]["clipping_fraction"],
                "mostly_silence": bool(metric["qa"]["rms"] < 1e-4),
                "mixed_transition_mp3": str(variant_dir / "mixed_transition.mp3"),
                "generated_accompaniment_mp3": str(variant_dir / "generated_accompaniment.mp3"),
                "metrics_dir": str(variant_dir / "aside_rhythm_metrics"),
            }
        except Exception as exc:
            row = {"id": variant["id"], "label": variant["label"], "status": "failed", "reason": str(exc)}
        rows.append(row)

    ranked = sorted(
        rows,
        key=lambda r: (
            not bool(r.get("mostly_silence", False)),
            float(r.get("aside_lowband_energy_corr", -999.0)),
            float(r.get("aside_lowband_onset_corr", -999.0)),
        ),
        reverse=True,
    )
    csv_path = out_root / "ranked_backoff_metrics.csv"
    _write_rows(csv_path, ranked)
    write_json(
        out_root / "experiment_summary.json",
        {
            "csv": str(csv_path),
            "rows": ranked,
            "selection_note": "Ranked by non-silence, init low-band energy correlation, then init low-band onset correlation; listening remains authoritative.",
        },
    )
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
