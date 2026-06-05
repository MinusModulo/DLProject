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
        "id": "D0",
        "label": "c2_full_instrumental_target",
        "target_stems": None,
        "eta": 0.03,
        "max_ratio": 0.05,
        "until_t": 0.35,
        "lowband_energy": 1.0,
        "lowband_onset": 0.5,
        "accent": 0.0,
        "edge_weight": 0.0,
        "lowband_grad_only": False,
    },
    {
        "id": "D1",
        "label": "drums_lowband_edges_light",
        "target_stems": ["drums"],
        "eta": 0.03,
        "max_ratio": 0.05,
        "until_t": 0.35,
        "lowband_energy": 0.8,
        "lowband_onset": 0.3,
        "accent": 0.0,
        "edge_weight": 2.0,
        "lowband_grad_only": True,
    },
    {
        "id": "D2",
        "label": "drums_lowband_edges_medium",
        "target_stems": ["drums"],
        "eta": 0.04,
        "max_ratio": 0.06,
        "until_t": 0.40,
        "lowband_energy": 1.0,
        "lowband_onset": 0.5,
        "accent": 0.0,
        "edge_weight": 4.0,
        "lowband_grad_only": True,
    },
    {
        "id": "D3",
        "label": "drums_accent_edges_light",
        "target_stems": ["drums"],
        "eta": 0.05,
        "max_ratio": 0.08,
        "until_t": 0.40,
        "lowband_energy": 0.5,
        "lowband_onset": 0.0,
        "accent": 0.8,
        "edge_weight": 4.0,
        "lowband_grad_only": True,
    },
    {
        "id": "D4",
        "label": "drums_energy_edges_only",
        "target_stems": ["drums"],
        "eta": 0.03,
        "max_ratio": 0.05,
        "until_t": 0.35,
        "lowband_energy": 1.0,
        "lowband_onset": 0.0,
        "accent": 0.0,
        "edge_weight": 6.0,
        "lowband_grad_only": True,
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


def _guidance_stats(sample_dir: Path) -> dict:
    summary = read_json(sample_dir / "edit" / "edit_summary.json", {})
    for mode in (summary.get("modes", {}) if isinstance(summary, dict) else {}).values():
        debug = mode.get("guidance_debug", {}) if isinstance(mode, dict) else {}
        if debug:
            return {
                "mean_guidance_flow_ratio": debug.get("mean_guidance_flow_ratio", 0.0),
                "max_guidance_flow_ratio": debug.get("max_guidance_flow_ratio", 0.0),
                "mean_raw_guidance_flow_ratio": debug.get("mean_raw_guidance_flow_ratio", 0.0),
                "max_raw_guidance_flow_ratio": debug.get("max_raw_guidance_flow_ratio", 0.0),
            }
    return {
        "mean_guidance_flow_ratio": 0.0,
        "max_guidance_flow_ratio": 0.0,
        "mean_raw_guidance_flow_ratio": 0.0,
        "max_raw_guidance_flow_ratio": 0.0,
    }


def _write_csv(csv_path: Path, rows: list[dict]) -> None:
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
    out_root = ensure_dir(args.out_dir or session_dir / "drums_lowband_pull_2s")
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
        write_json(
            variant_dir / "variant_config.json",
            {
                **variant,
                "seed": args.seed,
                "n_timesteps": args.n_timesteps,
                "cfg": args.cfg_scale,
                "base_bpm": base_bpm,
                "rhythm_bpm": bpm,
                "rhythm_pattern": args.rhythm_pattern,
                "bar_offset_seconds": bar_offset_seconds,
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
                edit_modes=["ilvr_freedom"],
                ilvr_lambda_max=0.08,
                ilvr_lambda_min=0.01,
                ilvr_beta=1.5,
                ilvr_pull_until_t=0.5,
                freedom_normalize_guidance=True,
                freedom_eta=variant["eta"],
                freedom_eta_min=0.0,
                freedom_eta_schedule="cosine_down",
                freedom_guidance_max_ratio=variant["max_ratio"],
                freedom_energy_weight=0.0,
                freedom_lowband_energy_weight=variant["lowband_energy"],
                freedom_playback_edge_weight=variant["edge_weight"],
                freedom_playback_edge_alpha=2.0,
                freedom_edge_weight=0.0,
                freedom_lowband_onset_weight=variant["lowband_onset"],
                freedom_lowband_bins=32,
                freedom_lowband_onset_factor=2,
                freedom_accent_weight=variant["accent"],
                freedom_accent_quantile=0.80,
                freedom_accent_non_target_weight=0.03,
                freedom_target_space="x_hat",
                freedom_rhythm_loss="event",
                freedom_rhythm_bpm=bpm,
                freedom_rhythm_bar_offset_seconds=bar_offset_seconds,
                freedom_rhythm_pattern=args.rhythm_pattern,
                freedom_anti_silence_weight=0.1,
                freedom_until_t=variant["until_t"],
                freedom_lowband_grad_only=variant["lowband_grad_only"],
                freedom_target_stems=variant["target_stems"],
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
                "target_stems": ",".join(variant["target_stems"] or ["drums", "bass", "other"]),
                "eta": variant["eta"],
                "max_ratio": variant["max_ratio"],
                "edge_weight": variant["edge_weight"],
                "lowband_energy_weight": variant["lowband_energy"],
                "lowband_onset_weight": variant["lowband_onset"],
                "accent_weight": variant["accent"],
                "lowband_grad_only": variant["lowband_grad_only"],
                "aside_lowband_onset_corr": metric["aside_lowband_onset_corr"],
                "aside_rhythm_target_corr": metric["aside_rhythm_target_corr"],
                "aside_lowband_energy_corr": metric["aside_lowband_energy_corr"],
                "rms": metric["qa"]["rms"],
                "clipping_fraction": metric["qa"]["clipping_fraction"],
                "mostly_silence": bool(metric["qa"]["rms"] < 1e-4),
                "mixed_transition_mp3": str(variant_dir / "mixed_transition.mp3"),
                "generated_accompaniment_mp3": str(variant_dir / "generated_accompaniment.mp3"),
                "metrics_dir": str(variant_dir / "aside_rhythm_metrics"),
            }
            row.update(_guidance_stats(sample_dir))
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
    csv_path = out_root / "ranked_drums_pull_metrics.csv"
    _write_csv(csv_path, ranked)
    write_json(out_root / "experiment_summary.json", {"csv": str(csv_path), "rows": ranked})
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
