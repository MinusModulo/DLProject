from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from vocalbridge.anyaccomp_backend import generate_anyaccomp
from vocalbridge.audio_io import ensure_dir, export_mp3, normalize_peak, read_audio, read_json, write_audio, write_json
from vocalbridge.mix_master import mix_pair
from vocalbridge.rhythm_metrics import _lowband_onset, compute_aside_rhythm_metrics


VARIANTS = [
    {
        "id": "A0",
        "label": "ilvr_light_baseline",
        "edit_modes": ["ilvr"],
        "freedom_scale": 0.0,
        "freedom_normalize_guidance": False,
        "freedom_eta": 0.0,
        "freedom_accent_weight": 0.0,
        "freedom_lowband_onset_weight": 0.0,
    },
    {
        "id": "A1",
        "label": "xhat_accent_light",
        "edit_modes": ["ilvr_freedom"],
        "freedom_scale": 0.006,
        "freedom_normalize_guidance": True,
        "freedom_eta": 0.10,
        "freedom_accent_weight": 0.8,
        "freedom_lowband_onset_weight": 0.0,
    },
    {
        "id": "A2",
        "label": "xhat_accent_medium",
        "edit_modes": ["ilvr_freedom"],
        "freedom_scale": 0.012,
        "freedom_normalize_guidance": True,
        "freedom_eta": 0.25,
        "freedom_accent_weight": 1.5,
        "freedom_lowband_onset_weight": 0.0,
    },
    {
        "id": "A3",
        "label": "xhat_accent_strong_safe",
        "edit_modes": ["ilvr_freedom"],
        "freedom_scale": 0.018,
        "freedom_normalize_guidance": True,
        "freedom_eta": 0.50,
        "freedom_accent_weight": 2.5,
        "freedom_lowband_onset_weight": 0.0,
    },
    {
        "id": "A4",
        "label": "xhat_continuous_lowband_onset",
        "edit_modes": ["ilvr_freedom"],
        "freedom_scale": 0.010,
        "freedom_normalize_guidance": True,
        "freedom_eta": 0.25,
        "freedom_accent_weight": 0.0,
        "freedom_lowband_onset_weight": 1.2,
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


def _accent_click(candidate_dir: Path, out_dir: Path, prompt_seconds: float, quantile: float, min_gap_seconds: float) -> dict:
    ensure_dir(out_dir)
    vocal, sr = read_audio(candidate_dir / "stitched_vocal.wav", target_sr=44100)
    init_path = candidate_dir / "sample_00" / "edit" / "init_audio.wav"
    if not init_path.exists():
        # Fallback to a previous baseline sample if the candidate copy does not have init audio yet.
        candidates = sorted(candidate_dir.glob("sample_*/edit/init_audio.wav"))
        init_path = candidates[0] if candidates else init_path
    if not init_path.exists():
        raise FileNotFoundError(f"missing init audio for accent click: {init_path}")
    init_audio, _ = read_audio(init_path, target_sr=sr, mono=True)
    meta = read_json(candidate_dir / "metadata.json", {})
    a = meta.get("A_phrase", {}) if isinstance(meta, dict) else {}
    a_duration = max(0.5, float(a.get("duration", 15.0)))
    start_s = max(0.0, float(prompt_seconds))
    end_s = min(a_duration, len(init_audio) / sr)
    i0 = int(round(start_s * sr))
    i1 = int(round(end_s * sr))
    times, _energy, onset = _lowband_onset(init_audio[i0:i1], sr, low_bins=16)
    thresh = float(np.quantile(onset, min(max(quantile, 0.0), 0.99))) if len(onset) else 0.0
    peak_indices = np.where(onset >= thresh)[0]
    selected: list[int] = []
    min_gap = max(1, int(round(float(min_gap_seconds) / 0.02)))
    for idx in peak_indices[np.argsort(onset[peak_indices])[::-1]] if len(peak_indices) else []:
        if all(abs(int(idx) - prev) >= min_gap for prev in selected):
            selected.append(int(idx))
    selected = sorted(selected)
    click = np.zeros((len(vocal), 1), dtype=np.float32)
    click_times = []
    for idx in selected:
        t = start_s + float(times[idx])
        if t < start_s or t > end_s:
            continue
        click_times.append(t)
        pos = int(round(t * sr))
        n = int(round(0.045 * sr))
        if pos >= len(click):
            continue
        m = min(n, len(click) - pos)
        env = np.exp(-np.linspace(0, 5, m, dtype=np.float32))[:, None]
        tone = np.sin(2 * np.pi * 880 * np.arange(m, dtype=np.float32) / sr)[:, None]
        click[pos : pos + m] += 0.45 * tone * env
    click = normalize_peak(click, 0.75)
    click_audio = np.repeat(click, vocal.shape[1], axis=1) if vocal.shape[1] > 1 else click
    mixed = normalize_peak(vocal * 0.75 + click_audio, 0.95)
    write_audio(out_dir / "accent_click_only.wav", click_audio, sr)
    write_audio(out_dir / "accent_click_over_stitched_vocal.wav", mixed, sr)
    export_mp3(out_dir / "accent_click_only.wav", out_dir / "accent_click_only.mp3")
    export_mp3(out_dir / "accent_click_over_stitched_vocal.wav", out_dir / "accent_click_over_stitched_vocal.mp3")
    meta_out = {
        "source": str(init_path),
        "prompt_seconds": prompt_seconds,
        "quantile": quantile,
        "min_gap_seconds": min_gap_seconds,
        "a_side_window": [start_s, end_s],
        "click_times": click_times,
    }
    write_json(out_dir / "accent_target_metadata.json", meta_out)
    return meta_out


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
    p.add_argument("--accent-quantile", type=float, default=0.80)
    p.add_argument("--accent-min-gap-seconds", type=float, default=0.35)
    p.add_argument("--no-fallback", action="store_true")
    args = p.parse_args()

    session_dir = Path(args.session)
    source_candidate = Path(args.source_candidate)
    if not source_candidate.is_absolute():
        source_candidate = session_dir / source_candidate
    out_root = ensure_dir(args.out_dir or session_dir / "xhat_accent_guidance_2s")
    bpm = _read_bpm(session_dir)

    # Use the source candidate's existing baseline init audio to create a target click before variants are generated.
    click_meta = _accent_click(source_candidate, out_root / "accent_target_click", args.left_prompt_seconds, args.accent_quantile, args.accent_min_gap_seconds)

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
                "left_prompt_seconds": args.left_prompt_seconds,
                "right_prompt_seconds": args.right_prompt_seconds,
                "accent_quantile": args.accent_quantile,
                "accent_min_gap_seconds": args.accent_min_gap_seconds,
                "freedom_normalize_guidance": variant["freedom_normalize_guidance"],
                "freedom_eta": variant["freedom_eta"],
                "accent_click": click_meta,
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
                edit_modes=variant["edit_modes"],
                ilvr_lambda_max=0.08,
                ilvr_lambda_min=0.01,
                ilvr_beta=1.5,
                ilvr_pull_until_t=0.5,
                freedom_scale=variant["freedom_scale"],
                freedom_normalize_guidance=variant["freedom_normalize_guidance"],
                freedom_eta=variant["freedom_eta"],
                freedom_energy_weight=0.05,
                freedom_edge_weight=0.03,
                freedom_beat_weight=0.0,
                freedom_lowband_onset_weight=variant["freedom_lowband_onset_weight"],
                freedom_lowband_bins=32,
                freedom_lowband_onset_factor=2,
                freedom_accent_weight=variant["freedom_accent_weight"],
                freedom_accent_quantile=args.accent_quantile,
                freedom_accent_non_target_weight=0.05,
                freedom_target_space="x_hat",
                freedom_rhythm_loss="event",
                freedom_rhythm_weight=0.0,
                freedom_rhythm_bpm=bpm,
                freedom_rhythm_pattern="0,1,2,3",
                freedom_rhythm_bar_offset_seconds=0.0,
                freedom_anti_silence_weight=0.1,
                freedom_until_t=0.55,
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
                rhythm_pattern="0,1,2,3",
                low_bins=16,
            )
            row = {
                "id": variant["id"],
                "label": variant["label"],
                "status": meta.get("status", "ok"),
                "freedom_scale": variant["freedom_scale"],
                "freedom_normalize_guidance": variant["freedom_normalize_guidance"],
                "freedom_eta": variant["freedom_eta"],
                "freedom_accent_weight": variant["freedom_accent_weight"],
                "freedom_lowband_onset_weight": variant["freedom_lowband_onset_weight"],
                "aside_lowband_onset_corr": metric["aside_lowband_onset_corr"],
                "aside_lowband_energy_corr": metric["aside_lowband_energy_corr"],
                "aside_peak_mean_abs_error_seconds": metric["aside_peak_mean_abs_error_seconds"],
                "rms": metric["qa"]["rms"],
                "clipping_fraction": metric["qa"]["clipping_fraction"],
                "mostly_silence": bool(metric["qa"]["rms"] < 1e-4),
                "mixed_transition_mp3": str(variant_dir / "mixed_transition.mp3"),
                "metrics_dir": str(variant_dir / "aside_rhythm_metrics"),
            }
        except Exception as exc:
            row = {
                "id": variant["id"],
                "label": variant["label"],
                "status": "failed",
                "reason": str(exc),
            }
        rows.append(row)

    output_rows = sorted(rows, key=lambda r: float(r.get("aside_lowband_onset_corr", -999.0)), reverse=True)
    csv_path = out_root / "ranked_accent_metrics.csv"
    if output_rows:
        fieldnames = sorted({k for row in output_rows for k in row.keys()})
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(output_rows)
    write_json(out_root / "experiment_summary.json", {"csv": str(csv_path), "rows": output_rows, "accent_click": click_meta})
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
