from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from vocalbridge.anyaccomp_backend import generate_anyaccomp
from vocalbridge.audio_io import audio_stats, cut_audio, ensure_dir, export_mp3, normalize_peak, read_audio, read_json, write_audio, write_json
from vocalbridge.mix_master import mix_pair
from vocalbridge.vocal_cleanup import cleaned_vocal_path


ILVR_PRESETS = [
    {
        "id": "P0",
        "label": "prompt_only_no_ilvr",
        "edit_modes": ["none"],
        "lambda_max": 0.0,
        "lambda_min": 0.0,
        "beta": 1.5,
        "pull_until_t": 0.0,
    },
    {
        "id": "P1",
        "label": "ilvr_light",
        "edit_modes": ["ilvr"],
        "lambda_max": 0.08,
        "lambda_min": 0.01,
        "beta": 1.5,
        "pull_until_t": 0.5,
    },
    {
        "id": "P2",
        "label": "ilvr_medium",
        "edit_modes": ["ilvr"],
        "lambda_max": 0.15,
        "lambda_min": 0.02,
        "beta": 1.2,
        "pull_until_t": 0.6,
    },
    {
        "id": "P3",
        "label": "ilvr_strong",
        "edit_modes": ["ilvr"],
        "lambda_max": 0.25,
        "lambda_min": 0.04,
        "beta": 1.0,
        "pull_until_t": 0.7,
    },
]


def _beat_times(beat_json: dict) -> list[float]:
    raw = beat_json.get("beats") or beat_json.get("beat_times") or []
    out = []
    for item in raw:
        try:
            out.append(float(item["time"] if isinstance(item, dict) else item))
        except Exception:
            continue
    return out


def _perceived_tempo(beat_json: dict) -> dict:
    bpm = float(beat_json.get("bpm") or 120.0)
    perceived_bpm = bpm / 2.0 if bpm > 100.0 else bpm
    half_beat_seconds = 60.0 / max(perceived_bpm, 1e-6)
    bar_seconds = 2.0 * half_beat_seconds
    return {
        "raw_bpm": bpm,
        "perceived_bpm": perceived_bpm,
        "half_beat_seconds": half_beat_seconds,
        "bar_seconds": bar_seconds,
    }


def _barlines_from_beats(beats: list[float], tempo: dict) -> list[float]:
    if not beats:
        return []
    raw_beat_seconds = 60.0 / max(float(tempo["raw_bpm"]), 1e-6)
    bar_seconds = float(tempo["bar_seconds"])
    first = beats[0]
    # For double-time detected beats, one perceived bar is roughly every 4 raw beats.
    stride = max(1, int(round(bar_seconds / raw_beat_seconds)))
    lines = beats[::stride]
    # Extend before/after the detected range so manual cuts outside the grid can still snap.
    while lines and lines[0] - bar_seconds > 0:
        lines.insert(0, lines[0] - bar_seconds)
    last = lines[-1] if lines else first
    duration_guard = (beats[-1] if beats else last) + 60.0
    while last < duration_guard:
        last += bar_seconds
        lines.append(last)
    return lines


def _nearest(values: list[float], target: float) -> float:
    if not values:
        return target
    return min(values, key=lambda x: abs(x - target))


def _click_track(length: int, sr: int, beat_seconds: float) -> np.ndarray:
    click = np.zeros((length, 1), dtype=np.float32)
    n = max(1, int(round(0.03 * sr)))
    t = 0.0
    while int(round(t * sr)) < length:
        i = int(round(t * sr))
        m = min(n, length - i)
        if m > 0:
            click[i : i + m, 0] += np.linspace(0.75, 0.0, m, dtype=np.float32)
        t += beat_seconds
    return click


def _copy_candidate_inputs(src: Path, dst: Path) -> None:
    for name in ("metadata.json", "A_phrase.wav", "B_phrase.wav", "stitched_vocal.wav", "beat_grid.json", "click_track.wav"):
        src_path = src / name
        if src_path.exists():
            shutil.copy2(src_path, dst / name)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = sorted({k for row in rows for k in row})
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_bar_candidate(
    session_dir: Path,
    out_dir: Path,
    a_cut: float,
    b_cut: float,
    prompt_bars: float = 2.0,
    transition_bars: float = 1.0,
    transition_tempo_source: str = "A",
    min_total_seconds: float = 20.0,
    equal_side_duration: bool = False,
    gap_halfbeats: float = 0.0,
    balance_prompt_duration: bool = False,
) -> Path:
    cand = ensure_dir(out_dir / "candidate_bar_aligned")
    a_beats_json = read_json(session_dir / "beat" / "A_beats.json", {})
    b_beats_json = read_json(session_dir / "beat" / "B_beats.json", {})
    a_tempo = _perceived_tempo(a_beats_json)
    b_tempo = _perceived_tempo(b_beats_json)
    transition_tempo = a_tempo if transition_tempo_source == "A" else b_tempo if transition_tempo_source == "B" else {
        "perceived_bpm": (a_tempo["perceived_bpm"] + b_tempo["perceived_bpm"]) / 2.0,
        "half_beat_seconds": (a_tempo["half_beat_seconds"] + b_tempo["half_beat_seconds"]) / 2.0,
        "bar_seconds": (a_tempo["bar_seconds"] + b_tempo["bar_seconds"]) / 2.0,
    }
    a_prompt_bars = float(prompt_bars)
    b_prompt_bars = float(prompt_bars)
    a_total_bars = float(prompt_bars)
    b_total_bars = float(prompt_bars)
    # Keep the user-provided cutpoints fixed. Grow A leftward and B rightward by
    # whole bars. When requested, choose the integer bar counts that make the two
    # side durations as close as possible while still satisfying min_total_seconds.
    if equal_side_duration and min_total_seconds > 0:
        best = None
        max_bars = 32
        max_total_seconds = float(min_total_seconds) + max(float(a_tempo["bar_seconds"]), float(b_tempo["bar_seconds"]))
        for a_bars in range(int(np.ceil(prompt_bars)), max_bars + 1):
            for b_bars in range(int(np.ceil(prompt_bars)), max_bars + 1):
                a_seconds = float(a_bars) * float(a_tempo["bar_seconds"])
                b_seconds = float(b_bars) * float(b_tempo["bar_seconds"])
                total = a_seconds + b_seconds
                if total < float(min_total_seconds):
                    continue
                if total > max_total_seconds:
                    continue
                score = (abs(a_seconds - b_seconds), total, abs(a_bars - b_bars))
                if best is None or score < best[0]:
                    best = (score, float(a_bars), float(b_bars))
        if best is not None:
            _, a_total_bars, b_total_bars = best
    else:
        while min_total_seconds > 0 and (
            a_total_bars * float(a_tempo["bar_seconds"]) + b_total_bars * float(b_tempo["bar_seconds"])
        ) < float(min_total_seconds):
            a_total_bars += 1.0
            b_total_bars += 1.0
    a_total_seconds = a_total_bars * float(a_tempo["bar_seconds"])
    b_total_seconds = b_total_bars * float(b_tempo["bar_seconds"])
    if balance_prompt_duration:
        best_prompt = None
        min_prompt_bars = int(np.ceil(prompt_bars))
        for a_bars in range(min_prompt_bars, int(a_total_bars) + 1):
            for b_bars in range(min_prompt_bars, int(b_total_bars) + 1):
                a_seconds = float(a_bars) * float(a_tempo["bar_seconds"])
                b_seconds = float(b_bars) * float(b_tempo["bar_seconds"])
                score = (abs(a_seconds - b_seconds), max(a_seconds, b_seconds), abs(a_bars - b_bars))
                if best_prompt is None or score < best_prompt[0]:
                    best_prompt = (score, float(a_bars), float(b_bars))
        if best_prompt is not None:
            _, a_prompt_bars, b_prompt_bars = best_prompt
    a_prompt_seconds = a_prompt_bars * float(a_tempo["bar_seconds"])
    b_prompt_seconds = b_prompt_bars * float(b_tempo["bar_seconds"])
    a_start = max(0.0, a_cut - a_total_seconds)
    a_end = a_cut
    b_start = b_cut
    b_end = b_cut + b_total_seconds

    a_vocal, sr = read_audio(cleaned_vocal_path(session_dir, "A"), target_sr=44100)
    b_vocal, _ = read_audio(cleaned_vocal_path(session_dir, "B"), target_sr=sr)
    a_seg = cut_audio(a_vocal, sr, a_start, a_end)
    b_seg = cut_audio(b_vocal, sr, b_start, b_end)
    channels = max(a_seg.shape[1], b_seg.shape[1])
    if a_seg.shape[1] != channels:
        a_seg = np.repeat(a_seg, channels, axis=1)
    if b_seg.shape[1] != channels:
        b_seg = np.repeat(b_seg, channels, axis=1)
    gap_seconds = max(0.0, float(gap_halfbeats)) * float(transition_tempo["half_beat_seconds"])
    gap = np.zeros((int(round(gap_seconds * sr)), channels), dtype=np.float32)
    stitched = np.concatenate([a_seg, gap, b_seg], axis=0)
    click = _click_track(len(stitched), sr, float(transition_tempo["half_beat_seconds"]))
    if channels > 1:
        click = np.repeat(click, channels, axis=1)
    write_audio(cand / "A_phrase.wav", a_seg, sr)
    write_audio(cand / "B_phrase.wav", b_seg, sr)
    write_audio(cand / "stitched_vocal.wav", stitched, sr)
    write_audio(cand / "click_track.wav", click, sr)
    metadata = {
        "status": "bar_aligned_prompt_transition",
        "A_cut_request": a_cut,
        "B_cut_request": b_cut,
        "A_bar_boundary": a_cut,
        "B_bar_boundary": b_cut,
        "A_phrase": {"start": a_start, "end": a_end, "duration": len(a_seg) / sr},
        "B_phrase": {"start": b_start, "end": b_end, "duration": len(b_seg) / sr},
        "gap_seconds": gap_seconds,
        "gap_halfbeats": gap_halfbeats,
        "gap_bars": gap_seconds / max(float(transition_tempo["bar_seconds"]), 1e-6),
        "requested_gap_bars": transition_bars,
        "min_total_seconds": min_total_seconds,
        "equal_side_duration": equal_side_duration,
        "balance_prompt_duration": balance_prompt_duration,
        "segment_bars": {
            "A_total_bars": a_total_bars,
            "B_total_bars": b_total_bars,
            "A_effective_bars": a_total_seconds / float(a_tempo["bar_seconds"]),
            "B_effective_bars": b_total_seconds / float(b_tempo["bar_seconds"]),
            "left_prompt_bars": a_prompt_bars,
            "right_prompt_bars": b_prompt_bars,
        },
        "prompt_bars": prompt_bars,
        "prompt_layout": {
            "left_prompt_seconds": a_prompt_seconds,
            "xt_seconds": max(0.0, len(stitched) / sr - a_prompt_seconds - b_prompt_seconds),
            "right_prompt_seconds": b_prompt_seconds,
            "total_seconds": len(stitched) / sr,
        },
        "tempo": {
            "A": a_tempo,
            "B": b_tempo,
            "transition_source": transition_tempo_source,
            "transition": transition_tempo,
            "definition": "one bar = 2 perceived half-beat distances; bpm > 100 is halved first",
        },
        "qa": {
            "A_phrase": audio_stats(a_seg, sr),
            "B_phrase": audio_stats(b_seg, sr),
            "stitched_vocal": audio_stats(stitched, sr),
        },
        "vocal_sources": {"A": str(cleaned_vocal_path(session_dir, "A")), "B": str(cleaned_vocal_path(session_dir, "B"))},
    }
    write_json(cand / "metadata.json", metadata)
    write_json(cand / "beat_grid.json", metadata["tempo"])
    return cand


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", default="outputs/sessions/jishou_jounetsu_blank_sweep_20260531_224858")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--a-cut", type=float, default=93.69)
    p.add_argument("--b-cut", type=float, default=2.72)
    p.add_argument("--prompt-bars", type=float, default=2.0)
    p.add_argument("--transition-bars", type=float, default=1.0)
    p.add_argument("--min-total-seconds", type=float, default=20.0)
    p.add_argument("--equal-side-duration", action="store_true")
    p.add_argument("--gap-halfbeats", type=float, default=0.0)
    p.add_argument("--balance-prompt-duration", action="store_true")
    p.add_argument("--transition-tempo-source", default="A", choices=["A", "B", "mean"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--anyaccomp-root", default=None)
    p.add_argument("--n-timesteps", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cfg-scale", type=float, default=3.0)
    p.add_argument("--no-fallback", action="store_true")
    args = p.parse_args()

    session_dir = Path(args.session)
    out_root = ensure_dir(args.out_dir or session_dir / "bar_aligned_prompt_ilvr")
    source_cand = build_bar_candidate(
        session_dir,
        out_root,
        a_cut=args.a_cut,
        b_cut=args.b_cut,
        prompt_bars=args.prompt_bars,
        transition_bars=args.transition_bars,
        transition_tempo_source=args.transition_tempo_source,
        min_total_seconds=args.min_total_seconds,
        equal_side_duration=args.equal_side_duration,
        gap_halfbeats=args.gap_halfbeats,
        balance_prompt_duration=args.balance_prompt_duration,
    )
    meta = read_json(source_cand / "metadata.json", {})
    left_prompt = float(meta["prompt_layout"]["left_prompt_seconds"])
    right_prompt = float(meta["prompt_layout"]["right_prompt_seconds"])
    rows = []
    for preset in ILVR_PRESETS:
        variant_dir = ensure_dir(out_root / f"{preset['id']}_{preset['label']}")
        _copy_candidate_inputs(source_cand, variant_dir)
        sample_dir = ensure_dir(variant_dir / "sample_00")
        write_json(variant_dir / "variant_config.json", preset | {
            "seed": args.seed,
            "n_timesteps": args.n_timesteps,
            "cfg": args.cfg_scale,
            "left_prompt_seconds": left_prompt,
            "right_prompt_seconds": right_prompt,
        })
        try:
            gen_meta = generate_anyaccomp(
                variant_dir / "stitched_vocal.wav",
                sample_dir,
                seed=args.seed,
                anyaccomp_root=args.anyaccomp_root,
                device=args.device,
                n_timesteps=args.n_timesteps,
                cfg=args.cfg_scale,
                fallback_on_error=not args.no_fallback,
                edit_modes=preset["edit_modes"],
                ilvr_lambda_max=preset["lambda_max"],
                ilvr_lambda_min=preset["lambda_min"],
                ilvr_beta=preset["beta"],
                ilvr_pull_until_t=preset["pull_until_t"],
                left_prompt_seconds=left_prompt,
                right_prompt_seconds=right_prompt,
            )
            mix_pair(variant_dir / "stitched_vocal.wav", sample_dir / "accompaniment.wav", sample_dir)
            shutil.copy2(sample_dir / "mixed_preview.mp3", variant_dir / "mixed_transition.mp3")
            export_mp3(sample_dir / "accompaniment.wav", variant_dir / "generated_accompaniment.mp3")
            audio, sr = read_audio(sample_dir / "accompaniment.wav", mono=True)
            row = {
                "id": preset["id"],
                "label": preset["label"],
                "status": gen_meta.get("status", "ok"),
                "left_prompt_seconds": left_prompt,
                "transition_seconds": meta["prompt_layout"]["xt_seconds"],
                "right_prompt_seconds": right_prompt,
                "ilvr_lambda_max": preset["lambda_max"],
                "ilvr_lambda_min": preset["lambda_min"],
                "ilvr_pull_until_t": preset["pull_until_t"],
                "rms": audio_stats(audio, sr)["rms"],
                "clipping_fraction": audio_stats(audio, sr)["clipping_fraction"],
                "mixed_transition_mp3": str(variant_dir / "mixed_transition.mp3"),
                "generated_accompaniment_mp3": str(variant_dir / "generated_accompaniment.mp3"),
            }
        except Exception as exc:
            row = {"id": preset["id"], "label": preset["label"], "status": "failed", "reason": str(exc)}
        rows.append(row)
    csv_path = out_root / "bar_aligned_ilvr_metrics.csv"
    _write_csv(csv_path, rows)
    write_json(out_root / "experiment_summary.json", {"candidate": str(source_cand), "csv": str(csv_path), "rows": rows})
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
