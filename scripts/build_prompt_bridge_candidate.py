from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from vocalbridge.audio_io import audio_stats, cut_audio, ensure_dir, read_audio, read_json, write_audio, write_json
from vocalbridge.vocal_cleanup import cleaned_vocal_path


def _perceived_bpm(raw_bpm: float) -> float:
    bpm = float(raw_bpm or 120.0)
    if bpm > 120.0:
        return bpm / 2.0
    if bpm < 60.0:
        return bpm * 2.0
    return bpm


def _bpm_from_session(session_dir: Path, song_id: str) -> float:
    payload = read_json(session_dir / "beat" / f"{song_id}_beats.json", {})
    return _perceived_bpm(float(payload.get("bpm") or 120.0))


def _prompt_seconds(
    session_dir: Path,
    song_id: str,
    mode: str,
    fixed_seconds: float,
    prompt_beats: float,
    min_seconds: float,
    max_seconds: float,
) -> tuple[float, dict]:
    if mode == "fixed_seconds":
        return float(fixed_seconds), {"mode": mode, "seconds": float(fixed_seconds)}
    bpm = _bpm_from_session(session_dir, song_id)
    seconds = float(prompt_beats) * 60.0 / max(bpm, 1e-6)
    seconds = min(max(seconds, float(min_seconds)), float(max_seconds))
    return seconds, {
        "mode": mode,
        "raw_bpm": float(read_json(session_dir / "beat" / f"{song_id}_beats.json", {}).get("bpm") or 120.0),
        "perceived_bpm": bpm,
        "prompt_beats": float(prompt_beats),
        "min_seconds": float(min_seconds),
        "max_seconds": float(max_seconds),
        "seconds": seconds,
    }


def build_prompt_bridge_candidate(
    session_dir: str | Path,
    out_dir: str | Path,
    a_cut: float,
    b_cut: float,
    a_duration: float = 15.0,
    b_duration: float = 15.0,
    prompt_mode: str = "fixed_seconds",
    fixed_prompt_seconds: float = 2.0,
    prompt_beats: float = 4.0,
    min_prompt_seconds: float = 2.0,
    max_prompt_seconds: float = 8.0,
    target_sr: int = 44100,
) -> dict:
    session_dir = Path(session_dir)
    out_dir = ensure_dir(out_dir)
    a_start = max(0.0, float(a_cut) - float(a_duration))
    a_end = float(a_cut)
    b_start = float(b_cut)
    b_end = float(b_cut) + float(b_duration)
    left_prompt, left_meta = _prompt_seconds(
        session_dir, "A", prompt_mode, fixed_prompt_seconds, prompt_beats, min_prompt_seconds, max_prompt_seconds
    )
    right_prompt, right_meta = _prompt_seconds(
        session_dir, "B", prompt_mode, fixed_prompt_seconds, prompt_beats, min_prompt_seconds, max_prompt_seconds
    )
    total = float(a_duration) + float(b_duration)
    middle = max(0.0, total - left_prompt - right_prompt)
    if middle < 3.0:
        raise ValueError(f"prompt layout leaves too little middle generation length: {middle:.2f}s")

    a_vocal, sr = read_audio(cleaned_vocal_path(session_dir, "A"), target_sr=target_sr)
    b_vocal, _ = read_audio(cleaned_vocal_path(session_dir, "B"), target_sr=sr)
    a_seg = cut_audio(a_vocal, sr, a_start, a_end)
    b_seg = cut_audio(b_vocal, sr, b_start, b_end)
    channels = max(a_seg.shape[1], b_seg.shape[1])
    if a_seg.shape[1] != channels:
        a_seg = np.repeat(a_seg, channels, axis=1)
    if b_seg.shape[1] != channels:
        b_seg = np.repeat(b_seg, channels, axis=1)
    stitched = np.concatenate([a_seg, b_seg], axis=0)
    write_audio(out_dir / "A_phrase.wav", a_seg, sr)
    write_audio(out_dir / "B_phrase.wav", b_seg, sr)
    write_audio(out_dir / "stitched_vocal.wav", stitched, sr)
    write_json(out_dir / "beat_grid.json", {"prompt_mode": prompt_mode, "left": left_meta, "right": right_meta})
    metadata = {
        "status": "prompt_bridge_candidate",
        "A_cut_time": float(a_cut),
        "B_cut_time": float(b_cut),
        "A_phrase": {"start": a_start, "end": a_end, "duration": len(a_seg) / sr},
        "B_phrase": {"start": b_start, "end": b_end, "duration": len(b_seg) / sr},
        "gap_seconds": 0.0,
        "prompt_layout": {
            "left_prompt_seconds": left_prompt,
            "xt_seconds": middle,
            "right_prompt_seconds": right_prompt,
            "total_seconds": len(stitched) / sr,
            "left_prompt_policy": left_meta,
            "right_prompt_policy": right_meta,
        },
        "qa": {
            "A_phrase": audio_stats(a_seg, sr),
            "B_phrase": audio_stats(b_seg, sr),
            "stitched_vocal": audio_stats(stitched, sr),
        },
    }
    write_json(out_dir / "metadata.json", metadata)
    return metadata


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--a-cut", type=float, required=True)
    p.add_argument("--b-cut", type=float, required=True)
    p.add_argument("--a-duration", type=float, default=15.0)
    p.add_argument("--b-duration", type=float, default=15.0)
    p.add_argument("--prompt-mode", default="fixed_seconds", choices=["fixed_seconds", "beats"])
    p.add_argument("--fixed-prompt-seconds", type=float, default=2.0)
    p.add_argument("--prompt-beats", type=float, default=4.0)
    p.add_argument("--min-prompt-seconds", type=float, default=2.0)
    p.add_argument("--max-prompt-seconds", type=float, default=8.0)
    args = p.parse_args()
    meta = build_prompt_bridge_candidate(
        args.session,
        args.out_dir,
        args.a_cut,
        args.b_cut,
        a_duration=args.a_duration,
        b_duration=args.b_duration,
        prompt_mode=args.prompt_mode,
        fixed_prompt_seconds=args.fixed_prompt_seconds,
        prompt_beats=args.prompt_beats,
        min_prompt_seconds=args.min_prompt_seconds,
        max_prompt_seconds=args.max_prompt_seconds,
    )
    print(meta["prompt_layout"])


if __name__ == "__main__":
    main()
