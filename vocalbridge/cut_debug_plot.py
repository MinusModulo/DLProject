from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio_io import ensure_dir, read_audio, read_json
from .vocal_cleanup import cleaned_vocal_path


def write_cut_debug_plot(session_dir: str | Path, song_id: str) -> None:
    session_dir = Path(session_dir)
    song_id = song_id.upper()
    out = ensure_dir(session_dir / "cut")
    try:
        import matplotlib.pyplot as plt

        vocal_path = cleaned_vocal_path(session_dir, song_id)
        audio, sr = read_audio(vocal_path, mono=True)
        mono = audio[:, 0]
        frame = max(1, int(sr * 0.1))
        rms = np.array([np.sqrt(np.mean(mono[i : i + frame] ** 2)) for i in range(0, len(mono), frame)], dtype=np.float32)
        times = np.arange(len(rms)) * frame / sr
        beats = read_json(session_dir / "beat" / f"{song_id}_beats.json", {}).get("beat_times", [])
        downbeats = read_json(session_dir / "beat" / f"{song_id}_downbeats.json", {}).get("downbeat_times", [])
        bars = read_json(session_dir / "music_boundary" / f"{song_id}_bar_candidates.json", {}).get("candidates", [])
        cuts = read_json(session_dir / "cut" / f"{song_id}_vocal_cut_candidates.json", {}).get("candidates", [])
        selected = {c.get("id") for c in read_json(session_dir / "cut" / f"{song_id}_selected_cuts.json", {}).get("candidates", [])}
        notes = read_json(session_dir / "melody" / f"{song_id}_basic_pitch_notes.json", {}).get("notes", [])

        plt.figure(figsize=(12, 4))
        plt.plot(times, rms, linewidth=0.8, color="0.20", label="vocal rms")
        for t in beats[::4]:
            plt.axvline(float(t), color="tab:blue", alpha=0.12, linewidth=0.6)
        for t in downbeats:
            plt.axvline(float(t), color="tab:purple", alpha=0.18, linewidth=0.8)
        for bar in bars:
            plt.axvline(float(bar["time"]), color="tab:orange", alpha=0.35, linewidth=1.0)
        for note in notes:
            plt.axvspan(float(note["start"]), float(note["end"]), color="tab:cyan", alpha=0.025)
        for cut in cuts:
            if cut.get("status") == "accepted":
                color = "tab:green" if cut.get("id") not in selected else "lime"
                plt.axvline(float(cut["cut_time"]), color=color, alpha=0.85, linewidth=1.4)
            else:
                t = float(cut.get("bar_time", 0.0))
                plt.axvline(t, color="tab:red", alpha=0.35, linewidth=0.8)
        plt.title(f"{song_id} cut selector debug")
        plt.xlabel("seconds")
        plt.tight_layout()
        plt.savefig(out / f"{song_id}_cut_debug.png")
        plt.close()
    except Exception:
        pass
