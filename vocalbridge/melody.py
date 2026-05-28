from __future__ import annotations

import csv
import subprocess
from pathlib import Path

import numpy as np

from .audio_io import audio_stats, ensure_dir, read_audio, write_json


def _frame_features(mono: np.ndarray, sr: int, hop_s: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    hop_s = max(hop_s, 0.05)
    hop = max(1, int(sr * hop_s))
    win = max(hop, int(sr * 0.06))
    f0, conf = [], []
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    lo = int(np.searchsorted(freqs, 70.0))
    hi = int(np.searchsorted(freqs, 900.0))
    window = np.hanning(win).astype(np.float32)
    for start in range(0, max(1, len(mono) - win), hop):
        frame = mono[start : start + win]
        rms = float(np.sqrt(np.mean(frame**2))) if len(frame) else 0.0
        if rms < 0.008:
            f0.append(0.0)
            conf.append(0.0)
            continue
        try:
            spec = np.abs(np.fft.rfft(frame * window))
            peak = lo + int(np.argmax(spec[lo:hi]))
            pitch = freqs[peak]
        except Exception:
            pitch = 0.0
        f0.append(float(pitch))
        conf.append(min(1.0, rms * 18.0))
    return np.array(f0, dtype=np.float32), np.array(conf, dtype=np.float32)


def _f0_to_notes(f0: np.ndarray, conf: np.ndarray, hop_s: float, min_note_s: float) -> list[dict]:
    notes, start, vals = [], None, []
    for i, hz in enumerate(f0):
        active = hz > 50 and conf[i] > 0.08
        if active and start is None:
            start, vals = i, [hz]
        elif active:
            vals.append(hz)
        elif start is not None:
            end = i
            if (end - start) * hop_s >= min_note_s:
                mean_hz = float(np.median(vals))
                midi = int(round(69 + 12 * np.log2(mean_hz / 440.0)))
                notes.append({"start": start * hop_s, "end": end * hop_s, "pitch": midi, "velocity": float(np.mean(conf[start:end])), "confidence": float(np.mean(conf[start:end]))})
            start = None
    return notes


def extract_melody(vocal_path: str | Path, song: str, session_dir: str | Path, method: str = "auto") -> dict:
    session_dir = Path(session_dir)
    out = ensure_dir(session_dir / "melody")
    audio, sr = read_audio(vocal_path, mono=True)
    mono = audio[:, 0]
    hop_s = 0.02
    f0, conf = _frame_features(mono, sr, hop_s)
    notes = _f0_to_notes(f0, conf, hop_s, 0.12)
    np.save(out / f"{song}_pitch_contour.npy", f0)
    with (out / f"{song}_melodia_f0.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["time", "f0_hz"])
        writer.writerows((i * hop_s, float(v)) for i, v in enumerate(f0))
    with (out / f"{song}_melodia_confidence.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["time", "confidence"])
        writer.writerows((i * hop_s, float(v)) for i, v in enumerate(conf))
    midi_path = out / f"{song}_basic_pitch.mid"
    backend = "heuristic_f0"
    try:
        from basic_pitch.inference import predict_and_save

        predict_and_save([str(vocal_path)], str(out), save_midi=True, sonify_midi=False, save_model_outputs=False, save_notes=False)
        generated = next(out.glob(f"{Path(vocal_path).stem}*.mid"), None)
        if generated:
            generated.replace(midi_path)
        backend = "basic_pitch"
    except Exception:
        midi_path.write_bytes(b"MThd\x00\x00\x00\x06\x00\x00\x00\x01\x01\xe0MTrk\x00\x00\x00\x04\x00\xff/\x00")
    payload = {
        "notes": notes,
        "pitch_contour_hz": f"{song}_pitch_contour.npy",
        "mean_confidence": float(np.mean(conf)) if len(conf) else 0.0,
        "note_density": float(len(notes) / max(audio_stats(audio, sr)["duration"], 1e-6)),
        "backend": backend,
    }
    write_json(out / f"{song}_basic_pitch_notes.json", payload)
    return payload


def melody_qa(session_dir: str | Path) -> dict:
    session_dir = Path(session_dir)
    report = {}
    for song in ("A", "B"):
        data = Path(session_dir / "melody" / f"{song}_basic_pitch_notes.json")
        payload = {}
        if data.exists():
            import json

            payload = json.loads(data.read_text(encoding="utf-8"))
        report[song] = {"note_count": len(payload.get("notes", [])), "mean_confidence": payload.get("mean_confidence", 0.0), "note_density": payload.get("note_density", 0.0)}
    write_json(session_dir / "melody" / "qa_melody.json", report)
    return report
