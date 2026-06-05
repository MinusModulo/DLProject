from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .audio_io import cut_audio, ensure_dir, read_audio, read_json, write_json
from .vocal_cleanup import cleaned_vocal_path


def _energy(path: Path, start: float, end: float) -> float:
    audio, sr = read_audio(path, mono=True)
    seg = cut_audio(audio, sr, start, end)
    return float(np.sqrt(np.mean(seg[:, 0] ** 2))) if len(seg) else 0.0


def _source_audio_for_energy(session_dir: Path, song: str) -> Path:
    instrumental = session_dir / "beat" / f"{song}_instrumental_for_beat.wav"
    if instrumental.exists():
        return instrumental
    normalized = session_dir / "input" / f"{song}_normalized.wav"
    if normalized.exists():
        return normalized
    return cleaned_vocal_path(session_dir, song)


def _rms_series(path: Path, hop_s: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    audio, sr = read_audio(path, mono=True)
    mono = audio[:, 0]
    hop = max(1, int(sr * hop_s))
    vals = [float(np.sqrt(np.mean(mono[i : i + hop] ** 2))) for i in range(0, len(mono), hop)]
    times = np.arange(len(vals), dtype=np.float32) * hop_s
    return times, np.asarray(vals, dtype=np.float32)


def _window_mean(times: np.ndarray, values: np.ndarray, start: float, end: float) -> float:
    if len(values) == 0:
        return 0.0
    mask = (times >= start) & (times <= end)
    if not np.any(mask):
        return float(np.interp((start + end) * 0.5, times, values))
    return float(np.mean(values[mask]))


def _energy_metrics(session_dir: Path, song: str, cuts: list[dict], role: str, edge_seconds: float = 4.0) -> dict[str, dict]:
    path = _source_audio_for_energy(session_dir, song)
    times, rms = _rms_series(path)
    lo, hi = np.percentile(rms, [20, 85]) if len(rms) else (0.0, 1.0)

    def rel(start: float, end: float) -> float:
        raw = _window_mean(times, rms, start, end)
        return float(np.clip((raw - lo) / max(float(hi - lo), 1e-8), 0.0, 1.0))

    out = {}
    for cut in cuts:
        t = float(cut["cut_time"])
        if role == "A_out":
            edge = rel(max(0.0, t - edge_seconds), t)
        else:
            edge = rel(t, t + edge_seconds)
        phrase = rel(float(cut["phrase_start"]), float(cut["phrase_end"]))
        out[cut["id"]] = {"edge_energy_level": edge, "phrase_energy_level": phrase, "energy_source": str(path)}
    return out


def _mean_pitch(notes: list[dict], start: float, end: float) -> float | None:
    vals = [float(n["pitch"]) for n in notes if float(n.get("end", 0)) >= start and float(n.get("start", 0)) <= end]
    return float(np.mean(vals)) if vals else None


def _chroma_score(session_dir: Path, a: dict, b: dict) -> float:
    try:
        import librosa

        vals = []
        for song, cut in (("A", a), ("B", b)):
            audio, sr = read_audio(cleaned_vocal_path(session_dir, song), mono=True)
            seg = cut_audio(audio, sr, cut["phrase_start"], cut["phrase_end"])[:, 0]
            if len(seg) < sr:
                return 0.5
            chroma = librosa.feature.chroma_stft(y=seg.astype(np.float32), sr=sr)
            vals.append(np.mean(chroma, axis=1))
        denom = float(np.linalg.norm(vals[0]) * np.linalg.norm(vals[1]) + 1e-9)
        return float(np.clip(np.dot(vals[0], vals[1]) / denom, 0.0, 1.0))
    except Exception:
        return 0.5


def _tempo_alignment(bpm_a: float, bpm_b: float) -> dict:
    best = None
    for multiplier in (0.5, 1.0, 2.0):
        adjusted_b = bpm_b * multiplier
        diff = abs(bpm_a - adjusted_b) / max(bpm_a, adjusted_b, 1e-6)
        item = {
            "score": max(0.0, 1.0 - diff),
            "b_multiplier": multiplier,
            "bpm_a": bpm_a,
            "bpm_b": bpm_b,
            "aligned_bpm_b": adjusted_b,
            "transition_bpm": float((bpm_a + adjusted_b) * 0.5),
            "stretch_ratio_B": float(bpm_a / max(adjusted_b, 1e-6)),
            "relative_diff": float(diff),
        }
        if best is None or item["score"] > best["score"]:
            best = item
    return best or {"score": 0.0, "b_multiplier": 1.0, "transition_bpm": bpm_a or 120.0, "stretch_ratio_B": 1.0, "relative_diff": 1.0}


def _label_hint(label: str) -> float:
    text = str(label or "").lower()
    high = ("chorus", "hook", "drop", "refrain", "サビ")
    low = ("intro", "verse", "bridge", "break", "outro", "pre", "a", "b")
    if any(key in text for key in high):
        return 1.0
    if any(key in text for key in low):
        return 0.25
    return 0.5


def _energy_flow_score(a_level: float, b_level: float, mode: str) -> float:
    low_to_high = (1.0 - a_level) * b_level
    low_to_low = (1.0 - a_level) * (1.0 - b_level)
    balanced = 1.0 - abs(a_level - b_level)
    if mode == "low_to_high":
        return float(low_to_high)
    if mode == "low_to_low":
        return float(low_to_low)
    if mode == "balanced":
        return float(balanced)
    return float(max(low_to_high, 0.85 * low_to_low, 0.55 * balanced))


def score_cut_pairs(
    session_dir: str | Path,
    top_k: int = 5,
    mode: str = "compatibility",
    gap_beats: int | None = None,
    context_window_seconds: float = 4.0,
) -> dict:
    session_dir = Path(session_dir)
    out = ensure_dir(session_dir / "phrase_pairs")
    a_cuts = [c for c in read_json(session_dir / "cut" / "A_selected_cuts.json", {}).get("candidates", []) if c.get("status") == "accepted"]
    b_cuts = [c for c in read_json(session_dir / "cut" / "B_selected_cuts.json", {}).get("candidates", []) if c.get("status") == "accepted"]
    a_beats = read_json(session_dir / "beat" / "A_beats.json", {})
    b_beats = read_json(session_dir / "beat" / "B_beats.json", {})
    a_notes = read_json(session_dir / "melody" / "A_basic_pitch_notes.json", {}).get("notes", [])
    b_notes = read_json(session_dir / "melody" / "B_basic_pitch_notes.json", {}).get("notes", [])
    bpm_a = float(a_beats.get("bpm") or 120.0)
    bpm_b = float(b_beats.get("bpm") or 120.0)
    rows = []
    tempo_info = _tempo_alignment(bpm_a, bpm_b)
    a_energy = _energy_metrics(session_dir, "A", a_cuts, "A_out")
    b_energy = _energy_metrics(session_dir, "B", b_cuts, "B_in")
    fixed_gap_beats = int(gap_beats) if gap_beats is not None else None
    feature_cache: dict[tuple[str, float, float], float] = {}

    def context_energy(song: str, start: float, end: float) -> float:
        key = (song, round(float(start), 3), round(float(end), 3))
        if key not in feature_cache:
            feature_cache[key] = _energy(_source_audio_for_energy(session_dir, song), max(0.0, start), max(0.0, end))
        return feature_cache[key]

    for a in a_cuts:
        for b in b_cuts:
            beat = max(0.0, 1.0 - (a.get("distance_to_nearest_beat", 999.0) + b.get("distance_to_nearest_beat", 999.0)) / 1.0)
            tempo = float(tempo_info["score"])
            pa = _mean_pitch(a_notes, max(a["phrase_start"], a["cut_time"] - 4.0), a["cut_time"])
            pb = _mean_pitch(b_notes, b["cut_time"], min(b["phrase_end"], b["cut_time"] + 4.0))
            melody = 0.5 if pa is None or pb is None else max(0.0, 1.0 - abs(pa - pb) / 18.0)
            ea = _energy(cleaned_vocal_path(session_dir, "A"), a["phrase_start"], a["phrase_end"])
            eb = _energy(cleaned_vocal_path(session_dir, "B"), b["phrase_start"], b["phrase_end"])
            energy = max(0.0, 1.0 - abs(ea - eb) / max(ea, eb, 1e-6))
            vocal_boundary = (float(a.get("score", 0.0)) + float(b.get("score", 0.0))) * 0.5
            key = _chroma_score(session_dir, a, b)
            embedding = 0.5
            a_level = float(a_energy.get(a["id"], {}).get("edge_energy_level", 0.5))
            b_level = float(b_energy.get(b["id"], {}).get("edge_energy_level", 0.5))
            flow = _energy_flow_score(a_level, b_level, mode)
            label_flow = 1.0 - abs(_label_hint(a.get("structure_label", "")) - _label_hint(b.get("structure_label", "")))
            w = float(context_window_seconds)
            a_before = context_energy("A", float(a["cut_time"]) - w, float(a["cut_time"]))
            a_after = context_energy("A", float(a["cut_time"]), float(a["cut_time"]) + w)
            b_before = context_energy("B", float(b["cut_time"]) - w, float(b["cut_time"]))
            b_after = context_energy("B", float(b["cut_time"]), float(b["cut_time"]) + w)
            before_context = max(0.0, 1.0 - abs(a_before - b_before) / max(a_before, b_before, 1e-6))
            after_context = max(0.0, 1.0 - abs(a_after - b_after) / max(a_after, b_after, 1e-6))
            direct_transition_context = max(0.0, 1.0 - abs(a_before - b_after) / max(a_before, b_after, 1e-6))
            context_continuity = float((before_context + after_context + direct_transition_context) / 3.0)
            if mode == "compatibility":
                score = 0.16 * beat + 0.14 * tempo + 0.11 * key + 0.14 * melody + 0.12 * energy + 0.20 * vocal_boundary + 0.03 * embedding + 0.10 * context_continuity
            else:
                score = 0.13 * beat + 0.13 * tempo + 0.10 * key + 0.10 * melody + 0.24 * flow + 0.11 * vocal_boundary + 0.07 * energy + 0.02 * label_flow + 0.10 * context_continuity
            pair = {
                "pair_id": f"pair_{len(rows):03d}",
                "A_cut_id": a["id"],
                "B_cut_id": b["id"],
                "A_cut": a,
                "B_cut": b,
                "score": float(score),
                "breakdown": {
                    "beat": float(beat),
                    "tempo": float(tempo),
                    "key": float(key),
                    "melody": float(melody),
                    "energy": float(energy),
                    "vocal_boundary": float(vocal_boundary),
                    "embedding": float(embedding),
                    "energy_flow": float(flow),
                    "A_edge_energy": a_level,
                    "B_edge_energy": b_level,
                    "label_flow": float(label_flow),
                    "before_context": float(before_context),
                    "after_context": float(after_context),
                    "direct_transition_context": float(direct_transition_context),
                    "context_continuity": float(context_continuity),
                    "context_window_seconds": float(context_window_seconds),
                },
                "score_mode": mode,
                "tempo_alignment": tempo_info,
                "recommended_gap_mode": "fixed_beats" if fixed_gap_beats is not None else "vocal_edge_dynamic",
                "recommended_gap_bars": float(fixed_gap_beats or 0) / 4.0,
                "recommended_gap_beats": float(fixed_gap_beats or 0),
                "recommended_transition_bpm": float(tempo_info["transition_bpm"]),
                "recommended_stretch_ratio_B": float(tempo_info["stretch_ratio_B"]),
                "recommended_pitch_shift_B": 0,
            }
            rows.append(pair)
    rows = sorted(rows, key=lambda r: r["score"], reverse=True)
    selected = rows[:top_k]
    with (out / "cut_pair_scores.csv").open("w", newline="", encoding="utf-8") as fh:
        fieldnames = [
            "pair_id",
            "A_cut_id",
            "B_cut_id",
            "score",
            "beat",
            "tempo",
            "key",
            "melody",
            "energy",
            "vocal_boundary",
            "embedding",
            "energy_flow",
            "A_edge_energy",
            "B_edge_energy",
            "label_flow",
            "before_context",
            "after_context",
            "direct_transition_context",
            "context_continuity",
            "context_window_seconds",
            "recommended_gap_mode",
            "recommended_gap_beats",
            "recommended_gap_bars",
            "recommended_stretch_ratio_B",
            "recommended_pitch_shift_B",
        ]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "pair_id": row["pair_id"],
                    "A_cut_id": row["A_cut_id"],
                    "B_cut_id": row["B_cut_id"],
                    "score": row["score"],
                    **row["breakdown"],
                    "recommended_gap_mode": row["recommended_gap_mode"],
                    "recommended_gap_beats": row["recommended_gap_beats"],
                    "recommended_gap_bars": row["recommended_gap_bars"],
                    "recommended_stretch_ratio_B": row["recommended_stretch_ratio_B"],
                    "recommended_pitch_shift_B": row["recommended_pitch_shift_B"],
                }
            )
    payload = {"pairs": rows, "selected_pairs": selected}
    write_json(out / "selected_cut_pairs.json", selected)
    write_json(out / "cut_pair_scores.json", payload)
    return payload
