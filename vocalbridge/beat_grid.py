from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from .audio_io import audio_stats, ensure_dir, read_audio, read_json, write_audio, write_json


SUPPORTED_BACKENDS = ("beat_this", "beatnet", "essentia", "librosa")


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _load_source(session_dir: Path, song_id: str) -> tuple[np.ndarray, int, dict[str, Any]]:
    stems = []
    stem_paths = []
    sr = None
    for stem in ("drums", "bass", "other"):
        path = session_dir / "separation" / song_id / f"{stem}.wav"
        if not path.exists():
            stems = []
            stem_paths = []
            break
        audio, stem_sr = read_audio(path)
        if sr is None:
            sr = stem_sr
        elif stem_sr != sr:
            audio, stem_sr = read_audio(path, target_sr=sr)
        stems.append(audio)
        stem_paths.append(path)

    if stems:
        length = min(len(x) for x in stems)
        channels = max(x.shape[1] for x in stems)
        aligned = []
        for audio in stems:
            audio = audio[:length]
            if audio.shape[1] == 1 and channels > 1:
                audio = np.repeat(audio, channels, axis=1)
            elif audio.shape[1] != channels:
                audio = audio[:, :channels]
            aligned.append(audio)
        mixed = np.clip(np.sum(aligned, axis=0), -1.0, 1.0).astype(np.float32)
        return mixed, int(sr or 44100), {
            "source": "instrumental_stems",
            "paths": [str(p.relative_to(session_dir)) for p in stem_paths],
            "instrumental_stems_available": True,
        }

    fallbacks = [
        (session_dir / "input" / f"{song_id}_normalized.wav", "normalized_input"),
        (session_dir / "cleanup" / song_id / "selected.wav", "cleanup_selected_vocal"),
        (session_dir / "separation" / song_id / "vocals.wav", "separated_vocal"),
    ]
    for path, label in fallbacks:
        if path.exists():
            audio, audio_sr = read_audio(path)
            return audio, audio_sr, {
                "source": label,
                "paths": [str(path.relative_to(session_dir))],
                "instrumental_stems_available": False,
            }

    raise FileNotFoundError(f"No beat-grid audio source found for song {song_id}")


def _beats_payload(
    song_id: str,
    backend: str,
    beat_times: list[float],
    bpm: float | None,
    duration: float,
    warnings: list[str],
    source_info: dict[str, Any],
    confidence: float,
) -> dict[str, Any]:
    return {
        "song": song_id,
        "song_id": song_id,
        "backend": backend,
        "bpm": bpm,
        "meter": 4,
        "confidence": confidence,
        "duration": duration,
        "beats": [{"index": i, "time": float(t)} for i, t in enumerate(beat_times)],
        "beat_times": [float(t) for t in beat_times],
        "beat_count": len(beat_times),
        "audio_source": source_info,
        "source_audio": source_info.get("source"),
        "warnings": warnings,
    }


def _downbeats_payload(song_id: str, backend: str, beat_times: list[float], inferred: bool) -> dict[str, Any]:
    downbeat_indices = list(range(0, len(beat_times), 4)) if inferred else []
    downbeats = [
        {
            "index": i,
            "beat_index": beat_idx,
            "time": float(beat_times[beat_idx]),
            "confidence": 0.5 if inferred else 1.0,
        }
        for i, beat_idx in enumerate(downbeat_indices)
    ]
    return {
        "song": song_id,
        "song_id": song_id,
        "backend": backend,
        "meter": 4,
        "downbeat_inferred": inferred,
        "downbeats": downbeats,
        "downbeat_times": [float(x["time"]) for x in downbeats],
        "downbeat_count": len(downbeats),
    }


def _extract_librosa(audio_path: Path) -> tuple[list[float], float | None, dict[str, Any]]:
    if _module_available("librosa"):
        import librosa

        y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
        tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, units="frames")
        beat_times = librosa.frames_to_time(beat_frames, sr=sr).astype(float).tolist()
        if isinstance(tempo, np.ndarray):
            tempo = float(tempo.reshape(-1)[0]) if tempo.size else None
        else:
            tempo = float(tempo)
        return beat_times, tempo, {"downbeats": None, "implementation": "librosa"}

    beat_times, bpm = _heuristic_beats(audio_path)
    return beat_times, bpm, {"downbeats": None, "implementation": "heuristic_no_librosa"}


def _heuristic_beats(audio_path: Path) -> tuple[list[float], float | None]:
    audio, sr = read_audio(audio_path, mono=True)
    mono = audio[:, 0]
    if mono.size < sr:
        return [], None
    frame = max(1, int(sr * 0.05))
    hop_s = frame / sr
    energy = np.array([np.sqrt(np.mean(mono[i : i + frame] ** 2)) for i in range(0, len(mono), frame)], dtype=np.float32)
    novelty = np.maximum(0.0, np.diff(energy, prepend=energy[0]))
    if novelty.size < 4 or float(novelty.max()) <= 1e-8:
        duration = len(mono) / sr
        beat_times = np.arange(0.0, duration, 0.5).astype(float).tolist()
        return beat_times, 120.0

    threshold = float(np.percentile(novelty, 70))
    peaks = []
    min_gap = max(4, int(0.25 / hop_s))
    last = -min_gap
    for idx in range(1, len(novelty) - 1):
        if idx - last < min_gap:
            continue
        if novelty[idx] >= threshold and novelty[idx] >= novelty[idx - 1] and novelty[idx] >= novelty[idx + 1]:
            peaks.append(idx)
            last = idx

    peak_times = np.array(peaks, dtype=np.float32) * hop_s
    if len(peak_times) >= 3:
        intervals = np.diff(peak_times)
        intervals = intervals[(intervals >= 0.3) & (intervals <= 1.2)]
        if len(intervals):
            period = float(np.median(intervals))
        else:
            period = 0.5
        first = float(peak_times[0])
    else:
        first = 0.0
        period = 0.5

    duration = len(mono) / sr
    bpm = float(60.0 / period) if period > 1e-6 else 120.0
    return np.arange(first, duration, period).astype(float).tolist(), bpm


def _extract_beat_this(audio_path: Path) -> tuple[list[float], float | None, dict[str, Any]]:
    if not _module_available("beat_this"):
        raise ImportError("beat_this is not installed")
    raise RuntimeError("beat_this adapter is not implemented in this environment")


def _extract_beatnet(audio_path: Path) -> tuple[list[float], float | None, dict[str, Any]]:
    if not _module_available("BeatNet") and not _module_available("beatnet"):
        raise ImportError("beatnet is not installed")
    raise RuntimeError("beatnet adapter is not implemented in this environment")


def _extract_essentia(audio_path: Path) -> tuple[list[float], float | None, dict[str, Any]]:
    if not _module_available("essentia"):
        raise ImportError("essentia is not installed")
    try:
        import essentia.standard as es

        audio = es.MonoLoader(filename=str(audio_path), sampleRate=44100)()
        rhythm = es.RhythmExtractor2013(method="multifeature")
        bpm, beats, _confidence, _estimates, _intervals = rhythm(audio)
        return [float(t) for t in beats], float(bpm), {"downbeats": None}
    except Exception as exc:
        raise RuntimeError(f"essentia beat extraction failed: {exc}") from exc


def _run_backend(backend: str, audio_path: Path) -> tuple[list[float], float | None, dict[str, Any]]:
    if backend == "beat_this":
        return _extract_beat_this(audio_path)
    if backend == "beatnet":
        return _extract_beatnet(audio_path)
    if backend == "essentia":
        return _extract_essentia(audio_path)
    if backend == "librosa":
        return _extract_librosa(audio_path)
    raise ValueError(f"Unsupported beat backend: {backend}")


def _ordered_backends(backend_order: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    requested = tuple(backend_order) if backend_order else SUPPORTED_BACKENDS
    if requested == ("auto",):
        requested = SUPPORTED_BACKENDS
    ordered = []
    for backend in requested + SUPPORTED_BACKENDS:
        if backend not in ordered:
            ordered.append(backend)
    return tuple(ordered)


def _confidence_for_grid(beat_times: list[float], bpm: float | None, duration: float) -> float:
    if len(beat_times) < 2 or not bpm:
        return 0.0
    intervals = np.diff(np.asarray(beat_times, dtype=np.float32))
    if len(intervals) == 0:
        return 0.0
    expected = 60.0 / max(float(bpm), 1e-6)
    interval_stability = 1.0 - min(1.0, float(np.std(intervals) / max(expected, 1e-6)))
    coverage = min(1.0, len(beat_times) * expected / max(duration, expected))
    bpm_score = 1.0 if 50.0 <= float(bpm) <= 220.0 else 0.25
    return float(np.clip(0.45 * interval_stability + 0.35 * coverage + 0.20 * bpm_score, 0.0, 1.0))


def _write_plot(audio_path: Path, out_png: Path, beat_times: list[float], downbeat_times: list[float], title: str) -> None:
    try:
        import matplotlib.pyplot as plt

        audio, sr = read_audio(audio_path, mono=True)
        mono = audio[:, 0]
        frame = max(1, int(sr * 0.1))
        rms = np.array([np.sqrt(np.mean(mono[i : i + frame] ** 2)) for i in range(0, len(mono), frame)])
        t = np.arange(len(rms)) * frame / sr
        plt.figure(figsize=(10, 2.8))
        plt.plot(t, rms, linewidth=0.8, color="0.25")
        for beat in beat_times:
            plt.axvline(beat, color="tab:blue", alpha=0.22, linewidth=0.7)
        for downbeat in downbeat_times:
            plt.axvline(downbeat, color="tab:red", alpha=0.65, linewidth=1.1)
        plt.title(title)
        plt.xlabel("seconds")
        plt.tight_layout()
        plt.savefig(out_png)
        plt.close()
    except Exception:
        pass


def extract_beat_grid(session_dir: str, song_id: str, backend_order=("beat_this", "beatnet", "essentia", "librosa")) -> dict:
    session = Path(session_dir)
    out = ensure_dir(session / "beat")
    song = song_id.upper()
    if song not in {"A", "B"}:
        song = song_id

    warnings: list[str] = []
    backends = _ordered_backends(tuple(backend_order) if backend_order else SUPPORTED_BACKENDS)
    for backend in backends:
        if backend not in SUPPORTED_BACKENDS:
            warnings.append(f"{backend}: unsupported backend")

    audio, sr, source_info = _load_source(session, song)
    instrumental_path = out / f"{song}_instrumental_for_beat.wav"
    if source_info.get("source") == "instrumental_stems":
        write_audio(instrumental_path, audio, sr)
    else:
        source_path = session / source_info["paths"][0]
        if source_path.resolve() != instrumental_path.resolve():
            try:
                shutil.copy2(source_path, instrumental_path)
            except Exception:
                write_audio(instrumental_path, audio, sr)

    duration = audio_stats(audio, sr)["duration"]
    selected_backend = None
    beat_times: list[float] = []
    bpm: float | None = None
    extra: dict[str, Any] = {}

    for backend in backends:
        if backend not in SUPPORTED_BACKENDS:
            continue
        try:
            beat_times, bpm, extra = _run_backend(backend, instrumental_path)
            beat_times = sorted(float(t) for t in beat_times if 0.0 <= float(t) <= duration + 0.05)
            if not beat_times:
                raise RuntimeError("backend returned no beats")
            selected_backend = backend
            break
        except Exception as exc:
            warnings.append(f"{backend}: {exc}")

    if selected_backend is None:
        raise RuntimeError(f"No beat backend succeeded for song {song}: {'; '.join(warnings)}")

    true_downbeats = extra.get("downbeats")
    if true_downbeats:
        downbeat_times = [float(t) for t in true_downbeats]
        downbeat_payload = {
            "song": song,
            "backend": selected_backend,
            "downbeat_inferred": False,
            "downbeats": [{"index": i, "time": t, "confidence": 1.0} for i, t in enumerate(downbeat_times)],
            "downbeat_times": downbeat_times,
            "downbeat_count": len(downbeat_times),
        }
    else:
        downbeat_payload = _downbeats_payload(song, selected_backend, beat_times, inferred=True)

    confidence = _confidence_for_grid(beat_times, bpm, duration)
    beats_payload = _beats_payload(song, selected_backend, beat_times, bpm, duration, warnings, source_info, confidence)
    write_json(out / f"{song}_beats.json", beats_payload)
    write_json(out / f"{song}_downbeats.json", downbeat_payload)
    _write_plot(
        instrumental_path,
        out / f"{song}_beat_grid_plot.png",
        beat_times,
        downbeat_payload["downbeat_times"],
        f"{song} beat grid ({selected_backend})",
    )

    return {
        "song_id": song,
        "song": song,
        "backend": selected_backend,
        "source_audio": source_info.get("source"),
        "bpm": bpm,
        "meter": 4,
        "confidence": confidence,
        "beats": [float(t) for t in beat_times],
        "downbeats": downbeat_payload["downbeat_times"],
        "beat_count": len(beat_times),
        "downbeat_count": downbeat_payload["downbeat_count"],
        "downbeat_inferred": downbeat_payload["downbeat_inferred"],
        "instrumental_path": str(instrumental_path.relative_to(session)),
        "audio_source": source_info,
        "warnings": warnings,
    }


def beat_grid_qa(session_dir: str | Path, summaries: list[dict] | None = None) -> dict:
    session = Path(session_dir)
    out = ensure_dir(session / "beat")
    report: dict[str, Any] = {"songs": {}}
    for song in ("A", "B"):
        beats_path = out / f"{song}_beats.json"
        downbeats_path = out / f"{song}_downbeats.json"
        if not beats_path.exists():
            continue
        beats = read_json(beats_path, {})
        downbeats = read_json(downbeats_path, {}) if downbeats_path.exists() else {}
        report["songs"][song] = {
            "backend": beats.get("backend"),
            "bpm": beats.get("bpm"),
            "meter": beats.get("meter", 4),
            "confidence": beats.get("confidence", 0.0),
            "beat_count": beats.get("beat_count", 0),
            "downbeat_count": downbeats.get("downbeat_count", 0),
            "downbeat_inferred": downbeats.get("downbeat_inferred", True),
            "audio_source": beats.get("audio_source", {}),
            "warnings": beats.get("warnings", []),
        }
    if summaries is not None:
        report["run_summaries"] = summaries
    write_json(out / "qa_beat_grid.json", report)
    return report
