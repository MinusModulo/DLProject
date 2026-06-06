from __future__ import annotations

import argparse
import cgi
import json
import mimetypes
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vocalbridge.anyaccomp_backend import generate_anyaccomp
from vocalbridge.audio_io import cut_audio, ensure_dir, export_mp3, fade, read_audio, read_json, write_audio, write_json
from vocalbridge.beat_grid import beat_grid_qa, extract_beat_grid
from vocalbridge.mix_master import endpoint_accomp_gain_db, mix_pair
from vocalbridge.pipeline import prepare_inputs
from vocalbridge.separation import separate_song, separation_qa

STUDIO_ROOT = ROOT / "outputs" / "studio"
STATIC_ROOT = Path(__file__).resolve().parent / "static"
SELECTION_FIELDS = {
    "A_cut",
    "B_cut",
    "A_pre_seconds",
    "B_post_seconds",
    "extra_gap_seconds",
    "left_prompt_seconds",
    "right_prompt_seconds",
}
V10_PIPELINE_ROOTS = [
    Path(os.environ.get("VOCALBRIDGE_V10_PIPELINE", "")),
    ROOT / "song_boundary_pipeline",
    Path("/root/DLProject_pipeline_run/song_boundary_pipeline"),
    Path("/root/song_boundary_pipeline"),
]
V10_CHECKPOINTS = [
    Path(os.environ.get("VOCALBRIDGE_V10_CHECKPOINT", "")),
    ROOT / "models" / "v10" / "best.pt",
    ROOT / "checkpoints" / "v10" / "best.pt",
    Path("/root/song_boundary_pipeline/runs/lightconv_v10_hidden160_f1_e55_seed151/best.pt"),
    Path("/root/DLProject_pipeline_run/song_boundary_pipeline/runs/lightconv_v10_hidden160_f1_e55_seed151/best.pt"),
]
V10_ROLE_CHECKPOINTS = [
    Path(os.environ.get("VOCALBRIDGE_V10_ROLE_CHECKPOINT", "")),
    ROOT / "models" / "v10_role_head" / "best.pt",
    ROOT / "checkpoints" / "v10_role_head" / "best.pt",
]
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


def _ensure_ffmpeg_on_path() -> None:
    if shutil.which("ffmpeg"):
        return
    try:
        import imageio_ffmpeg

        ffmpeg = Path(imageio_ffmpeg.get_ffmpeg_exe())
        shim_dir = Path("/tmp/vocalbridge_ffmpeg_bin")
        shim_dir.mkdir(parents=True, exist_ok=True)
        shim = shim_dir / "ffmpeg"
        if shim.exists() or shim.is_symlink():
            shim.unlink()
        try:
            shim.symlink_to(ffmpeg)
        except OSError:
            shutil.copy2(ffmpeg, shim)
        shim.chmod(0o755)
        os.environ["PATH"] = f"{shim_dir}:{os.environ.get('PATH', '')}"
    except Exception:
        pass


def _patch_scipy_signal_windows() -> None:
    try:
        import scipy.signal as signal

        if not hasattr(signal, "hann"):
            signal.hann = signal.windows.hann
        if not hasattr(signal, "hamming"):
            signal.hamming = signal.windows.hamming
    except Exception:
        pass


def _now() -> float:
    return time.time()


def _json_response(handler: BaseHTTPRequestHandler, payload: dict, status: int = 200) -> None:
    data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def _read_json_body(handler: BaseHTTPRequestHandler) -> dict:
    length = int(handler.headers.get("Content-Length", "0") or 0)
    raw = handler.rfile.read(length) if length else b"{}"
    return json.loads(raw.decode("utf-8") or "{}")


def _project_dir(project_id: str) -> Path:
    safe = "".join(ch for ch in project_id if ch.isalnum() or ch in "_-.")
    if not safe:
        raise ValueError("empty project id")
    return STUDIO_ROOT / safe


def _project_state(project_id: str) -> dict:
    path = _project_dir(project_id) / "project.json"
    data = read_json(path, {})
    data.setdefault("project_id", project_id)
    return data


def _save_project_state(project_id: str, state: dict) -> None:
    write_json(_project_dir(project_id) / "project.json", state)


def _public_file(path: Path) -> str:
    return f"/files/{path.resolve().relative_to(ROOT.resolve()).as_posix()}"


def _candidate_time(cut: dict, fallback: float = 0.0) -> float:
    for key in ("cut_time", "time", "start", "boundary_time"):
        if key in cut:
            try:
                return float(cut[key])
            except Exception:
                pass
    return fallback


def _load_cut_candidates(session: Path, song: str) -> list[dict]:
    path = session / "cut" / f"{song}_selected_cuts.json"
    payload = read_json(path, []) or []
    cuts = payload.get("candidates", []) if isinstance(payload, dict) else payload
    out = []
    for idx, cut in enumerate(cuts):
        if not isinstance(cut, dict):
            continue
        t = _candidate_time(cut)
        out.append(
            {
                "id": str(cut.get("id", f"{song}_{idx}")),
                "time": t,
                "score": float(cut.get("score", 0.0) or 0.0),
                "label": str(cut.get("structure_label", cut.get("label", "")) or ""),
                "selector": str(cut.get("selector", "")) or "",
                "manual": bool(cut.get("manual", False)),
                "phrase_start": float(cut.get("phrase_start", max(0.0, t - 8.0)) or max(0.0, t - 8.0)),
                "phrase_end": float(cut.get("phrase_end", t + 8.0) or t + 8.0),
                "raw": cut,
            }
        )
    return sorted(out, key=lambda item: item["time"])


def _v10_pipeline_root() -> Path:
    for root in V10_PIPELINE_ROOTS:
        if root and (root / "code" / "predict_boundaries.py").is_file():
            return root
    raise FileNotFoundError(
        "Missing in-house v10 pipeline. Expected song_boundary_pipeline/code/predict_boundaries.py "
        "under DLProject, /root/DLProject_pipeline_run, or /root/song_boundary_pipeline."
    )


def _v10_checkpoint_path() -> Path:
    for path in V10_CHECKPOINTS:
        if path and path.is_file():
            return path
    searched = "\n".join(str(path) for path in V10_CHECKPOINTS if path)
    raise FileNotFoundError(
        "Missing in-house v10 checkpoint best.pt. Put it at one of these paths or set "
        f"VOCALBRIDGE_V10_CHECKPOINT:\n{searched}"
    )


def _v10_role_checkpoint_path() -> Path:
    for path in V10_ROLE_CHECKPOINTS:
        if path and path.is_file():
            return path
    searched = "\n".join(str(path) for path in V10_ROLE_CHECKPOINTS if path)
    raise FileNotFoundError(
        "Missing v10 medley role-head checkpoint best.pt. Put it at one of these paths or set "
        + "VOCALBRIDGE_V10_ROLE_CHECKPOINT:\n"
        + searched
    )


def _run_v10_boundaries(session: Path, song: str, device: str) -> dict:
    pipeline = _v10_pipeline_root()
    checkpoint = _v10_checkpoint_path()
    audio = session / "input" / f"{song}_normalized.wav"
    out_dir = ensure_dir(session / "boundary_v10")
    out_json = out_dir / f"{song}_boundaries.json"
    cmd = [
        sys.executable,
        str(pipeline / "code" / "predict_boundaries.py"),
        "--audio",
        str(audio),
        "--checkpoint",
        str(checkpoint),
        "--out",
        str(out_json),
        "--threshold",
        os.environ.get("VOCALBRIDGE_V10_THRESHOLD", "0.58"),
        "--min-gap",
        os.environ.get("VOCALBRIDGE_V10_MIN_GAP", "8.0"),
        "--min-time",
        os.environ.get("VOCALBRIDGE_V10_MIN_TIME", "5.0"),
        "--max-peaks",
        os.environ.get("VOCALBRIDGE_V10_MAX_PEAKS", "16"),
        "--device",
        "cuda" if device == "cuda" else "cpu",
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{pipeline / 'code'}:{env.get('PYTHONPATH', '')}"
    proc = subprocess.run(cmd, cwd=str(pipeline), env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(f"v10 boundary prediction failed for Song {song}:\n{proc.stderr or proc.stdout}")
    return read_json(out_json, {}) or {}


def _run_v10_roles(session: Path, song: str, device: str) -> dict:
    pipeline = _v10_pipeline_root()
    checkpoint = _v10_role_checkpoint_path()
    audio = session / "input" / f"{song}_normalized.wav"
    out_dir = ensure_dir(session / "boundary_v10")
    out_json = out_dir / f"{song}_medley_roles.json"
    cmd = [
        sys.executable,
        str(pipeline / "code" / "predict_medley_roles.py"),
        "--audio",
        str(audio),
        "--checkpoint",
        str(checkpoint),
        "--out",
        str(out_json),
        "--device",
        "cuda" if device == "cuda" else "cpu",
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{pipeline / 'code'}:{env.get('PYTHONPATH', '')}"
    proc = subprocess.run(cmd, cwd=str(pipeline), env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(
            f"v10 role-head prediction failed for Song {song}:\n"
            + (proc.stderr or proc.stdout)
        )
    return read_json(out_json, {}) or {}


def _role_score_at(role_prediction: dict, target_time: float, channel: str) -> float:
    frames = role_prediction.get("frame_scores", []) if isinstance(role_prediction, dict) else []
    if not frames:
        return 0.0
    best = min(frames, key=lambda item: abs(float(item.get("time", 0.0) or 0.0) - target_time))
    return float(best.get(f"{channel}_score", 0.0) or 0.0)


def _nearest_role_peak(role_prediction: dict, target_time: float, channel: str) -> dict:
    peaks = ((role_prediction.get("roles", {}) or {}).get(channel, []) if isinstance(role_prediction, dict) else [])
    if not peaks:
        return {}
    peak = min(peaks, key=lambda item: abs(float(item.get("time", 0.0) or 0.0) - target_time))
    return {
        "time": float(peak.get("time", 0.0) or 0.0),
        "score": float(peak.get("score", 0.0) or 0.0),
        "distance_seconds": abs(float(peak.get("time", 0.0) or 0.0) - target_time),
    }


def _write_v10_cut_candidates(session: Path, song: str, prediction: dict, role_prediction: dict | None = None, max_candidates: int = 16) -> None:
    candidates = []
    role = "A_out" if song == "A" else "B_in"
    role_channel = "exit" if song == "A" else "entry"
    role_model = str((role_prediction or {}).get("model_class", ""))
    role_checkpoint = str((role_prediction or {}).get("checkpoint", ""))
    for idx, item in enumerate(prediction.get("boundaries", [])[:max_candidates]):
        t = float(item.get("time", 0.0) or 0.0)
        boundary_score = float(item.get("score", 0.0) or 0.0)
        role_score = _role_score_at(role_prediction or {}, t, role_channel)
        combined_score = 0.65 * boundary_score + 0.35 * role_score
        role_peak = _nearest_role_peak(role_prediction or {}, t, role_channel)
        enriched = dict(item)
        enriched.update(
            {
                "boundary_score": boundary_score,
                "role_channel": role_channel,
                "role_score": role_score,
                "combined_score": combined_score,
                "nearest_role_peak": role_peak,
                "role_model": role_model,
                "role_checkpoint": role_checkpoint,
            }
        )
        candidates.append(
            {
                "id": f"{song}_v10_role_{idx:02d}",
                "song": song,
                "role": role,
                "selector": "v10_lightconv_role_head",
                "cut_time": t,
                "time": t,
                "score": combined_score,
                "boundary_score": boundary_score,
                "role_score": role_score,
                "role_channel": role_channel,
                "role_model": role_model,
                "role_checkpoint": role_checkpoint,
                "structure_label": f"boundary+{role_channel}",
                "phrase_start": max(0.0, t - 8.0),
                "phrase_end": t + 8.0,
                "raw": enriched,
            }
        )
    candidates = sorted(candidates, key=lambda item: item["score"], reverse=True)
    payload = {"song": song, "role": role, "selector": "v10_lightconv_role_head", "candidates": candidates}
    cut_dir = ensure_dir(session / "cut")
    write_json(cut_dir / f"{song}_selected_cuts.json", payload)
    write_json(cut_dir / f"{song}_vocal_cut_candidates.json", payload)


def _save_studio_cut_candidates(project_id: str, song: str, cuts: list[dict], selected_id: str | None = None) -> dict:
    song = song.upper()
    if song not in {"A", "B"}:
        raise ValueError("song must be A or B")
    session = _project_dir(project_id)
    role = "A_out" if song == "A" else "B_in"
    normalized = []
    for idx, cut in enumerate(cuts):
        if not isinstance(cut, dict):
            continue
        try:
            t = max(0.0, float(cut.get("time", cut.get("cut_time", 0.0)) or 0.0))
        except Exception:
            continue
        cut_id = str(cut.get("id") or f"{song}_manual_{idx}_{int(round(t * 1000))}")
        raw = cut.get("raw") if isinstance(cut.get("raw"), dict) else {}
        manual = bool(cut.get("manual", raw.get("manual", False)))
        selector = str(cut.get("selector") or raw.get("selector") or ("studio_manual" if manual else "v10_lightconv"))
        label = str(cut.get("label") or cut.get("structure_label") or raw.get("structure_label") or raw.get("label") or ("manual" if manual else "boundary"))
        score = float(cut.get("score", 1.0) or 0.0)
        default_phrase_start = max(0.0, t - 8.0) if song == "A" else t
        default_phrase_end = t if song == "A" else t + 8.0
        normalized.append(
            {
                "id": cut_id,
                "song": song,
                "role": role,
                "selector": selector,
                "cut_time": t,
                "time": t,
                "score": score,
                "structure_label": label,
                "label": label,
                "phrase_start": float(cut.get("phrase_start", default_phrase_start) or default_phrase_start),
                "phrase_end": float(cut.get("phrase_end", default_phrase_end) or default_phrase_end),
                "manual": manual,
                "raw": raw,
            }
        )
    normalized.sort(key=lambda item: item["time"])
    payload = {"song": song, "role": role, "selector": "studio_manual", "candidates": normalized}
    cut_dir = ensure_dir(session / "cut")
    write_json(cut_dir / f"{song}_selected_cuts.json", payload)
    write_json(cut_dir / f"{song}_vocal_cut_candidates.json", payload)

    state = _project_state(project_id)
    selection = state.setdefault("selection", {})
    chosen = next((item for item in normalized if item["id"] == selected_id), None) or (normalized[0] if normalized else None)
    if chosen:
        selection[f"{song}_cut"] = float(chosen["time"])
    else:
        selection[f"{song}_cut"] = None
    _save_project_state(project_id, state)
    return {"ok": True, "song": song, "selected_id": chosen["id"] if chosen else None, "cuts": _load_cut_candidates(session, song), "project": state}


def _times_from_payload(payload: object, *keys: str) -> list[float]:
    values: list[object] = []
    if isinstance(payload, dict):
        for key in keys:
            if key in payload and payload[key]:
                values = payload[key]
                break
        if not values:
            for key in keys:
                item_key = key.removesuffix("_times")
                items = payload.get(item_key, [])
                if isinstance(items, list) and items and isinstance(items[0], dict):
                    values = [item.get("time") for item in items]
                    break
    elif isinstance(payload, list):
        values = payload

    out: list[float] = []
    for item in values if isinstance(values, list) else []:
        try:
            out.append(float(item["time"] if isinstance(item, dict) else item))
        except Exception:
            continue
    return sorted(t for t in out if t >= 0.0)


def _song_analysis(session: Path, song: str) -> dict:
    beats_payload = read_json(session / "beat" / f"{song}_beats.json", {}) or {}
    down_payload = read_json(session / "beat" / f"{song}_downbeats.json", {}) or {}
    beats = _times_from_payload(beats_payload, "beat_times", "beats")
    downbeats = _times_from_payload(down_payload, "downbeat_times", "downbeats")

    segments = []
    v10 = read_json(session / "boundary_v10" / f"{song}_boundaries.json", {}) or {}
    last = 0.0
    for idx, item in enumerate(v10.get("boundaries", [])):
        t = float(item.get("time", 0.0) or 0.0)
        if t > last:
            segments.append({"start": last, "end": t, "label": f"v10 {idx}", "index": idx})
            last = t
    duration = float(v10.get("duration", 0.0) or 0.0)
    if duration > last:
        segments.append({"start": last, "end": duration, "label": "v10 end", "index": len(segments)})
    return {
        "beats": beats,
        "downbeats": downbeats,
        "segments": sorted(segments, key=lambda item: item["start"]),
    }


def _waveform(audio_path: Path, points: int = 1200) -> dict:
    audio, sr = read_audio(audio_path, mono=True)
    mono = audio[:, 0]
    duration = float(len(mono) / sr) if sr else 0.0
    if len(mono) == 0:
        peaks = []
    else:
        bins = min(points, max(1, len(mono)))
        edges = [round(i * len(mono) / bins) for i in range(bins + 1)]
        peaks = []
        for i in range(bins):
            seg = mono[edges[i] : edges[i + 1]]
            peaks.append(float(max(abs(seg.min(initial=0.0)), abs(seg.max(initial=0.0)))) if len(seg) else 0.0)
    return {"duration": duration, "sample_rate": sr, "peaks": peaks}


def _project_payload(project_id: str) -> dict:
    state = _project_state(project_id)
    session = Path(state.get("session_dir", _project_dir(project_id)))
    songs = {}
    for song in ("A", "B"):
        normalized = session / "input" / f"{song}_normalized.wav"
        original = session / "input" / f"{song}_original.wav"
        source = normalized if normalized.exists() else original
        if source.exists():
            songs[song] = {
                "audio_url": _public_file(source),
                "waveform": _waveform(source),
                "cuts": _load_cut_candidates(session, song),
                "analysis": _song_analysis(session, song),
                "stems": {
                    stem: _public_file(session / "separation" / song / f"{stem}.wav")
                    for stem in ("vocals", "drums", "bass", "other")
                    if (session / "separation" / song / f"{stem}.wav").exists()
                },
            }
    return {"project": state, "songs": songs}


def _set_job(job_id: str, **fields) -> None:
    with JOBS_LOCK:
        job = JOBS.setdefault(job_id, {})
        job.update(fields)
        job["updated_at"] = _now()


def _run_analyze_job(job_id: str, project_id: str, selector: str, device: str) -> None:
    try:
        _patch_scipy_signal_windows()
        session = _project_dir(project_id)
        state = _project_state(project_id)
        uploads = state.get("uploads", {})
        if "A" not in uploads or "B" not in uploads:
            raise RuntimeError("Upload both Song A and Song B before analyzing.")
        _set_job(job_id, status="running", message="Preparing inputs")
        prepare_inputs(uploads["A"], uploads["B"], session)
        for song in ("A", "B"):
            _set_job(job_id, message=f"Separating Song {song}")
            separate_song(session / "input" / f"{song}_normalized.wav", session / "separation" / song)
        separation_qa(session)
        beat_summaries = []
        for song in ("A", "B"):
            _set_job(job_id, message=f"Extracting beat grid for Song {song}")
            beat_summaries.append(extract_beat_grid(session, song))
        beat_grid_qa(session, beat_summaries)
        _set_job(job_id, message="Running in-house v10 boundary model")
        for song in ("A", "B"):
            prediction = _run_v10_boundaries(session, song, device)
            _set_job(job_id, message=f"Running v10 medley role head for Song {song}")
            role_prediction = _run_v10_roles(session, song, device)
            _write_v10_cut_candidates(session, song, prediction, role_prediction)
        state["analyzed_at"] = _now()
        state["selector"] = "v10_lightconv_role_head"
        state["role_head_checkpoint"] = str(_v10_role_checkpoint_path())
        state["session_dir"] = str(session)
        a_cuts = _load_cut_candidates(session, "A")
        b_cuts = _load_cut_candidates(session, "B")
        state.setdefault("selection", {})
        if a_cuts:
            state["selection"].setdefault("A_cut", a_cuts[0]["time"])
        if b_cuts:
            state["selection"].setdefault("B_cut", b_cuts[0]["time"])
        state["selection"].setdefault("A_pre_seconds", 12.0)
        state["selection"].setdefault("B_post_seconds", 12.0)
        state["selection"].setdefault("extra_gap_seconds", 0.0)
        state["selection"].setdefault("left_prompt_seconds", 2.0)
        state["selection"].setdefault("right_prompt_seconds", 2.0)
        _save_project_state(project_id, state)
        _set_job(job_id, status="done", message="Analysis complete", result=_project_payload(project_id))
    except Exception as exc:
        _set_job(job_id, status="error", message=str(exc), traceback=traceback.format_exc())


def _generate_splice(project_id: str, selection: dict) -> dict:
    session = _project_dir(project_id)
    state = _project_state(project_id)
    sel = state.setdefault("selection", {})
    sel.update({k: float(v) for k, v in selection.items() if k in SELECTION_FIELDS})
    a_cut = float(sel.get("A_cut", 0.0))
    b_cut = float(sel.get("B_cut", 0.0))
    a_pre = max(0.5, float(sel.get("A_pre_seconds", 12.0)))
    b_post = max(0.5, float(sel.get("B_post_seconds", 12.0)))
    gap_s = max(0.0, float(sel.get("extra_gap_seconds", 0.0)))

    a_audio, sr = read_audio(session / "input" / "A_normalized.wav")
    b_audio, _ = read_audio(session / "input" / "B_normalized.wav", target_sr=sr)
    a_seg = cut_audio(a_audio, sr, max(0.0, a_cut - a_pre), a_cut)
    b_seg = cut_audio(b_audio, sr, b_cut, b_cut + b_post)
    if len(a_seg) == 0 or len(b_seg) == 0:
        raise RuntimeError("Selected endpoints produce an empty A or B segment.")
    channels = max(a_seg.shape[1], b_seg.shape[1])
    if a_seg.shape[1] != channels:
        import numpy as np

        a_seg = np.repeat(a_seg.mean(axis=1, keepdims=True), channels, axis=1)
    if b_seg.shape[1] != channels:
        import numpy as np

        b_seg = np.repeat(b_seg.mean(axis=1, keepdims=True), channels, axis=1)
    import numpy as np

    gap = np.zeros((int(round(gap_s * sr)), channels), dtype=np.float32)
    out_audio = np.concatenate([fade(a_seg, sr, 0.04), gap, fade(b_seg, sr, 0.04)], axis=0)
    out_dir = ensure_dir(session / "manual_splice")
    wav = out_dir / "manual_splice.wav"
    mp3 = out_dir / "manual_splice.mp3"
    write_audio(wav, out_audio, sr)
    export_mp3(wav, mp3)
    payload = {
        "project_id": project_id,
        "selection": sel,
        "wav": str(wav),
        "mp3": str(mp3),
        "wav_url": _public_file(wav),
        "mp3_url": _public_file(mp3),
        "duration": float(len(out_audio) / sr),
    }
    write_json(out_dir / "manual_splice.json", payload)
    state["last_splice"] = payload
    _save_project_state(project_id, state)
    return payload


def _match_channels(audio: np.ndarray, channels: int) -> np.ndarray:
    if audio.ndim == 1:
        audio = audio[:, None]
    if audio.shape[1] == channels:
        return audio
    mono = audio.mean(axis=1, keepdims=True)
    return np.repeat(mono, channels, axis=1)


def _make_generation_candidate(session: Path, selection: dict) -> tuple[Path, dict]:
    a_cut = float(selection.get("A_cut", 0.0))
    b_cut = float(selection.get("B_cut", 0.0))
    a_pre = max(1.0, float(selection.get("A_pre_seconds", 12.0)))
    b_post = max(1.0, float(selection.get("B_post_seconds", 12.0)))
    gap_s = max(0.0, float(selection.get("extra_gap_seconds", 0.0)))
    left_prompt = max(0.0, float(selection.get("left_prompt_seconds", 2.0)))
    right_prompt = max(0.0, float(selection.get("right_prompt_seconds", 2.0)))
    cand = ensure_dir(session / "candidates" / "studio_selected")
    for child in cand.glob("sample_*"):
        if child.is_dir():
            shutil.rmtree(child)

    a_vocal, sr = read_audio(session / "separation" / "A" / "vocals.wav")
    b_vocal, _ = read_audio(session / "separation" / "B" / "vocals.wav", target_sr=sr)
    a_start = max(0.0, a_cut - a_pre)
    b_end = min(len(b_vocal) / sr, b_cut + b_post)
    a_seg = fade(cut_audio(a_vocal, sr, a_start, a_cut), sr, fade_seconds=0.06)
    b_seg = fade(cut_audio(b_vocal, sr, b_cut, b_end), sr, fade_seconds=0.06)
    if len(a_seg) == 0 or len(b_seg) == 0:
        raise RuntimeError("Selected endpoints produce an empty A or B vocal segment.")
    channels = max(a_seg.shape[1], b_seg.shape[1])
    a_seg = _match_channels(a_seg, channels)
    b_seg = _match_channels(b_seg, channels)
    gap = np.zeros((int(round(gap_s * sr)), channels), dtype=np.float32)
    stitched = np.concatenate([a_seg, gap, b_seg], axis=0)
    write_audio(cand / "A_phrase.wav", a_seg, sr)
    write_audio(cand / "B_phrase.wav", b_seg, sr)
    write_audio(cand / "stitched_vocal.wav", stitched, sr)
    write_audio(cand / "click_track.wav", np.zeros_like(stitched), sr)
    meta = {
        "status": "studio_selected",
        "A_phrase": {"start": a_start, "end": a_cut, "duration": len(a_seg) / sr},
        "B_phrase": {"start": b_cut, "end": b_end, "duration": len(b_seg) / sr},
        "A_cut_time": a_cut,
        "B_cut_time": b_cut,
        "gap_seconds": gap_s,
        "gap_beats": 0,
        "prompt_layout": {
            "left_prompt_seconds": left_prompt,
            "right_prompt_seconds": right_prompt,
            "total_seconds": len(stitched) / sr,
        },
        "edit_mode": "ilvr_light",
        "ilvr": {"lambda_max": 0.08, "lambda_min": 0.01, "beta": 1.5, "pull_until_t": 0.5},
        "selection": selection,
    }
    write_json(cand / "metadata.json", meta)
    write_json(cand / "beat_grid.json", {"gap_seconds": gap_s, "transition_seconds": len(stitched) / sr})
    return cand, meta


def _generate_full_song_from_transition(session: Path, cand: Path, transition_wav: Path, selection: dict, out_dir: Path) -> dict:
    a_cut = float(selection.get("A_cut", 0.0))
    b_cut = float(selection.get("B_cut", 0.0))
    a_full, sr = read_audio(session / "input" / "A_normalized.wav")
    b_full, _ = read_audio(session / "input" / "B_normalized.wav", target_sr=sr)
    transition, _ = read_audio(transition_wav, target_sr=sr)
    channels = max(a_full.shape[1], b_full.shape[1], transition.shape[1])
    a_full = _match_channels(a_full, channels)
    b_full = _match_channels(b_full, channels)
    transition = _match_channels(transition, channels)
    meta = read_json(cand / "metadata.json", {}) or {}
    a_start = float(meta.get("A_phrase", {}).get("start", max(0.0, a_cut - float(selection.get("A_pre_seconds", 12.0)))))
    b_end = float(meta.get("B_phrase", {}).get("end", b_cut + float(selection.get("B_post_seconds", 12.0))))
    intro = cut_audio(a_full, sr, 0.0, a_start)
    outro = cut_audio(b_full, sr, b_end, len(b_full) / sr)
    full = np.concatenate([intro, fade(transition, sr, 0.04), outro], axis=0)
    full_wav = out_dir / "full_song.wav"
    full_mp3 = out_dir / "full_song.mp3"
    write_audio(full_wav, full, sr)
    export_mp3(full_wav, full_mp3)
    return {"wav": full_wav, "mp3": full_mp3, "duration": float(len(full) / sr)}


def _endpoint_accomp_gain_for_selection(session: Path, accomp_wav: Path, selection: dict, window_seconds: float = 2.0) -> tuple[float, dict]:
    a_cut = float(selection.get("A_cut", 0.0))
    b_cut = float(selection.get("B_cut", 0.0))
    a_full, sr = read_audio(session / "input" / "A_normalized.wav")
    b_full, _ = read_audio(session / "input" / "B_normalized.wav", target_sr=sr)
    accomp, _ = read_audio(accomp_wav, target_sr=sr)
    n = max(1, int(round(window_seconds * sr)))
    a_end = max(0, min(len(a_full), int(round(a_cut * sr))))
    b_start = max(0, min(len(b_full), int(round(b_cut * sr))))
    target_left = a_full[max(0, a_end - n) : a_end]
    target_right = b_full[b_start : min(len(b_full), b_start + n)]
    source_left = accomp[: min(len(accomp), n)]
    source_right = accomp[max(0, len(accomp) - n) :]
    gain_db, meta = endpoint_accomp_gain_db(target_left, target_right, source_left, source_right, window_seconds=window_seconds)
    meta.update({"target_left": "A_before_cut", "target_right": "B_after_cut", "source_left": "accompaniment_start", "source_right": "accompaniment_end"})
    return gain_db, meta


def _run_generate_job(job_id: str, project_id: str, selection: dict) -> None:
    try:
        session = _project_dir(project_id)
        state = _project_state(project_id)
        sel = state.setdefault("selection", {})
        sel.update({k: float(v) for k, v in selection.items() if k in SELECTION_FIELDS})
        if sel.get("A_cut") is None or sel.get("B_cut") is None:
            raise RuntimeError("Select both Song A and Song B cut points before generation.")
        left_prompt = max(0.0, float(sel.get("left_prompt_seconds", 2.0)))
        right_prompt = max(0.0, float(sel.get("right_prompt_seconds", 2.0)))
        _set_job(job_id, status="running", message="Preparing selected vocal segment")
        cand, cand_meta = _make_generation_candidate(session, sel)
        sample = ensure_dir(cand / "sample_00")
        _set_job(job_id, message="Running AnyAccomp")
        gen_meta = generate_anyaccomp(
            cand / "stitched_vocal.wav",
            sample,
            seed=0,
            device="cuda",
            n_timesteps=50,
            cfg=3.0,
            fallback_on_error=False,
            edit_modes=["ilvr"],
            ilvr_lambda_max=0.08,
            ilvr_lambda_min=0.01,
            ilvr_beta=1.5,
            ilvr_pull_until_t=0.5,
            left_prompt_seconds=left_prompt,
            right_prompt_seconds=right_prompt,
        )
        _set_job(job_id, message="Mixing transition and full song")
        accomp_gain_db, volume_alignment = _endpoint_accomp_gain_for_selection(session, sample / "accompaniment.wav", sel)
        mix_pair(
            cand / "stitched_vocal.wav",
            sample / "accompaniment.wav",
            sample,
            accomp_gain_db=accomp_gain_db,
            volume_alignment=volume_alignment,
        )
        out = ensure_dir(session / "aa_generate")
        shutil.copy2(sample / "mixed.wav", out / "transition_mix.wav")
        shutil.copy2(sample / "mixed_preview.mp3", out / "transition_mix.mp3")
        shutil.copy2(sample / "accompaniment.wav", out / "accompaniment.wav")
        export_mp3(out / "accompaniment.wav", out / "accompaniment.mp3")
        full = _generate_full_song_from_transition(session, cand, out / "transition_mix.wav", sel, out)
        asset_version = f"{int(time.time() * 1000)}_{job_id[:8]}"

        def versioned(path: Path) -> str:
            return f"{_public_file(path)}?v={asset_version}"

        payload = {
            "project_id": project_id,
            "candidate": str(cand),
            "sample": str(sample),
            "asset_version": asset_version,
            "generated_at": time.time(),
            "selection": sel,
            "candidate_meta": cand_meta,
            "generation": gen_meta,
            "transition_wav": str(out / "transition_mix.wav"),
            "transition_mp3": str(out / "transition_mix.mp3"),
            "transition_wav_url": versioned(out / "transition_mix.wav"),
            "transition_mp3_url": versioned(out / "transition_mix.mp3"),
            "accompaniment_wav_url": versioned(out / "accompaniment.wav"),
            "accompaniment_mp3_url": versioned(out / "accompaniment.mp3"),
            "full_wav": str(full["wav"]),
            "full_mp3": str(full["mp3"]),
            "full_wav_url": versioned(full["wav"]),
            "full_mp3_url": versioned(full["mp3"]),
            "full_duration": full["duration"],
        }
        write_json(out / "summary.json", payload)
        state["last_aa_generation"] = payload
        _save_project_state(project_id, state)
        _set_job(job_id, status="done", message="AnyAccomp generation complete", result=payload)
    except Exception as exc:
        _set_job(job_id, status="error", message=str(exc), traceback=traceback.format_exc())


class StudioHandler(BaseHTTPRequestHandler):
    server_version = "VocalBridgeStudio/0.1"

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("[%s] %s\n" % (self.log_date_time_string(), fmt % args))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path == "/":
                self._serve_file(STATIC_ROOT / "index.html")
            elif path.startswith("/static/"):
                self._serve_file(STATIC_ROOT / unquote(path.removeprefix("/static/")))
            elif path.startswith("/files/"):
                rel = Path(unquote(path.removeprefix("/files/")))
                target = (ROOT / rel).resolve()
                if not target.is_relative_to(ROOT.resolve()):
                    raise PermissionError("invalid file path")
                self._serve_file(target)
            elif path.startswith("/api/projects/"):
                project_id = path.rsplit("/", 1)[-1]
                _json_response(self, _project_payload(project_id))
            elif path.startswith("/api/jobs/"):
                job_id = path.rsplit("/", 1)[-1]
                with JOBS_LOCK:
                    job = JOBS.get(job_id, {"status": "missing", "message": "Unknown job"})
                _json_response(self, job, 404 if job.get("status") == "missing" else 200)
            else:
                _json_response(self, {"error": "not found"}, 404)
        except Exception as exc:
            _json_response(self, {"error": str(exc)}, 500)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/upload":
                self._handle_upload()
            elif parsed.path == "/api/analyze":
                body = _read_json_body(self)
                project_id = body["project_id"]
                selector = "v10_lightconv"
                device = body.get("device", "cuda")
                job_id = uuid.uuid4().hex
                _set_job(job_id, status="queued", message="Queued")
                thread = threading.Thread(target=_run_analyze_job, args=(job_id, project_id, selector, device), daemon=True)
                thread.start()
                _json_response(self, {"job_id": job_id})
            elif parsed.path == "/api/selection":
                body = _read_json_body(self)
                project_id = body.pop("project_id")
                state = _project_state(project_id)
                state.setdefault("selection", {}).update(body)
                _save_project_state(project_id, state)
                _json_response(self, {"ok": True, "project": state})
            elif parsed.path == "/api/cuts":
                body = _read_json_body(self)
                project_id = body["project_id"]
                song = body["song"]
                cuts = body.get("cuts", [])
                selected_id = body.get("selected_id")
                if not isinstance(cuts, list):
                    raise ValueError("cuts must be a list")
                _json_response(self, _save_studio_cut_candidates(project_id, song, cuts, selected_id))
            elif parsed.path == "/api/splice":
                body = _read_json_body(self)
                project_id = body.pop("project_id")
                _json_response(self, _generate_splice(project_id, body))
            elif parsed.path == "/api/generate":
                body = _read_json_body(self)
                project_id = body.pop("project_id")
                job_id = uuid.uuid4().hex
                _set_job(job_id, status="queued", message="Queued AnyAccomp generation")
                thread = threading.Thread(target=_run_generate_job, args=(job_id, project_id, body), daemon=True)
                thread.start()
                _json_response(self, {"job_id": job_id})
            else:
                _json_response(self, {"error": "not found"}, 404)
        except Exception as exc:
            _json_response(self, {"error": str(exc), "traceback": traceback.format_exc()}, 500)

    def _handle_upload(self) -> None:
        form = cgi.FieldStorage(fp=self.rfile, headers=self.headers, environ={"REQUEST_METHOD": "POST", "CONTENT_TYPE": self.headers.get("Content-Type", "")})
        project_id = form.getfirst("project_id") or f"studio_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        session = ensure_dir(_project_dir(project_id))
        upload_dir = ensure_dir(session / "uploads")
        uploads = {}
        for song, field_name in (("A", "song_a"), ("B", "song_b")):
            item = form[field_name] if field_name in form else None
            if item is not None and getattr(item, "file", None) and item.filename:
                suffix = Path(item.filename).suffix or ".wav"
                dst = upload_dir / f"{song}{suffix}"
                with dst.open("wb") as fh:
                    shutil.copyfileobj(item.file, fh)
                uploads[song] = str(dst)
        if not uploads:
            raise RuntimeError("No audio files uploaded.")
        state = _project_state(project_id)
        state["project_id"] = project_id
        state["session_dir"] = str(session)
        state.setdefault("uploads", {}).update(uploads)
        state["updated_at"] = _now()
        _save_project_state(project_id, state)
        _json_response(self, {"project_id": project_id, "project": state})

    def _serve_file(self, path: Path) -> None:
        path = path.resolve()
        if not path.exists() or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        file_size = path.stat().st_size
        range_header = self.headers.get("Range", "")
        start = 0
        end = file_size - 1
        status = 200

        if range_header.startswith("bytes="):
            spec = range_header.removeprefix("bytes=").split(",", 1)[0].strip()
            try:
                left, _, right = spec.partition("-")
                if left:
                    start = int(left)
                    end = int(right) if right else file_size - 1
                else:
                    suffix = int(right)
                    start = max(0, file_size - suffix)
                    end = file_size - 1
                if start < 0 or end < start or start >= file_size:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.send_header("Accept-Ranges", "bytes")
                    self.end_headers()
                    return
                end = min(end, file_size - 1)
                status = 206
            except Exception:
                start = 0
                end = file_size - 1
                status = 200

        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.end_headers()
        with path.open("rb") as fh:
            fh.seek(start)
            remaining = length
            while remaining > 0:
                chunk = fh.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    _ensure_ffmpeg_on_path()
    parser = argparse.ArgumentParser(description="Run the VocalBridge Studio frontend.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7870)
    args = parser.parse_args()
    ensure_dir(STUDIO_ROOT)
    server = ReusableThreadingHTTPServer((args.host, args.port), StudioHandler)
    print(f"VocalBridge Studio running at http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
