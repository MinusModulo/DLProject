from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from .audio_io import ensure_dir, read_json, write_json

ROOT = Path(__file__).resolve().parents[1]

V10_PIPELINE_ROOTS = [
    ROOT / "song_boundary_pipeline",
    Path("/root/DLProject_pipeline_run/song_boundary_pipeline"),
    Path("/root/song_boundary_pipeline"),
]
V10_CHECKPOINTS = [
    ROOT / "models" / "v10" / "best.pt",
    ROOT / "checkpoints" / "v10" / "best.pt",
    Path("/root/song_boundary_pipeline/runs/lightconv_v10_hidden160_f1_e55_seed151/best.pt"),
    Path("/root/DLProject_pipeline_run/song_boundary_pipeline/runs/lightconv_v10_hidden160_f1_e55_seed151/best.pt"),
]
V10_ROLE_CHECKPOINTS = [
    ROOT / "models" / "v10_role_head" / "best.pt",
    ROOT / "checkpoints" / "v10_role_head" / "best.pt",
]


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else None


def v10_pipeline_root() -> Path:
    for root in [_env_path("VOCALBRIDGE_V10_PIPELINE_ROOT"), *V10_PIPELINE_ROOTS]:
        if root and (root / "code" / "predict_boundaries.py").is_file():
            return root
    raise FileNotFoundError("Missing in-house v10 pipeline with code/predict_boundaries.py")


def v10_checkpoint_path() -> Path:
    for path in [_env_path("VOCALBRIDGE_V10_CHECKPOINT"), *V10_CHECKPOINTS]:
        if path and path.is_file():
            return path
    raise FileNotFoundError("Missing in-house v10 checkpoint best.pt")


def v10_role_checkpoint_path() -> Path:
    for path in [_env_path("VOCALBRIDGE_V10_ROLE_CHECKPOINT"), *V10_ROLE_CHECKPOINTS]:
        if path and path.is_file():
            return path
    raise FileNotFoundError("Missing in-house v10 medley role-head checkpoint best.pt")


def run_v10_boundaries(session: str | Path, song: str, device: str | None = None) -> dict[str, Any]:
    session = Path(session)
    pipeline = v10_pipeline_root()
    checkpoint = v10_checkpoint_path()
    out_dir = ensure_dir(session / "boundary_v10")
    out_json = out_dir / f"{song}_boundaries.json"
    cmd = [
        sys.executable,
        str(pipeline / "code" / "predict_boundaries.py"),
        "--audio",
        str(session / "input" / f"{song}_normalized.wav"),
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


def run_v10_roles(session: str | Path, song: str, device: str | None = None) -> dict[str, Any]:
    session = Path(session)
    pipeline = v10_pipeline_root()
    checkpoint = v10_role_checkpoint_path()
    out_dir = ensure_dir(session / "boundary_v10")
    out_json = out_dir / f"{song}_medley_roles.json"
    cmd = [
        sys.executable,
        str(pipeline / "code" / "predict_medley_roles.py"),
        "--audio",
        str(session / "input" / f"{song}_normalized.wav"),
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
        raise RuntimeError(f"v10 role-head prediction failed for Song {song}:\n{proc.stderr or proc.stdout}")
    return read_json(out_json, {}) or {}


def _role_score_at(role_prediction: dict[str, Any], target_time: float, channel: str) -> float:
    frames = role_prediction.get("frame_scores", []) if isinstance(role_prediction, dict) else []
    if not frames:
        return 0.0
    best = min(frames, key=lambda item: abs(float(item.get("time", 0.0) or 0.0) - target_time))
    return float(best.get(f"{channel}_score", 0.0) or 0.0)


def _nearest_role_peak(role_prediction: dict[str, Any], target_time: float, channel: str) -> dict[str, float]:
    peaks = ((role_prediction.get("roles", {}) or {}).get(channel, []) if isinstance(role_prediction, dict) else [])
    if not peaks:
        return {}
    peak = min(peaks, key=lambda item: abs(float(item.get("time", 0.0) or 0.0) - target_time))
    peak_time = float(peak.get("time", 0.0) or 0.0)
    return {
        "time": peak_time,
        "score": float(peak.get("score", 0.0) or 0.0),
        "distance_seconds": abs(peak_time - target_time),
    }


def write_v10_cut_candidates(
    session: str | Path,
    song: str,
    prediction: dict[str, Any],
    role_prediction: dict[str, Any] | None = None,
    max_candidates: int = 16,
) -> dict[str, Any]:
    session = Path(session)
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
        enriched = dict(item)
        enriched.update(
            {
                "boundary_score": boundary_score,
                "role_channel": role_channel,
                "role_score": role_score,
                "combined_score": combined_score,
                "nearest_role_peak": _nearest_role_peak(role_prediction or {}, t, role_channel),
                "role_model": role_model,
                "role_checkpoint": role_checkpoint,
            }
        )
        phrase_start = max(0.0, t - 8.0) if song == "A" else t
        phrase_end = t if song == "A" else t + 8.0
        candidates.append(
            {
                "id": f"{song}_v10_role_{idx:02d}",
                "song": song,
                "role": role,
                "status": "accepted",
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
                "phrase_start": phrase_start,
                "phrase_end": phrase_end,
                "phrase_duration": phrase_end - phrase_start,
                "raw": enriched,
            }
        )
    candidates = sorted(candidates, key=lambda item: item["score"], reverse=True)
    payload = {"song": song, "role": role, "selector": "v10_lightconv_role_head", "candidates": candidates}
    cut_dir = ensure_dir(session / "cut")
    write_json(cut_dir / f"{song}_selected_cuts.json", payload)
    write_json(cut_dir / f"{song}_vocal_cut_candidates.json", payload)
    return payload


def select_session_v10_cutpoints(session: str | Path, device: str | None = None, max_candidates: int = 16) -> dict[str, Any]:
    session = Path(session)
    out: dict[str, Any] = {"selector": "v10_lightconv_role_head", "songs": {}}
    for song in ("A", "B"):
        prediction = run_v10_boundaries(session, song, device=device)
        role_prediction = run_v10_roles(session, song, device=device)
        payload = write_v10_cut_candidates(session, song, prediction, role_prediction, max_candidates=max_candidates)
        out["songs"][song] = {
            "boundary_json": str(session / "boundary_v10" / f"{song}_boundaries.json"),
            "role_json": str(session / "boundary_v10" / f"{song}_medley_roles.json"),
            "candidate_count": len(payload.get("candidates", [])),
        }
    write_json(session / "cut" / "v10_role_head_selection.json", out)
    return out
