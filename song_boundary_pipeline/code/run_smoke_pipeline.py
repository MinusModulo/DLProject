from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import torch


STRUCTURES = ["intro", "verse", "chorus", "bridge", "ending"]


def make_boundary_target(boundaries: list[float], n_frames: int, hop: float, sigma: float = 0.45) -> torch.Tensor:
    times = torch.arange(n_frames, dtype=torch.float32) * hop
    y = torch.zeros(n_frames, dtype=torch.float32)
    for t in boundaries:
        y = torch.maximum(y, torch.exp(-0.5 * ((times - float(t)) / sigma) ** 2))
    return y.clamp(0.0, 1.0)


def write_wav(path: Path, duration: float = 16.0, sr: int = 22050, freq: float = 220.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(duration * sr)
    t = np.arange(n, dtype=np.float32) / sr
    signal = 0.12 * np.sin(2.0 * math.pi * freq * t)
    pcm = np.clip(signal * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(pcm.tobytes())


def synthetic_features(seed: int, n_frames: int, in_dim: int, hop: float, events: list[float]) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 0.35, size=(n_frames, in_dim)).astype(np.float32)
    frame_times = np.arange(n_frames, dtype=np.float32) * hop
    for event_idx, event_time in enumerate(events):
        bump = np.exp(-0.5 * ((frame_times - event_time) / 0.35) ** 2).astype(np.float32)
        start = (event_idx * 7) % max(1, in_dim - 6)
        x[:, start : start + 6] += bump[:, None] * (1.5 + 0.15 * event_idx)
    x = (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-5)
    return torch.from_numpy(x.astype(np.float32))


def create_smoke_data(root: Path, n_boundary: int, n_medley: int) -> dict[str, str]:
    data_root = root / "data" / "smoke"
    feature_dir = data_root / "boundary_features"
    medley_dir = data_root / "medley"
    medley_cache = data_root / "medley_cache"
    for directory in (feature_dir, medley_dir / "audio", medley_dir / "annotations", medley_cache):
        directory.mkdir(parents=True, exist_ok=True)

    hop = 0.25
    n_frames = 64
    in_dim = 42
    duration = n_frames * hop
    boundary_manifest = []
    for i in range(n_boundary):
        boundaries = [3.0 + (i % 3) * 0.25, 7.0 + (i % 2) * 0.5, 11.5 + (i % 4) * 0.2]
        x = synthetic_features(100 + i, n_frames, in_dim, hop, boundaries)
        labels = []
        segment_edges = [0.0, *boundaries, duration]
        for j in range(len(segment_edges) - 1):
            labels.append(
                {
                    "onset_time": int(round(segment_edges[j] * 100)),
                    "offset_time": int(round(segment_edges[j + 1] * 100)),
                    "structure": STRUCTURES[j % len(STRUCTURES)],
                }
            )
        out_path = feature_dir / f"song_{i:03d}.pt"
        torch.save(
            {
                "x": x,
                "y": make_boundary_target(boundaries, n_frames, hop),
                "label": labels,
                "boundaries": boundaries,
                "duration": duration,
                "hop_seconds": hop,
            },
            out_path,
        )
        boundary_manifest.append({"song_id": f"song_{i:03d}", "path": str(out_path)})
    (feature_dir / "manifest.json").write_text(json.dumps(boundary_manifest, indent=2), encoding="utf-8")

    medley_items = []
    for i in range(n_medley):
        song_id = f"song_{i:02d}"
        entry = 3.0 + (i % 3) * 0.5
        exit_time = 9.0 + (i % 4) * 0.4
        cuts = [
            {"time": entry, "role": "entry", "section": "entry", "quality": "good"},
            {"time": exit_time, "role": "exit", "section": "exit", "quality": "good"},
        ]
        audio_rel = f"audio/{song_id}.wav"
        ann_rel = f"annotations/{song_id}.json"
        write_wav(medley_dir / audio_rel, duration=duration, freq=220.0 + 15.0 * i)
        (medley_dir / ann_rel).write_text(json.dumps({"song_id": song_id, "cuts": cuts}, indent=2), encoding="utf-8")
        x = synthetic_features(300 + i, n_frames, in_dim, hop, [entry, exit_time])
        torch.save(
            {
                "song_id": song_id,
                "title": f"Smoke song {i:02d}",
                "audio": str(medley_dir / audio_rel),
                "x": x,
                "duration": duration,
                "hop_seconds": hop,
                "cuts": cuts,
            },
            medley_cache / f"{song_id}.pt",
        )
        medley_items.append(
            {
                "song_id": song_id,
                "title": f"Smoke song {i:02d}",
                "has_annotation": True,
                "remote_audio": audio_rel,
                "remote_annotation": ann_rel,
            }
        )
    (medley_dir / "manifest.json").write_text(json.dumps({"items": medley_items}, indent=2), encoding="utf-8")
    (medley_cache / "manifest.json").write_text(
        json.dumps([{"song_id": item["song_id"], "path": str(medley_cache / f"{item['song_id']}.pt")} for item in medley_items], indent=2),
        encoding="utf-8",
    )
    return {
        "feature_dir": str(feature_dir),
        "medley_dir": str(medley_dir),
        "medley_cache": str(medley_cache),
    }


def run_step(name: str, cmd: list[str], cwd: Path, out_dir: Path) -> dict[str, Any]:
    start = time.time()
    proc = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    log_path = out_dir / f"{name}.log"
    log_path.write_text(
        "$ " + " ".join(cmd) + "\n\nSTDOUT\n" + proc.stdout + "\nSTDERR\n" + proc.stderr,
        encoding="utf-8",
    )
    record = {
        "name": name,
        "command": cmd,
        "returncode": proc.returncode,
        "seconds": round(time.time() - start, 3),
        "log": str(log_path),
    }
    if proc.returncode != 0:
        raise RuntimeError(f"{name} failed with exit code {proc.returncode}; see {log_path}")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a full synthetic smoke pipeline for the in-house boundary model.")
    parser.add_argument("--workspace", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--out-dir", default="runs/smoke_pipeline")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--boundary-items", type=int, default=8)
    parser.add_argument("--medley-items", type=int, default=6)
    args = parser.parse_args()

    root = Path(args.workspace).resolve()
    out_dir = (root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = create_smoke_data(root, args.boundary_items, args.medley_items)

    boundary_run = out_dir / "boundary_v10"
    medley_run = out_dir / "medley_v10_ab_cv"
    steps = [
        run_step(
            "train_boundary_v10",
            [
                sys.executable,
                "code/train_boundary_lightconv_v10.py",
                "--feature-dir",
                paths["feature_dir"],
                "--run-dir",
                str(boundary_run),
                "--epochs",
                "1",
                "--batch-size",
                "2",
                "--hidden",
                "32",
                "--dropout",
                "0.10",
                "--grid-mode",
                "coarse",
                "--device",
                args.device,
            ],
            root,
            out_dir,
        ),
        run_step(
            "medley_ab_cv",
            [
                sys.executable,
                "code/run_medley_role_head_cv.py",
                "--data-dir",
                paths["medley_dir"],
                "--cache-dir",
                paths["medley_cache"],
                "--base-checkpoint",
                str(boundary_run / "best.pt"),
                "--out-root",
                str(medley_run),
                "--folds",
                "2",
                "--epochs",
                "1",
                "--seed",
                "142",
                "--device",
                args.device,
                "--train-script",
                "code/train_medley_role_head_v10.py",
                "--train-base",
            ],
            root,
            out_dir,
        ),
    ]

    required = [
        boundary_run / "best.pt",
        boundary_run / "final_report.json",
        medley_run / "cv_summary.json",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"pipeline completed commands but missing outputs: {missing}")

    cv_summary = json.loads((medley_run / "cv_summary.json").read_text(encoding="utf-8"))
    report = {
        "status": "ok",
        "workspace": str(root),
        "paths": paths,
        "steps": steps,
        "outputs": {path.name: str(path) for path in required},
        "ab_aggregate_test": cv_summary.get("aggregate_test", {}),
    }
    report_path = out_dir / "pipeline_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
