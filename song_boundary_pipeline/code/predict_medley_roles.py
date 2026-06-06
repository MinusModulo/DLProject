from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from audio_features import extract_features, fmt_time
from train_medley_role_head_v10 import LightConvMedleyRoleBoundary, pick_peaks


def default_checkpoint() -> Path:
    return Path(__file__).resolve().parents[2] / "models" / "v10_role_head" / "best.pt"


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[LightConvMedleyRoleBoundary, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    args = checkpoint.get("args", {})
    model_class = str(checkpoint.get("model_class", ""))
    if model_class != "LightConvMedleyRoleBoundary":
        raise RuntimeError(f"expected LightConvMedleyRoleBoundary checkpoint, got {model_class or '<missing>'}")
    model = LightConvMedleyRoleBoundary(
        in_dim=int(checkpoint["in_dim"]),
        hidden=int(args.get("hidden", 160)),
        dropout=float(args.get("dropout", 0.24)),
        offset_radius=float(args.get("offset_radius", 1.0)),
        role_dropout=float(args.get("role_dropout", 0.20)),
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    return model, checkpoint


@torch.no_grad()
def predict_roles(
    audio_path: Path,
    checkpoint_path: Path,
    device_name: str,
    entry_threshold: float | None = None,
    exit_threshold: float | None = None,
    min_gap: float | None = None,
    min_time: float | None = None,
    max_peaks: int | None = None,
) -> dict[str, Any]:
    device = torch.device(device_name if device_name != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, checkpoint = load_model(checkpoint_path, device)
    post = dict(checkpoint.get("postprocess", {}))
    hop_seconds = float(checkpoint.get("args", {}).get("hop_seconds", 0.25))
    x, duration = extract_features(audio_path, hop_seconds)
    if x.shape[1] != int(checkpoint["in_dim"]):
        raise ValueError(f"feature dim mismatch: extracted {x.shape[1]}, checkpoint expects {checkpoint['in_dim']}")

    tensor = torch.from_numpy(x).unsqueeze(0).to(device)
    mask = torch.ones((1, tensor.shape[1]), dtype=torch.bool, device=device)
    _boundary_logits, _offsets, _struct_logits, role_logits = model(tensor, mask)
    probs = torch.sigmoid(role_logits)[0].detach().cpu().numpy()
    entry_scores = probs[:, 0]
    exit_scores = probs[:, 1]

    params = {
        "entry_threshold": float(post.get("entry_threshold", 0.9) if entry_threshold is None else entry_threshold),
        "exit_threshold": float(post.get("exit_threshold", 0.9) if exit_threshold is None else exit_threshold),
        "min_gap": float(post.get("min_gap", 8.0) if min_gap is None else min_gap),
        "min_time": float(post.get("min_time", 0.0) if min_time is None else min_time),
        "max_peaks": int(post.get("max_peaks", 4) if max_peaks is None else max_peaks),
    }
    entry = pick_peaks(entry_scores, hop_seconds, params["entry_threshold"], params["min_gap"], params["min_time"], params["max_peaks"])
    exit_ = pick_peaks(exit_scores, hop_seconds, params["exit_threshold"], params["min_gap"], params["min_time"], params["max_peaks"])
    return {
        "audio": str(audio_path),
        "checkpoint": str(checkpoint_path),
        "device": str(device),
        "model_class": str(checkpoint.get("model_class", "")),
        "base_checkpoint": str(checkpoint.get("base_checkpoint") or checkpoint.get("args", {}).get("base_checkpoint", "")),
        "duration": round(float(duration), 3),
        "hop_seconds": hop_seconds,
        "num_frames": int(x.shape[0]),
        "postprocess": params,
        "roles": {
            "entry": [{"time": float(t), "time_text": fmt_time(float(t)), "score": float(score)} for t, score in entry],
            "exit": [{"time": float(t), "time_text": fmt_time(float(t)), "score": float(score)} for t, score in exit_],
        },
        "score_summary": {
            "entry": {"min": float(np.min(entry_scores)), "mean": float(np.mean(entry_scores)), "max": float(np.max(entry_scores))},
            "exit": {"min": float(np.min(exit_scores)), "mean": float(np.mean(exit_scores)), "max": float(np.max(exit_scores))},
        },
        "frame_scores": [
            {"time": round(float(i) * hop_seconds, 3), "entry_score": float(entry_scores[i]), "exit_score": float(exit_scores[i])}
            for i in range(len(entry_scores))
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict A/B medley entry-exit roles using the v10 role-head checkpoint.")
    parser.add_argument("--audio", required=True)
    parser.add_argument("--checkpoint", default=str(default_checkpoint()))
    parser.add_argument("--out")
    parser.add_argument("--entry-threshold", type=float)
    parser.add_argument("--exit-threshold", type=float)
    parser.add_argument("--min-gap", type=float)
    parser.add_argument("--min-time", type=float)
    parser.add_argument("--max-peaks", type=int)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()
    result = predict_roles(
        audio_path=Path(args.audio),
        checkpoint_path=Path(args.checkpoint),
        device_name=args.device,
        entry_threshold=args.entry_threshold,
        exit_threshold=args.exit_threshold,
        min_gap=args.min_gap,
        min_time=args.min_time,
        max_peaks=args.max_peaks,
    )
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
