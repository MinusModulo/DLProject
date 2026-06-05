from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch

from audio_features import extract_features, fmt_time
from train_boundary_lightconv_v10 import LightConvOffsetBoundary
from v10_training_utils import pick_peaks_with_offsets
from v10_sequence_utils import match_f1


DEFAULT_CHECKPOINT = "runs/lightconv_v10/best.pt"
DEFAULT_POSTPROCESS = {
    "threshold": 0.58,
    "min_gap": 10.0,
    "min_time": 5.0,
    "max_peaks": 12,
}


def parse_label(path: Path) -> list[float]:
    boundaries: list[float] = []
    text = path.read_text(encoding="utf-8", errors="ignore")
    for line in text.splitlines():
        match = re.match(r'\s*(\d+)\s+(\d+)\s+"?([^"]+)"?', line.strip())
        if not match:
            continue
        onset_cs = int(match.group(1))
        if onset_cs > 5:
            boundaries.append(round(onset_cs / 100.0, 2))
    return sorted(set(boundaries))


def load_postprocess(path: Path) -> dict[str, Any]:
    params = dict(DEFAULT_POSTPROCESS)
    if not path.is_file():
        return params
    data = json.loads(path.read_text(encoding="utf-8"))
    if "selections" in data:
        selected = data["selections"].get("f1", {}).get("tolerances", {}).get("1.0", {})
        params.update(selected.get("params", {}))
        return params
    best = data.get("best", data.get("metrics", data))
    params.update({key: best[key] for key in params if key in best})
    return params


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[LightConvOffsetBoundary, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    args = checkpoint.get("args", {})
    model = LightConvOffsetBoundary(
        in_dim=int(checkpoint["in_dim"]),
        hidden=int(args.get("hidden", 128)),
        dropout=float(args.get("dropout", 0.24)),
        offset_radius=float(args.get("offset_radius", 1.0)),
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    return model, checkpoint


@torch.no_grad()
def predict(
    audio_path: Path,
    checkpoint_path: Path,
    postprocess_path: Path,
    threshold: float | None,
    min_gap: float | None,
    min_time: float | None,
    max_peaks: int | None,
    device_name: str,
) -> dict[str, Any]:
    device = torch.device(device_name if device_name != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, checkpoint = load_model(checkpoint_path, device)
    hop_seconds = float(checkpoint.get("hop", 0.25))
    x, duration = extract_features(audio_path, hop_seconds)

    if x.shape[1] != int(checkpoint["in_dim"]):
        raise ValueError(f"feature dim mismatch: extracted {x.shape[1]}, checkpoint expects {checkpoint['in_dim']}")

    tensor = torch.from_numpy(x).unsqueeze(0).to(device)
    mask = torch.ones((1, tensor.shape[1]), dtype=torch.bool, device=device)
    boundary_logits, offsets, struct_logits = model(tensor, mask)
    scores = torch.sigmoid(boundary_logits)[0].detach().cpu().numpy()
    offset_values = offsets[0].detach().cpu().numpy()
    struct_ids = struct_logits.argmax(dim=-1)[0].detach().cpu().numpy()

    post = load_postprocess(postprocess_path)
    threshold = float(post["threshold"] if threshold is None else threshold)
    min_gap = float(post["min_gap"] if min_gap is None else min_gap)
    min_time = float(post["min_time"] if min_time is None else min_time)
    max_peaks = int(post["max_peaks"] if max_peaks is None else max_peaks)

    boundaries = pick_peaks_with_offsets(scores, offset_values, hop_seconds, min_gap, threshold, min_time, max_peaks, duration)
    result = {
        "audio": str(audio_path),
        "checkpoint": str(checkpoint_path),
        "device": str(device),
        "duration": round(duration, 3),
        "hop_seconds": hop_seconds,
        "num_frames": int(x.shape[0]),
        "postprocess": {
            "threshold": threshold,
            "min_gap": min_gap,
            "min_time": min_time,
            "max_peaks": max_peaks,
        },
        "boundaries": [
            {
                "time": float(t),
                "time_text": fmt_time(float(t)),
                "score": float(scores[min(len(scores) - 1, max(0, int(round(float(t) / hop_seconds))))]),
            }
            for t in boundaries
        ],
        "num_boundaries": len(boundaries),
        "score_summary": {
            "min": float(np.min(scores)),
            "mean": float(np.mean(scores)),
            "max": float(np.max(scores)),
        },
        "struct_id_histogram": {
            str(int(k)): int(v) for k, v in zip(*np.unique(struct_ids, return_counts=True))
        },
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict song boundaries using the in-house v10 lightconv model.")
    parser.add_argument("--audio", required=True, help="Path to an mp3/wav/flac audio file.")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--postprocess", default="")
    parser.add_argument("--out", help="Write JSON result to this path.")
    parser.add_argument("--label", help="Optional ground-truth label txt for quick verification.")
    parser.add_argument("--threshold", type=float, help="Override peak threshold.")
    parser.add_argument("--min-gap", type=float, help="Override minimum seconds between predicted boundaries.")
    parser.add_argument("--min-time", type=float, help="Ignore predictions before this time in seconds.")
    parser.add_argument("--max-peaks", type=int, help="Cap peak count. Use 0 for no cap.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    result = predict(
        audio_path=Path(args.audio),
        checkpoint_path=Path(args.checkpoint),
        postprocess_path=Path(args.postprocess) if args.postprocess else Path("__missing_postprocess__.json"),
        threshold=args.threshold,
        min_gap=args.min_gap,
        min_time=args.min_time,
        max_peaks=args.max_peaks,
        device_name=args.device,
    )

    if args.label:
        gt = parse_label(Path(args.label))
        pred = [item["time"] for item in result["boundaries"]]
        p1, r1, f1 = match_f1(pred, gt, 1.0)
        p3, r3, f3 = match_f1(pred, gt, 3.0)
        result["ground_truth_boundaries"] = gt
        result["metrics"] = {
            "precision_1.0": p1,
            "recall_1.0": r1,
            "f1_1.0": f1,
            "precision_3.0": p3,
            "recall_3.0": r3,
            "f1_3.0": f3,
        }

    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
