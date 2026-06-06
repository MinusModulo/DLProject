from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..audio_io import ensure_dir, write_json
from .candidates import flatten_labels, generate_query_candidates
from .dataset4 import build_dataset4_annotations
from .features import compute_handcrafted_features, embedding_backend_status, load_audio_context
from .model import CutScoreNet, pairwise_logistic_loss


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    fields = sorted({k for row in rows for k in row}) if rows else ["status"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _standardize_features(raw: list[dict[str, float]]) -> tuple[np.ndarray, dict[str, Any]]:
    schema = list(raw[0].keys()) if raw else []
    x = np.asarray([[float(row[k]) for k in schema] for row in raw], dtype=np.float32)
    binary_prefixes = ("role_",)
    binary_names = {"active_vocal", "near_start", "near_end", "note_timing_available", "inside_active_note"}
    continuous = [i for i, name in enumerate(schema) if not name.startswith(binary_prefixes) and name not in binary_names]
    mean = np.zeros((len(schema),), dtype=np.float32)
    std = np.ones((len(schema),), dtype=np.float32)
    if continuous:
        mean[continuous] = x[:, continuous].mean(axis=0)
        std[continuous] = x[:, continuous].std(axis=0)
        std[std < 1e-6] = 1.0
        x[:, continuous] = (x[:, continuous] - mean[continuous]) / std[continuous]
    scaler = {
        "feature_names": schema,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "continuous_indices": continuous,
    }
    return x.astype(np.float32), scaler


def _evaluate(model: CutScoreNet, x: np.ndarray, candidate_rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model.eval()
    with torch.no_grad():
        scores = model(torch.from_numpy(x)).cpu().numpy()
    groups: dict[str, list[int]] = {}
    for i, row in enumerate(candidate_rows):
        groups.setdefault(row["query_id"], []).append(i)
    rank_rows = []
    recall1 = 0
    recall3 = 0
    exact_recall1 = 0
    exact_recall3 = 0
    pos_ranks = []
    exact_ranks = []
    pair_total = 0
    pair_ok = 0
    active_top1 = 0
    for query_id, idxs in sorted(groups.items()):
        idxs_sorted = sorted(idxs, key=lambda i: float(scores[i]), reverse=True)
        top = candidate_rows[idxs_sorted[0]]
        active_top1 += int(bool(top.get("active_vocal_at_candidate")))
        pos_idxs = [i for i in idxs if int(candidate_rows[i]["label"]) == 1]
        exact_idxs = [i for i in idxs if candidate_rows[i].get("source") == "positive_label"]
        neg_idxs = [i for i in idxs if float(candidate_rows[i].get("quality", 0.0)) <= 0.0]
        best_rank = 10**9
        for pos_i in pos_idxs:
            rank = idxs_sorted.index(pos_i) + 1
            best_rank = min(best_rank, rank)
            rank_rows.append(
                {
                    "query_id": query_id,
                    "candidate_id": candidate_rows[pos_i]["candidate_id"],
                    "time": candidate_rows[pos_i]["time"],
                    "label_time": candidate_rows[pos_i]["label_time"],
                    "score": float(scores[pos_i]),
                    "rank": rank,
                    "num_candidates": len(idxs),
                    "source": candidate_rows[pos_i]["source"],
                }
            )
        exact_rank = min((idxs_sorted.index(i) + 1 for i in exact_idxs), default=10**9)
        exact_ranks.append(exact_rank)
        exact_recall1 += int(exact_rank <= 1)
        exact_recall3 += int(exact_rank <= 3)
        for hi in idxs:
            for lo in idxs:
                if float(candidate_rows[hi].get("quality", 0.0)) > float(candidate_rows[lo].get("quality", 0.0)) + 1e-6:
                    pair_total += 1
                    pair_ok += int(scores[hi] > scores[lo])
        pos_ranks.append(best_rank)
        recall1 += int(best_rank <= 1)
        recall3 += int(best_rank <= 3)
    n_queries = max(1, len(groups))
    metrics = {
        "num_queries": len(groups),
        "num_candidates": len(candidate_rows),
        "recall_at_1": recall1 / n_queries,
        "recall_at_3": recall3 / n_queries,
        "exact_label_recall_at_1": exact_recall1 / n_queries,
        "exact_label_recall_at_3": exact_recall3 / n_queries,
        "mean_positive_rank": float(np.mean(pos_ranks)) if pos_ranks else 0.0,
        "mean_exact_label_rank": float(np.mean(exact_ranks)) if exact_ranks else 0.0,
        "pairwise_acc": pair_ok / max(1, pair_total),
        "active_vocal_rate_top1": active_top1 / n_queries,
    }
    return metrics, rank_rows


def _plot_score_curves(out_dir: Path, model: CutScoreNet, x: np.ndarray, candidate_rows: list[dict[str, Any]]) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []
    ensure_dir(out_dir)
    model.eval()
    with torch.no_grad():
        scores = model(torch.from_numpy(x)).cpu().numpy()
    groups: dict[str, list[int]] = {}
    for i, row in enumerate(candidate_rows):
        groups.setdefault(row["query_id"], []).append(i)
    paths = []
    for query_id, idxs in groups.items():
        rows = [candidate_rows[i] for i in idxs]
        times = np.asarray([float(r["time"]) for r in rows], dtype=np.float32)
        vals = np.asarray([float(scores[i]) for i in idxs], dtype=np.float32)
        labels = np.asarray([int(r["label"]) for r in rows], dtype=np.int32)
        order = np.argsort(times)
        plt.figure(figsize=(10, 3.8))
        plt.scatter(times[order], vals[order], c=["tab:red" if labels[i] else "tab:blue" for i in order], s=18, alpha=0.8)
        pos_times = times[labels == 1]
        for t in pos_times:
            plt.axvline(float(t), color="tab:red", alpha=0.45, linewidth=1.3)
        plt.title(query_id)
        plt.xlabel("time (s)")
        plt.ylabel("score")
        plt.grid(alpha=0.25)
        path = out_dir / f"{query_id}.png"
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        paths.append(str(path))
    return paths


def _train_model(x: np.ndarray, rows: list[dict[str, Any]], epochs: int, lr: float, hidden: int, seed: int) -> tuple[CutScoreNet, list[dict[str, Any]], float]:
    torch.manual_seed(seed)
    model = CutScoreNet(x.shape[1], hidden=hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    xt = torch.from_numpy(x)
    quality = torch.tensor([float(r.get("quality", r["label"])) for r in rows], dtype=torch.float32)
    groups: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        groups.setdefault(row["query_id"], []).append(i)
    group_tensors = {k: torch.tensor(v, dtype=torch.long) for k, v in groups.items()}
    train_log = []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        scores = model(xt)
        losses = []
        for idx in group_tensors.values():
            losses.append(pairwise_logistic_loss(scores[idx], quality[idx]))
        loss = torch.stack(losses).mean()
        loss.backward()
        opt.step()
        if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
            metrics, _ = _evaluate(model, x, rows)
            train_log.append({"epoch": epoch, "loss": float(loss.detach().cpu()), **metrics})
    return model, train_log, float(time.perf_counter() - started)


def run_dataset4_overfit_check(
    repo_root: str | Path,
    out_dir: str | Path,
    epochs: int = 1500,
    lr: float = 1e-3,
    hidden: int = 64,
    seed: int = 0,
    embedding_backend: str = "auto",
) -> dict[str, Any]:
    repo_root = Path(repo_root)
    out_dir = ensure_dir(out_dir)
    annotations = build_dataset4_annotations(repo_root, out_dir / "annotations.json")
    embed_status = embedding_backend_status(["mert", "muq", "none"] if embedding_backend == "auto" else [embedding_backend, "none"])

    contexts: dict[str, Any] = {}
    candidate_rows: list[dict[str, Any]] = []
    feature_rows: list[dict[str, float]] = []
    data_started = time.perf_counter()
    for label in flatten_labels(annotations):
        vocal_path = Path(label["vocal_path"])
        cache_key = str(vocal_path)
        if cache_key not in contexts:
            contexts[cache_key] = load_audio_context(vocal_path)
        ctx = contexts[cache_key]
        rows = generate_query_candidates(label, ctx)
        for row in rows:
            feats = compute_handcrafted_features(ctx, float(row["time"]), str(row["role"]))
            feature_rows.append(feats)
            candidate_rows.append(row)
    feature_seconds = float(time.perf_counter() - data_started)
    x, scaler = _standardize_features(feature_rows)
    np.save(out_dir / "features.npy", x)
    write_json(out_dir / "feature_schema.json", scaler)
    _write_jsonl(out_dir / "candidates.jsonl", candidate_rows)

    model, train_log, train_seconds = _train_model(x, candidate_rows, epochs=epochs, lr=lr, hidden=hidden, seed=seed)
    metrics, rank_rows = _evaluate(model, x, candidate_rows)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": int(x.shape[1]),
            "hidden": int(hidden),
            "feature_schema": scaler,
        },
        out_dir / "model.pt",
    )
    _write_csv(out_dir / "train_log.csv", train_log)
    _write_csv(out_dir / "rank_table.csv", rank_rows)
    plot_paths = _plot_score_curves(out_dir / "score_curves", model, x, candidate_rows)
    config = {
        "epochs": epochs,
        "lr": lr,
        "hidden": hidden,
        "seed": seed,
        "embedding_backend": embedding_backend,
        "positive_jitter_seconds": 0.05,
        "loss": "quality_pairwise_logistic",
    }
    write_json(out_dir / "config.json", config)
    summary = {
        "status": "ok",
        "config": config,
        "metrics": metrics,
        "timing": {
            "feature_seconds": feature_seconds,
            "embedding_probe_seconds": embed_status.get("elapsed_seconds", 0.0),
            "train_seconds": train_seconds,
            "total_seconds": feature_seconds + train_seconds + float(embed_status.get("elapsed_seconds", 0.0)),
        },
        "embedding_status": embed_status,
        "num_candidates": len(candidate_rows),
        "num_features": int(x.shape[1]),
        "plot_paths": plot_paths,
        "acceptance": {
            "pairwise_acc_gt_0p95": metrics["pairwise_acc"] > 0.95,
            "recall_at_1_reasonable": metrics["recall_at_1"] >= 0.75,
            "recall_at_3_near_full": metrics["recall_at_3"] >= 0.95,
            "exact_label_recall_at_1_reasonable": metrics["exact_label_recall_at_1"] >= 0.75,
            "exact_label_recall_at_3_near_full": metrics["exact_label_recall_at_3"] >= 0.95,
            "top1_active_vocal_ok": metrics["active_vocal_rate_top1"] <= 0.125,
        },
    }
    write_json(out_dir / "overfit_eval.json", summary)
    _write_report(out_dir / "REPORT.md", summary)
    return summary


def _write_report(path: Path, summary: dict[str, Any]) -> None:
    m = summary["metrics"]
    t = summary["timing"]
    e = summary["embedding_status"]
    lines = [
        "# Dataset4 Cut Scorer Overfit Check",
        "",
        "## Result",
        "",
        f"- Pairwise accuracy: `{m['pairwise_acc']:.4f}`",
        f"- Recall@1: `{m['recall_at_1']:.4f}`",
        f"- Recall@3: `{m['recall_at_3']:.4f}`",
        f"- Exact-label Recall@1: `{m['exact_label_recall_at_1']:.4f}`",
        f"- Exact-label Recall@3: `{m['exact_label_recall_at_3']:.4f}`",
        f"- Mean positive rank: `{m['mean_positive_rank']:.4f}`",
        f"- Mean exact-label rank: `{m['mean_exact_label_rank']:.4f}`",
        f"- Active-vocal rate among top-1: `{m['active_vocal_rate_top1']:.4f}`",
        "",
        "## Timing",
        "",
        f"- Feature extraction: `{t['feature_seconds']:.3f}s`",
        f"- Embedding probe: `{t['embedding_probe_seconds']:.3f}s`",
        f"- Training: `{t['train_seconds']:.3f}s`",
        f"- Total: `{t['total_seconds']:.3f}s`",
        "",
        "## Embedding Backend",
        "",
        f"- Selected: `{e.get('selected')}`",
        f"- Available: `{e.get('available')}`",
        f"- Note: {e.get('reason', '')}",
        "",
        "## Files",
        "",
        "- `annotations.json`",
        "- `candidates.jsonl`",
        "- `features.npy`",
        "- `model.pt`",
        "- `train_log.csv`",
        "- `rank_table.csv`",
        "- `score_curves/*.png`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
