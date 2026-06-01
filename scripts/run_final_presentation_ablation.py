from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import _bootstrap  # noqa: F401
from build_prompt_bridge_candidate import build_prompt_bridge_candidate
from vocalbridge.anyaccomp_backend import generate_anyaccomp
from vocalbridge.audio_io import ensure_dir, export_mp3, read_json, write_json
from vocalbridge.bridge_metrics import compute_bridge_metrics
from vocalbridge.candidate_selector import select_candidates
from vocalbridge.mix_master import mix_pair


TESTS = {
    "T1_jishou_to_jounetsu": {
        "session": "outputs/sessions/jishou_jounetsu_blank_sweep_20260531_224858",
        "a_cut": 93.69,
        "b_cut": 2.72,
        "a_duration": 15.0,
        "b_duration": 15.0,
        "description": "jishou_mushoku 78.69-93.69 -> nijugoji_jounetsu 2.72-17.72",
    },
    "T2_glow_to_jounetsu": {
        "session": "outputs/sessions/glow_jounetsu_structure_2p26p2_ilvr_20260531_220329",
        "a_cut": 130.50,
        "b_cut": 2.72,
        "a_duration": 15.0,
        "b_duration": 15.0,
        "description": "glow 115.50-130.50 -> nijugoji_jounetsu 2.72-17.72",
    },
}


LAYOUTS = {
    "L0_fixed2": {"prompt_mode": "fixed_seconds", "fixed_prompt_seconds": 2.0, "prompt_beats": 4.0},
    "L1_4beat": {"prompt_mode": "beats", "fixed_prompt_seconds": 2.0, "prompt_beats": 4.0},
    "L2_8beat": {"prompt_mode": "beats", "fixed_prompt_seconds": 2.0, "prompt_beats": 8.0},
}


VARIANTS = {
    "M0_prompt_only": {"edit_modes": ["none"]},
    "M1_ilvr_light": {
        "edit_modes": ["ilvr"],
        "ilvr_lambda_max": 0.08,
        "ilvr_lambda_min": 0.01,
        "ilvr_beta": 1.5,
        "ilvr_pull_until_t": 0.5,
    },
    "M2_freedom_energy_edge_light": {
        "edit_modes": ["freedom"],
        "freedom_scale": 0.005,
        "freedom_energy_weight": 1.0,
        "freedom_lowband_energy_weight": 0.5,
        "freedom_edge_weight": 0.2,
        "freedom_anti_silence_weight": 0.1,
        "freedom_until_t": 0.55,
        "freedom_guidance_max_ratio": 0.05,
    },
    "M3_freedom_energy_edge_medium": {
        "edit_modes": ["freedom"],
        "freedom_scale": 0.015,
        "freedom_energy_weight": 1.0,
        "freedom_lowband_energy_weight": 1.0,
        "freedom_edge_weight": 0.5,
        "freedom_anti_silence_weight": 0.1,
        "freedom_until_t": 0.65,
        "freedom_guidance_max_ratio": 0.10,
    },
    "M4_ilvr_freedom_energy_edge": {
        "edit_modes": ["ilvr_freedom"],
        "ilvr_lambda_max": 0.08,
        "ilvr_lambda_min": 0.01,
        "ilvr_beta": 1.5,
        "ilvr_pull_until_t": 0.5,
        "freedom_scale": 0.01,
        "freedom_energy_weight": 1.0,
        "freedom_lowband_energy_weight": 0.5,
        "freedom_edge_weight": 0.3,
        "freedom_anti_silence_weight": 0.1,
        "freedom_until_t": 0.55,
        "freedom_guidance_max_ratio": 0.05,
    },
    "M5_sdedit_t020": {"edit_modes": ["sdedit"], "sdedit_t_starts": [0.20]},
}


def _copy_candidate(src: Path, dst: Path) -> None:
    ensure_dir(dst)
    for name in ("metadata.json", "A_phrase.wav", "B_phrase.wav", "stitched_vocal.wav", "beat_grid.json", "click_track.wav"):
        path = src / name
        if path.exists():
            shutil.copy2(path, dst / name)


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = sorted({k for row in rows for k in row}) if rows else ["status"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _f(row: dict, key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def _link_source_assets(source_session: Path, test_root: Path) -> None:
    ensure_dir(test_root)
    for name in ("input", "separation", "cleanup", "beat"):
        src = source_session / name
        dst = test_root / name
        if not src.exists() or dst.exists():
            continue
        try:
            dst.symlink_to(src.resolve(), target_is_directory=True)
        except OSError:
            shutil.copytree(src, dst)


def _metric_row(test_id: str, layout_id: str, variant_id: str, run_dir: Path, metrics: dict, meta: dict) -> dict:
    energy = metrics.get("energy", {})
    edge = metrics.get("edge_mel_distance", {})
    health = metrics.get("audio_health", {})
    beat = metrics.get("beat_phase_error", {})
    qa = metrics.get("qa", {})
    return {
        "test": test_id,
        "layout": layout_id,
        "variant": variant_id,
        "run_dir": str(run_dir),
        "mixed_transition_mp3": str(run_dir / "mixed_transition.mp3"),
        "accompaniment_mp3": str(run_dir / "accompaniment.mp3"),
        "left_prompt_seconds": meta.get("prompt_layout", {}).get("left_prompt_seconds", 0.0),
        "right_prompt_seconds": meta.get("prompt_layout", {}).get("right_prompt_seconds", 0.0),
        "xt_seconds": meta.get("prompt_layout", {}).get("xt_seconds", 0.0),
        "rms": qa.get("rms", 0.0),
        "clipping_fraction": qa.get("clipping_fraction", 0.0),
        "mostly_silence": metrics.get("mostly_silence", False),
        "edge_mel_mean": edge.get("mean", 0.0),
        "edge_rms_jump": metrics.get("edge_smoothness", {}).get("mean_rms_jump", 0.0),
        "energy_corr": metrics.get("energy_envelope_correlation", 0.0),
        "fullband_energy_corr": energy.get("fullband_corr", 0.0),
        "lowband_energy_corr": energy.get("lowband_corr", 0.0),
        "lowband_onset_corr": energy.get("lowband_onset_corr", 0.0),
        "lowband_energy_mse": energy.get("lowband_mse", 0.0),
        "mel_stats_drift": health.get("mel_stats_drift", 0.0),
        "beat_best_error": beat.get("best_error", 0.0),
        "beat_best_phase": beat.get("best_phase", "none"),
        "composite_score": metrics.get("composite_score", 0.0),
    }


def _compute_deltas(rows: list[dict]) -> list[dict]:
    baselines = {
        (row.get("test"), row.get("layout")): row
        for row in rows
        if row.get("variant") == "M0_prompt_only"
    }
    deltas: list[dict] = []
    for row in rows:
        if row.get("variant") == "M0_prompt_only":
            continue
        base = baselines.get((row.get("test"), row.get("layout")))
        if not base:
            continue
        deltas.append(
            {
                "test": row.get("test"),
                "layout": row.get("layout"),
                "variant": row.get("variant"),
                "energy_corr_delta": _f(row, "energy_corr") - _f(base, "energy_corr"),
                "lowband_energy_corr_delta": _f(row, "lowband_energy_corr") - _f(base, "lowband_energy_corr"),
                "edge_rms_jump_improvement": _f(base, "edge_rms_jump") - _f(row, "edge_rms_jump"),
                "edge_mel_improvement": _f(base, "edge_mel_mean") - _f(row, "edge_mel_mean"),
                "rms_delta": _f(row, "rms") - _f(base, "rms"),
                "composite_score_delta": _f(row, "composite_score") - _f(base, "composite_score"),
                "mixed_transition_mp3": row.get("mixed_transition_mp3", ""),
            }
        )
    return deltas


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _aggregate_by_variant(rows: list[dict], deltas: list[dict]) -> list[dict]:
    variants = sorted({r.get("variant", "") for r in rows})
    out: list[dict] = []
    for variant in variants:
        rs = [r for r in rows if r.get("variant") == variant]
        ds = [d for d in deltas if d.get("variant") == variant]
        out.append(
            {
                "variant": variant,
                "n": len(rs),
                "energy_corr_mean": _mean([_f(r, "energy_corr") for r in rs]),
                "lowband_energy_corr_mean": _mean([_f(r, "lowband_energy_corr") for r in rs]),
                "edge_rms_jump_mean": _mean([_f(r, "edge_rms_jump") for r in rs]),
                "edge_mel_mean": _mean([_f(r, "edge_mel_mean") for r in rs]),
                "rms_mean": _mean([_f(r, "rms") for r in rs]),
                "composite_score_mean": _mean([_f(r, "composite_score") for r in rs]),
                "energy_corr_delta_mean": _mean([_f(d, "energy_corr_delta") for d in ds]),
                "lowband_energy_corr_delta_mean": _mean([_f(d, "lowband_energy_corr_delta") for d in ds]),
                "edge_rms_jump_improvement_mean": _mean([_f(d, "edge_rms_jump_improvement") for d in ds]),
                "edge_mel_improvement_mean": _mean([_f(d, "edge_mel_improvement") for d in ds]),
                "composite_score_delta_mean": _mean([_f(d, "composite_score_delta") for d in ds]),
            }
        )
    return out


def _write_plots(out_root: Path, rows: list[dict], deltas: list[dict], aggregates: list[dict]) -> list[str]:
    written: list[str] = []
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - optional plotting dependency
        (out_root / "plot_status.txt").write_text(f"matplotlib unavailable: {exc}\n", encoding="utf-8")
        return written

    agg = [a for a in aggregates if a.get("variant")]
    variants = [a["variant"].replace("M", "M\n", 1) for a in agg]
    metrics = [
        ("energy_corr_mean", "Energy corr", False),
        ("lowband_energy_corr_mean", "Lowband corr", False),
        ("edge_rms_jump_mean", "Edge RMS jump", True),
        ("composite_score_mean", "Composite", False),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    for ax, (key, title, lower_is_better) in zip(axes.flatten(), metrics):
        vals = [_f(a, key) for a in agg]
        colors = ["#4c78a8" if not lower_is_better else "#f58518" for _ in vals]
        ax.bar(variants, vals, color=colors)
        ax.set_title(title)
        ax.tick_params(axis="x", labelrotation=35)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = out_root / "combined_metrics.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    written.append(str(path))

    delta_keys = [
        ("energy_corr_delta_mean", "Delta energy corr"),
        ("lowband_energy_corr_delta_mean", "Delta lowband corr"),
        ("edge_rms_jump_improvement_mean", "Edge jump improvement"),
        ("composite_score_delta_mean", "Delta composite"),
    ]
    delta_agg = [a for a in agg if a["variant"] != "M0_prompt_only"]
    delta_variants = [a["variant"].replace("M", "M\n", 1) for a in delta_agg]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    for ax, (key, title) in zip(axes.flatten(), delta_keys):
        vals = [_f(a, key) for a in delta_agg]
        colors = ["#54a24b" if v >= 0 else "#e45756" for v in vals]
        ax.axhline(0.0, color="#333333", linewidth=0.8)
        ax.bar(delta_variants, vals, color=colors)
        ax.set_title(f"{title} vs prompt-only")
        ax.tick_params(axis="x", labelrotation=35)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = out_root / "regularizer_deltas.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    written.append(str(path))
    return written


def _render_report(
    path: Path,
    rows: list[dict],
    failures: list[dict],
    tests: list[str],
    layouts: list[str],
    variants: list[str],
    deltas: list[dict] | None = None,
    aggregates: list[dict] | None = None,
    plot_paths: list[str] | None = None,
) -> None:
    deltas = deltas or _compute_deltas(rows)
    aggregates = aggregates or _aggregate_by_variant(rows, deltas)
    plot_paths = plot_paths or []
    agg_by_variant = {a["variant"]: a for a in aggregates}
    ilvr = agg_by_variant.get("M1_ilvr_light", {})
    freedom = agg_by_variant.get("M2_freedom_energy_edge_light", {})
    sdedit = agg_by_variant.get("M5_sdedit_t020", {})
    lines = [
        "# Final Presentation Ablation Report",
        "",
        "本报告用于 presentation/report-oriented 结论：training-free controls 不保证解决 OOD song pair，但可以作为 regularizer 改善或改变部分客观一致性指标。",
        "",
        "## Executive Summary",
        "",
        "- 默认主线仍应是 `AnyAccomp native left/right prompt`。它是听感最可靠的 baseline，尤其在 T2 `glow -> jounetsu` 上已经可用。",
        "- `ILVR light` 的数值作用最稳定：相对 prompt-only，平均提高 energy/lowband curve matching，但不保证边界听感更好。",
        "- `FreeDoM energy/edge` 单独使用是弱 regularizer：它主要改变 edge smoothness / mel drift，提升幅度小，适合作为 proof-of-work 控制项，不适合作为默认听感方案。",
        "- `SDEdit t=0.20` 在指标上常常最高，但它更像 upper-bound/control：它会强烈贴近 init accompaniment，不能直接等价为更好听。",
        "- T1 仍应作为 OOD limitation case；T2 应作为主 demo case。",
        "",
        "关键平均 delta：",
        "",
        f"- ILVR light: energy `{_f(ilvr, 'energy_corr_delta_mean'):+.4f}`, lowband `{_f(ilvr, 'lowband_energy_corr_delta_mean'):+.4f}`, composite `{_f(ilvr, 'composite_score_delta_mean'):+.4f}`.",
        f"- FreeDoM light: energy `{_f(freedom, 'energy_corr_delta_mean'):+.4f}`, lowband `{_f(freedom, 'lowband_energy_corr_delta_mean'):+.4f}`, edge-jump improvement `{_f(freedom, 'edge_rms_jump_improvement_mean'):+.4f}`.",
        f"- SDEdit control: energy `{_f(sdedit, 'energy_corr_delta_mean'):+.4f}`, lowband `{_f(sdedit, 'lowband_energy_corr_delta_mean'):+.4f}`, composite `{_f(sdedit, 'composite_score_delta_mean'):+.4f}`.",
        "",
        "## Setup",
        "",
        f"- Tests: `{', '.join(tests)}`",
        f"- Layouts: `{', '.join(layouts)}`",
        f"- Variants: `{', '.join(variants)}`",
        "- Default selector fallback: first candidate; optional selector can rank by `composite_score`.",
        "",
        "## Aggregate Metrics",
        "",
        "| Variant | N | Energy | Lowband | Edge jump | Edge mel | RMS | Composite | dEnergy | dLowband | dEdgeJump | dComposite |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in aggregates:
        lines.append(
            f"| {a['variant']} | {a['n']} | {_f(a, 'energy_corr_mean'):.4f} | "
            f"{_f(a, 'lowband_energy_corr_mean'):.4f} | {_f(a, 'edge_rms_jump_mean'):.4f} | "
            f"{_f(a, 'edge_mel_mean'):.4f} | {_f(a, 'rms_mean'):.4f} | "
            f"{_f(a, 'composite_score_mean'):.4f} | {_f(a, 'energy_corr_delta_mean'):+.4f} | "
            f"{_f(a, 'lowband_energy_corr_delta_mean'):+.4f} | "
            f"{_f(a, 'edge_rms_jump_improvement_mean'):+.4f} | {_f(a, 'composite_score_delta_mean'):+.4f} |"
        )
    lines += [
        "",
        "## Plots",
        "",
    ]
    if plot_paths:
        for plot in plot_paths:
            lines.append(f"- `{plot}`")
    else:
        lines.append("- Plot generation was skipped or unavailable.")
    lines += [
        "",
        "## Method Recommendation",
        "",
        "- Pipeline 默认：`prompt-only`，保留 2s prompt 和 beat-derived prompt 两种 layout。",
        "- Report 主 regularizer：`ILVR light`，因为它在 energy / lowband matching 上最容易解释。",
        "- Report 辅 regularizer：`FreeDoM energy/edge light`，作为“可微目标函数确实改变边界/能量指标”的 proof-of-work。",
        "- Baseline/control：`SDEdit t=0.20`，用于说明强 init prior 能拉高 objective matching，但需要警惕听感和过复制。",
        "- 不要宣称任何 training-free control 解决 T1 OOD；最终 claim 应该是 metric regularization + limitation analysis。",
        "",
        "## Summary Table",
        "",
        "| Test | Layout | Variant | Energy corr | Lowband corr | Edge jump | Edge mel | RMS | Composite | MP3 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in sorted(rows, key=lambda x: (x["test"], x["layout"], x["variant"])):
        lines.append(
            f"| {r['test']} | {r['layout']} | {r['variant']} | "
            f"{float(r['energy_corr']):.4f} | {float(r['lowband_energy_corr']):.4f} | "
            f"{float(r['edge_rms_jump']):.4f} | {float(r['edge_mel_mean']):.4f} | "
            f"{float(r['rms']):.4f} | {float(r['composite_score']):.4f} | `{r['mixed_transition_mp3']}` |"
        )
    lines += [
        "",
        "## Interpretation Guide",
        "",
        "- `Energy corr / Lowband corr` 越高，说明 generated accompaniment 的能量曲线越贴近 init accompaniment。",
        "- `Edge jump / Edge mel` 越低，说明 prompt-middle 边界更平滑。",
        "- `Composite` 是报告用的诊断分，不是 human listening score。",
        "- 如果 T1 仍然不好听，这是 OOD limitation，不应被包装成 solved case。",
        "",
        "## Failures",
        "",
    ]
    if failures:
        for f in failures:
            lines.append(f"- `{f.get('test')}/{f.get('layout')}/{f.get('variant')}`: {f.get('reason')}")
    else:
        lines.append("No failed runs.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-root", default="outputs/experiments/final_presentation_ablation")
    p.add_argument("--tests", nargs="+", default=["T1_jishou_to_jounetsu", "T2_glow_to_jounetsu"], choices=sorted(TESTS))
    p.add_argument("--layouts", nargs="+", default=["L0_fixed2", "L1_4beat", "L2_8beat"], choices=sorted(LAYOUTS))
    p.add_argument("--variants", nargs="+", default=["M0_prompt_only", "M1_ilvr_light", "M2_freedom_energy_edge_light", "M3_freedom_energy_edge_medium", "M4_ilvr_freedom_energy_edge"], choices=sorted(VARIANTS))
    p.add_argument("--device", default="cuda")
    p.add_argument("--n-timesteps", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cfg-scale", type=float, default=3.0)
    p.add_argument("--no-fallback", action="store_true")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--report-only", action="store_true", help="Regenerate CSV deltas, plots, and report from an existing summary_metrics.csv.")
    args = p.parse_args()

    if args.quick:
        args.tests = ["T2_glow_to_jounetsu"]
        args.layouts = ["L0_fixed2", "L1_4beat"]
        args.variants = ["M0_prompt_only", "M1_ilvr_light", "M2_freedom_energy_edge_light"]

    out_root = ensure_dir(args.out_root)
    if args.report_only:
        summary_csv = out_root / "summary_metrics.csv"
        rows = _read_csv(summary_csv)
        failures = read_json(out_root / "summary.json").get("failures", []) if (out_root / "summary.json").exists() else []
        deltas = _compute_deltas(rows)
        aggregates = _aggregate_by_variant(rows, deltas)
        _write_csv(out_root / "regularizer_deltas.csv", deltas)
        _write_csv(out_root / "aggregate_metrics.csv", aggregates)
        plot_paths = _write_plots(out_root, rows, deltas, aggregates)
        tests = sorted({row.get("test", "") for row in rows if row.get("test")})
        layouts = sorted({row.get("layout", "") for row in rows if row.get("layout")})
        variants = sorted({row.get("variant", "") for row in rows if row.get("variant")})
        _render_report(out_root / "FINAL_PRESENTATION_ABLATION_REPORT.md", rows, failures, tests, layouts, variants, deltas, aggregates, plot_paths)
        for test_id in tests:
            select_candidates(out_root / test_id, strategy="first", top_k=1, out_dir=out_root / test_id / "selection")
        print(f"wrote {out_root / 'regularizer_deltas.csv'}")
        print(f"wrote {out_root / 'aggregate_metrics.csv'}")
        print(f"wrote {out_root / 'FINAL_PRESENTATION_ABLATION_REPORT.md'}")
        return

    rows: list[dict] = []
    failures: list[dict] = []
    for test_id in args.tests:
        test = TESTS[test_id]
        source_session = Path(test["session"])
        test_root = ensure_dir(out_root / test_id)
        _link_source_assets(source_session, test_root)
        for layout_id in args.layouts:
            layout = LAYOUTS[layout_id]
            base_candidate = ensure_dir(out_root / test_id / "_candidates" / layout_id)
            meta = build_prompt_bridge_candidate(
                source_session,
                base_candidate,
                test["a_cut"],
                test["b_cut"],
                a_duration=test["a_duration"],
                b_duration=test["b_duration"],
                prompt_mode=layout["prompt_mode"],
                fixed_prompt_seconds=layout["fixed_prompt_seconds"],
                prompt_beats=layout["prompt_beats"],
            )
            left_prompt = float(meta["prompt_layout"]["left_prompt_seconds"])
            right_prompt = float(meta["prompt_layout"]["right_prompt_seconds"])
            for variant_id in args.variants:
                variant = VARIANTS[variant_id]
                run_dir = ensure_dir(out_root / test_id / layout_id / variant_id)
                _copy_candidate(base_candidate, run_dir)
                sample_dir = ensure_dir(run_dir / "sample_00")
                write_json(run_dir / "variant_config.json", {"test": test, "layout": layout, "variant": variant})
                try:
                    gen_meta = generate_anyaccomp(
                        run_dir / "stitched_vocal.wav",
                        sample_dir,
                        seed=args.seed,
                        device=args.device,
                        n_timesteps=args.n_timesteps,
                        cfg=args.cfg_scale,
                        fallback_on_error=not args.no_fallback,
                        edit_modes=variant.get("edit_modes", ["none"]),
                        sdedit_t_starts=variant.get("sdedit_t_starts"),
                        ilvr_lambda_max=variant.get("ilvr_lambda_max", 0.15),
                        ilvr_lambda_min=variant.get("ilvr_lambda_min", 0.02),
                        ilvr_beta=variant.get("ilvr_beta", 1.0),
                        ilvr_pull_until_t=variant.get("ilvr_pull_until_t", 0.7),
                        freedom_scale=variant.get("freedom_scale", 0.02),
                        freedom_energy_weight=variant.get("freedom_energy_weight", 1.0),
                        freedom_lowband_energy_weight=variant.get("freedom_lowband_energy_weight", 0.0),
                        freedom_edge_weight=variant.get("freedom_edge_weight", 0.5),
                        freedom_anti_silence_weight=variant.get("freedom_anti_silence_weight", 0.1),
                        freedom_until_t=variant.get("freedom_until_t", 0.65),
                        freedom_guidance_max_ratio=variant.get("freedom_guidance_max_ratio", 0.0),
                        left_prompt_seconds=left_prompt,
                        right_prompt_seconds=right_prompt,
                    )
                    mix_pair(run_dir / "stitched_vocal.wav", sample_dir / "accompaniment.wav", sample_dir)
                    shutil.copy2(sample_dir / "mixed_preview.mp3", run_dir / "mixed_transition.mp3")
                    export_mp3(sample_dir / "accompaniment.wav", run_dir / "accompaniment.mp3")
                    metrics = compute_bridge_metrics(sample_dir, run_dir / "bridge_metrics")
                    row = _metric_row(test_id, layout_id, variant_id, run_dir, metrics, meta)
                    row["generation_status"] = gen_meta.get("status", "ok")
                    rows.append(row)
                except Exception as exc:
                    failures.append({"test": test_id, "layout": layout_id, "variant": variant_id, "reason": str(exc)})

    summary_csv = out_root / "summary_metrics.csv"
    _write_csv(summary_csv, rows)
    deltas = _compute_deltas(rows)
    aggregates = _aggregate_by_variant(rows, deltas)
    _write_csv(out_root / "regularizer_deltas.csv", deltas)
    _write_csv(out_root / "aggregate_metrics.csv", aggregates)
    plot_paths = _write_plots(out_root, rows, deltas, aggregates)
    write_json(
        out_root / "summary.json",
        {
            "rows": rows,
            "failures": failures,
            "summary_csv": str(summary_csv),
            "regularizer_deltas_csv": str(out_root / "regularizer_deltas.csv"),
            "aggregate_metrics_csv": str(out_root / "aggregate_metrics.csv"),
            "plots": plot_paths,
        },
    )
    _render_report(out_root / "FINAL_PRESENTATION_ABLATION_REPORT.md", rows, failures, args.tests, args.layouts, args.variants, deltas, aggregates, plot_paths)
    # Keep selector API alive but conservative by default.
    for test_id in args.tests:
        select_candidates(out_root / test_id, strategy="first", top_k=1, out_dir=out_root / test_id / "selection")
    print(f"wrote {summary_csv}")
    print(f"wrote {out_root / 'FINAL_PRESENTATION_ABLATION_REPORT.md'}")


if __name__ == "__main__":
    main()
