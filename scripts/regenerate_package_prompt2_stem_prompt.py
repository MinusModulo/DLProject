"""Regenerate selected candidates with AnyAccomp A/B stem prompts.

This utility intentionally uses source-separated A/B instrumental stems as the
prompt source. It does not monkey-patch build_init_accompaniment_audio() and the
default mode is AnyAccomp's native prompt path: edit_modes=["none"] with
left/right 2-second prompts.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401
import numpy as np

from vocalbridge.anyaccomp_backend import generate_anyaccomp
from vocalbridge.audio_io import (
    ensure_dir,
    export_mp3,
    read_audio,
    write_json,
)
from vocalbridge.mix_master import mix_pair


def _segment_metrics(path: Path) -> dict[str, float]:
    audio, sr = read_audio(path, mono=True)
    mono = audio[:, 0]
    if len(mono) == 0:
        return {"duration": 0.0, "rms": 0.0, "active_ratio": 0.0, "non_silent_duration": 0.0, "peak": 0.0}
    abs_mono = np.abs(mono)
    rms = float(np.sqrt(np.mean(mono**2)))
    threshold = max(
        1e-5,
        min(
            max(float(np.percentile(abs_mono, 60)), rms * 0.35),
            max(float(np.percentile(abs_mono, 90)) * 0.55, 1e-5),
        ),
    )
    active = abs_mono > threshold
    duration = float(len(mono) / sr)
    return {
        "duration": duration,
        "rms": rms,
        "active_threshold": float(threshold),
        "active_ratio": float(np.mean(active)),
        "non_silent_duration": float(np.mean(active) * duration),
        "peak": float(np.max(abs_mono)),
    }


def _copy_candidate(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    ensure_dir(dst)
    keep = [
        "A_phrase.wav",
        "A_phrase.mp3",
        "B_phrase.wav",
        "B_phrase.mp3",
        "stitched_vocal.wav",
        "stitched_vocal.mp3",
        "metadata.json",
        "beat_grid.json",
        "two_vocal_check.json",
    ]
    for name in keep:
        source = src / name
        if source.exists():
            shutil.copy2(source, dst / name)


def _link_or_copy_file(src: Path, dst: Path) -> None:
    ensure_dir(dst.parent)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, dst)


def _install_prompt_stems(dst: Path, pair_id: str, stems_root: Path) -> dict[str, Any]:
    if "_to_" not in pair_id:
        raise ValueError(f"cannot infer A/B songs from pair_id={pair_id!r}")
    a_song, b_song = pair_id.split("_to_", 1)
    mapping = {"A": a_song, "B": b_song}
    installed: dict[str, Any] = {}
    for side, song in mapping.items():
        side_dir = dst / "separation" / side
        installed[side] = {"song": song, "stems": {}}
        for stem in ("drums", "bass", "other"):
            src = stems_root / song / f"{stem}.wav"
            if not src.exists():
                raise FileNotFoundError(f"missing A/B prompt stem: {src}")
            target = side_dir / f"{stem}.wav"
            _link_or_copy_file(src, target)
            installed[side]["stems"][stem] = str(src)
    return installed


def _read_generation_config(candidate_dir: Path) -> dict[str, Any]:
    cfg = json.loads((candidate_dir / "generation_config.json").read_text(encoding="utf-8"))
    prompts = cfg.get("prompts", {}) if isinstance(cfg, dict) else {}
    modes = cfg.get("modes", {}) if isinstance(cfg, dict) else {}
    return {
        "edit_enabled": bool(cfg.get("edit_enabled")),
        "left_prompt_seconds": prompts.get("left_seconds"),
        "right_prompt_seconds": prompts.get("right_seconds"),
        "left_prompt_frames": prompts.get("left_frames"),
        "right_prompt_frames": prompts.get("right_frames"),
        "middle_frames": prompts.get("middle_frames"),
        "prompt_source": prompts.get("source"),
        "init_source": cfg.get("init", {}).get("source"),
        "modes": list(modes.keys()),
        "ilvr": cfg.get("ilvr", {}),
    }


def regenerate_candidate(src: Path, dst: Path, args: argparse.Namespace) -> dict[str, Any]:
    _copy_candidate(src, dst)
    prompt_stems = _install_prompt_stems(dst, args.current_pair_id, Path(args.prompt_stems_root))
    mode_label = "_".join(args.edit_modes)
    sample = ensure_dir(dst / f"sample_prompt2_{mode_label}")
    meta = generate_anyaccomp(
        dst / "stitched_vocal.wav",
        sample,
        seed=args.seed,
        anyaccomp_root=args.anyaccomp_root,
        device=args.device,
        n_timesteps=args.n_timesteps,
        cfg=args.cfg_scale,
        edit_modes=args.edit_modes,
        ilvr_lambda_max=args.ilvr_lambda_max,
        ilvr_lambda_min=args.ilvr_lambda_min,
        ilvr_alpha=args.ilvr_alpha,
        ilvr_beta=args.ilvr_beta,
        ilvr_lowpass_factor=args.ilvr_lowpass_factor,
        ilvr_pull_until_t=args.ilvr_pull_until_t,
        left_prompt_seconds=args.prompt_seconds,
        right_prompt_seconds=args.prompt_seconds,
    )
    shutil.copy2(sample / "accompaniment.wav", dst / "accompaniment.wav")
    shutil.copy2(sample / "generation_config.json", dst / "generation_config.json")
    sample_edit_dir = sample / "edit"
    if sample_edit_dir.exists():
        dst_edit_dir = dst / "edit"
        if dst_edit_dir.exists():
            shutil.rmtree(dst_edit_dir)
        shutil.copytree(sample_edit_dir, dst_edit_dir)
    mix_pair(dst / "stitched_vocal.wav", dst / "accompaniment.wav", dst)
    export_mp3(dst / "A_phrase.wav", dst / "A_phrase.mp3")
    export_mp3(dst / "B_phrase.wav", dst / "B_phrase.mp3")
    export_mp3(dst / "stitched_vocal.wav", dst / "stitched_vocal.mp3")

    generation = _read_generation_config(dst)
    report = {
        "status": "ok",
        "prompt_seconds": args.prompt_seconds,
        "edit_modes": args.edit_modes,
        "ilvr": {
            "lambda_max": args.ilvr_lambda_max,
            "lambda_min": args.ilvr_lambda_min,
            "alpha": args.ilvr_alpha,
            "beta": args.ilvr_beta,
            "lowpass_factor": args.ilvr_lowpass_factor,
            "pull_until_t": args.ilvr_pull_until_t,
        },
        "generation": generation,
        "anyaccomp": {
            "backend": meta.get("backend"),
            "n_timesteps": meta.get("n_timesteps"),
            "cfg": meta.get("cfg"),
            "sample_rate": meta.get("sample_rate"),
        },
        "prompt_stems": prompt_stems,
        "audit_artifacts": {
            "edit_dir": str(dst / "edit"),
            "left_prompt_mel": str(dst / "edit" / "left_prompt_mel.pt"),
            "right_prompt_mel": str(dst / "edit" / "right_prompt_mel.pt"),
            "init_mel": str(dst / "edit" / "init_mel.pt"),
            "ilvr_lambda_curve": str(dst / "edit" / "ilvr_lambda_curve.npy"),
            "ilvr_temporal_decay": str(dst / "edit" / "ilvr_temporal_decay.npy"),
        },
        "A_vocal": _segment_metrics(dst / "A_phrase.wav"),
        "B_vocal": _segment_metrics(dst / "B_phrase.wav"),
    }
    write_json(dst / "prompt2_stem_regeneration.json", report)
    shutil.rmtree(sample, ignore_errors=True)
    return report


def _source_for_item(source_package: Path, item: dict[str, Any]) -> Path:
    pair_id = item["pair_id"]
    local_dir = item.get("local_dir")
    if local_dir:
        cand_name = Path(local_dir).name
    else:
        cand_name = Path(item.get("mixed_preview_mp3") or "").parent.name
    if not cand_name:
        raise ValueError(f"cannot infer candidate name from index item: {item}")
    return source_package / "selected_outputs" / pair_id / cand_name


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate a listening package with AnyAccomp 2s A/B stem prompts.")
    parser.add_argument("--source-package", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out-package", required=True)
    parser.add_argument("--prompt-seconds", type=float, default=2.0)
    parser.add_argument("--anyaccomp-root", default="third_party/AnyAccomp")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-timesteps", type=int, default=50)
    parser.add_argument("--cfg-scale", type=float, default=3.0)
    parser.add_argument("--ilvr-lambda-max", type=float, default=0.08)
    parser.add_argument("--ilvr-lambda-min", type=float, default=0.01)
    parser.add_argument("--ilvr-alpha", type=float, default=2.0)
    parser.add_argument("--ilvr-beta", type=float, default=1.5)
    parser.add_argument("--ilvr-lowpass-factor", type=int, default=16)
    parser.add_argument("--ilvr-pull-until-t", type=float, default=0.5)
    parser.add_argument("--edit-modes", nargs="+", default=["none"])
    parser.add_argument("--prompt-stems-root", default="outputs/sessions/leo_prompt_stems_20260605")
    args = parser.parse_args()
    args.edit_modes = [mode.lower() for mode in args.edit_modes]

    source_package = Path(args.source_package)
    run_dir = Path(args.run_dir)
    out_package = Path(args.out_package)
    if not source_package.exists():
        raise FileNotFoundError(f"missing source package: {source_package}")

    if run_dir.exists():
        shutil.rmtree(run_dir)
    if out_package.exists():
        shutil.rmtree(out_package)
    out_root = ensure_dir(run_dir / "selected_outputs")

    index = json.loads((source_package / "LISTENING_INDEX.json").read_text(encoding="utf-8"))
    summary = {
        "run_dir": str(run_dir),
        "source_package": str(source_package),
        "prompt_seconds": args.prompt_seconds,
        "edit_modes": args.edit_modes,
        "ilvr": {
            "lambda_max": args.ilvr_lambda_max,
            "lambda_min": args.ilvr_lambda_min,
            "alpha": args.ilvr_alpha,
            "beta": args.ilvr_beta,
            "lowpass_factor": args.ilvr_lowpass_factor,
            "pull_until_t": args.ilvr_pull_until_t,
        },
        "generation_mode": "AnyAccomp native prompt path with left/right 2s prompts from A/B separated stems",
        "selected": [],
    }

    for item in index:
        pair_id = item["pair_id"]
        src = _source_for_item(source_package, item)
        dst = out_root / pair_id / src.name
        args.current_pair_id = pair_id
        report = regenerate_candidate(src, dst, args)
        new_item = {
            **item,
            "local_dir": str(dst),
            "mixed_preview_mp3": str(dst / "mixed_preview.mp3"),
            "A_phrase_mp3": str(dst / "A_phrase.mp3"),
            "B_phrase_mp3": str(dst / "B_phrase.mp3"),
            "stitched_vocal_mp3": str(dst / "stitched_vocal.mp3"),
            "generation_config": str(dst / "generation_config.json"),
            "prompt2_ilvr_regeneration": str(dst / "prompt2_ilvr_regeneration.json"),
            "prompt_seconds": args.prompt_seconds,
            "edit_modes": args.edit_modes,
            "edit_enabled": report["generation"]["edit_enabled"],
            "left_prompt_seconds": report["generation"]["left_prompt_seconds"],
            "right_prompt_seconds": report["generation"]["right_prompt_seconds"],
            "left_prompt_frames": report["generation"]["left_prompt_frames"],
            "right_prompt_frames": report["generation"]["right_prompt_frames"],
            "prompt_source": report["generation"]["prompt_source"],
            "modes": report["generation"]["modes"],
        }
        summary["selected"].append(new_item)
        print(f"done {pair_id}/{src.name}", flush=True)

    write_json(run_dir / "summary.json", summary)
    if out_package.resolve() != run_dir.resolve():
        ensure_dir(out_package)
        shutil.copytree(run_dir / "selected_outputs", out_package / "selected_outputs")
        shutil.copy2(run_dir / "summary.json", out_package / "summary.json")
    else:
        out_package = run_dir
    write_json(out_package / "LISTENING_INDEX.json", summary["selected"])
    logs = ensure_dir(out_package / "logs")
    shutil.copy2(Path(__file__), logs / Path(__file__).name)
    print(json.dumps({"selected_count": len(summary["selected"]), "package": str(out_package)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
