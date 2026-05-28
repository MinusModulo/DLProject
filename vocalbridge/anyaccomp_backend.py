from __future__ import annotations

import contextlib
import os
import random
import sys
from pathlib import Path

import numpy as np

from .audio_io import ensure_dir, normalize_peak, read_audio, read_json, resample_audio, write_audio, write_json


def generate_fallback_accompaniment(vocal_path: str | Path, out_wav: str | Path, seed: int = 0) -> dict:
    audio, sr = read_audio(vocal_path)
    n = len(audio)
    t = np.arange(n, dtype=np.float32) / sr
    rng = np.random.default_rng(seed)
    root = 55.0 * (2 ** ((seed % 5) / 12))
    bass = 0.13 * np.sin(2 * np.pi * root * t)[:, None]
    pad = 0.06 * np.sin(2 * np.pi * root * 2 * t)[:, None] + 0.04 * np.sin(2 * np.pi * root * 3 * t)[:, None]
    beat = ((np.sin(2 * np.pi * 2.0 * t) > 0.96).astype(np.float32) * 0.10)[:, None]
    noise = rng.normal(0, 0.015, size=(n, 1)).astype(np.float32) * beat
    accomp = bass + pad + noise
    if audio.shape[1] > 1:
        accomp = np.repeat(accomp, audio.shape[1], axis=1)
    write_audio(out_wav, normalize_peak(accomp, 0.75), sr)
    return {"backend": "fallback_synth", "seed": seed, "status": "ok", "note": "AnyAccomp not executed; generated deterministic DSP accompaniment."}


_PIPELINE_CACHE: dict[tuple[str, str], object] = {}


@contextlib.contextmanager
def _pushd(path: Path):
    old = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _anyaccomp_root(explicit: str | Path | None = None) -> Path:
    root = Path(explicit) if explicit else _project_root() / "third_party" / "AnyAccomp"
    return root.resolve()


def _ensure_anyaccomp_import(root: Path) -> None:
    root_s = str(root)
    if root_s not in sys.path:
        sys.path.insert(0, root_s)


def _ensure_pretrained_layout(root: Path) -> Path:
    pre = root / "pretrained"
    nested = pre / "pretrained"
    if nested.exists():
        for name in ("vq", "flow_matching", "vocoder"):
            link = pre / name
            target = nested / name
            if target.exists() and not link.exists():
                try:
                    link.symlink_to(target, target_is_directory=True)
                except OSError:
                    import shutil

                    shutil.copytree(target, link)
    required = [pre / "vq", pre / "flow_matching", pre / "vocoder"]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing AnyAccomp pretrained directories: " + ", ".join(missing))
    return pre


def _load_pipeline(root: Path, device: str):
    cache_key = (str(root), device)
    if cache_key in _PIPELINE_CACHE:
        return _PIPELINE_CACHE[cache_key]
    _ensure_anyaccomp_import(root)
    _ensure_pretrained_layout(root)
    from anyaccomp.inference_utils import Sing2SongInferencePipeline

    with _pushd(root):
        pipeline = Sing2SongInferencePipeline(
            "./pretrained/flow_matching",
            "./config/flow_matching.json",
            "./pretrained/vocoder",
            "./config/vocoder.json",
            device=device,
        )
        pipeline.sample_rate = 24000
    _PIPELINE_CACHE[cache_key] = pipeline
    return pipeline


def _run_anyaccomp(
    vocal_path: str | Path,
    out_wav: str | Path,
    seed: int,
    root: Path,
    device: str,
    n_timesteps: int,
    cfg: float,
) -> dict:
    import librosa
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    pipeline = _load_pipeline(root, device)
    vocal_audio, _ = librosa.load(str(vocal_path), sr=24000, mono=True)
    vocal_tensor = torch.tensor(vocal_audio, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        vocal_mel = pipeline.encode_vocal(vocal_tensor)
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.startswith("cuda") else contextlib.nullcontext()
        with amp_ctx:
            mel = pipeline.model.reverse_diffusion(vocal_mel=vocal_mel, n_timesteps=n_timesteps, cfg=cfg)
        wav = pipeline._generate_audio(mel.float()).squeeze().detach().cpu().numpy()
    wav = librosa.util.fix_length(data=wav, size=len(vocal_audio)).astype(np.float32)
    write_audio(out_wav, normalize_peak(wav[:, None], 0.95), 24000)
    return {
        "backend": "anyaccomp",
        "status": "ok",
        "seed": seed,
        "device": device,
        "n_timesteps": n_timesteps,
        "cfg": cfg,
        "sample_rate": 24000,
        "anyaccomp_root": str(root),
    }


def _prepare_official_condition(vocal_path: str | Path, sample_dir: Path) -> tuple[Path, dict]:
    """Create a 3-30s continuous AnyAccomp condition track.

    The official demo accepts one continuous vocal/instrument clip. Our bridge
    vocal contains an intentional silent gap, so we condition AnyAccomp on
    A_phrase + B_phrase and insert the generated accompaniment gap afterward.
    """
    cand_dir = sample_dir.parent
    a_path = cand_dir / "A_phrase.wav"
    b_path = cand_dir / "B_phrase.wav"
    metadata = read_json(cand_dir / "metadata.json", {})
    if not (a_path.exists() and b_path.exists() and metadata):
        audio, sr = read_audio(vocal_path, target_sr=24000, mono=True)
        duration = len(audio) / sr
        if not 3.0 <= duration <= 30.0:
            raise ValueError(f"AnyAccomp official input duration must be 3-30s; got {duration:.2f}s")
        return Path(vocal_path), {"condition_mode": "direct_vocal", "condition_duration": duration}

    a_audio, sr = read_audio(a_path, target_sr=24000, mono=True)
    b_audio, _ = read_audio(b_path, target_sr=24000, mono=True)
    condition = np.concatenate([a_audio, b_audio], axis=0)
    duration = len(condition) / sr
    if not 3.0 <= duration <= 30.0:
        raise ValueError(
            f"AnyAccomp official input duration must be 3-30s after removing bridge gap; got {duration:.2f}s"
        )
    condition_path = sample_dir / "anyaccomp_input.wav"
    write_audio(condition_path, condition, sr)
    return condition_path, {
        "condition_mode": "gapless_A_plus_B",
        "condition_duration": duration,
        "a_condition_seconds": len(a_audio) / sr,
        "b_condition_seconds": len(b_audio) / sr,
        "gap_seconds_to_restore": float(metadata.get("gap_seconds", 0.0)),
    }


def _restore_bridge_gap(accomp_path: Path, condition_meta: dict) -> None:
    if condition_meta.get("condition_mode") != "gapless_A_plus_B":
        return
    audio, sr = read_audio(accomp_path, target_sr=24000, mono=True)
    a_len = int(round(float(condition_meta["a_condition_seconds"]) * sr))
    gap_len = int(round(float(condition_meta["gap_seconds_to_restore"]) * sr))
    if gap_len <= 0 or a_len <= 0 or a_len >= len(audio):
        return
    left = audio[:a_len]
    right = audio[a_len:]
    if len(left) and len(right):
        tail = left[-min(len(left), gap_len) :]
        head = right[: min(len(right), gap_len)]
        gap = np.zeros((gap_len, audio.shape[1]), dtype=np.float32)
        if len(tail):
            tail = resample_audio(tail, sr, sr)
            n = min(len(tail), gap_len)
            gap[:n] += tail[-n:] * np.linspace(0.35, 0.0, n, dtype=np.float32)[:, None]
        if len(head):
            n = min(len(head), gap_len)
            gap[-n:] += head[:n] * np.linspace(0.0, 0.35, n, dtype=np.float32)[:, None]
    else:
        gap = np.zeros((gap_len, audio.shape[1]), dtype=np.float32)
    write_audio(accomp_path, normalize_peak(np.concatenate([left, gap, right], axis=0), 0.95), sr)


def generate_anyaccomp(
    vocal_path: str | Path,
    sample_dir: str | Path,
    seed: int = 0,
    anyaccomp_root: str | Path | None = None,
    device: str = "cuda",
    n_timesteps: int = 50,
    cfg: float = 3.0,
    fallback_on_error: bool = True,
) -> dict:
    sample_dir = Path(sample_dir)
    ensure_dir(sample_dir)
    out_wav = sample_dir / "accompaniment.wav"
    root = _anyaccomp_root(anyaccomp_root)
    log_path = sample_dir / "anyaccomp_log.txt"
    try:
        condition_path, condition_meta = _prepare_official_condition(vocal_path, sample_dir)
        meta = _run_anyaccomp(condition_path, out_wav, seed, root, device, n_timesteps, cfg)
        _restore_bridge_gap(out_wav, condition_meta)
        meta.update(condition_meta)
        log_path.write_text("AnyAccomp neural accompaniment generated successfully.\n", encoding="utf-8")
    except Exception as exc:
        if not fallback_on_error:
            write_json(sample_dir / "generation_config.json", {"backend": "anyaccomp", "status": "failed", "reason": str(exc)})
            raise
        meta = generate_fallback_accompaniment(vocal_path, out_wav, seed)
        meta.update({"status": "fallback", "failed_backend": "anyaccomp", "reason": str(exc), "anyaccomp_root": str(root)})
        log_path.write_text(f"AnyAccomp failed; fallback accompaniment used.\nReason: {exc}\n", encoding="utf-8")
    write_json(sample_dir / "generation_config.json", meta)
    return meta
