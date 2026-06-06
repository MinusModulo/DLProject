from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .audio_io import audio_stats, ensure_dir, normalize_peak, read_audio, write_audio, write_json


STEMS = ("vocals", "drums", "bass", "other")
ROFORMER_MODEL_ID = "AEmotionStudio/roformer-models"
ROFORMER_MODEL_SUBDIR = "mel_band_roformer/4stems_large"
ROFORMER_LOCAL_DIR = Path("pretrained") / "roformer" / "mel_band_roformer" / "4stems_large"
ROFORMER_CODE_ROOTS = (
    Path(os.environ["VOCALBRIDGE_ROFORMER_CODE_ROOT"]) if os.environ.get("VOCALBRIDGE_ROFORMER_CODE_ROOT") else None,
    Path("third_party") / "Music-Source-Separation-Training",
    Path("/root/DLProject_pipeline_run/third_party/Music-Source-Separation-Training"),
)


def lowpass(audio: np.ndarray, sr: int, cutoff: float) -> np.ndarray:
    try:
        from scipy.signal import butter, sosfiltfilt

        sos = butter(3, cutoff / (sr * 0.5), btype="lowpass", output="sos")
        return sosfiltfilt(sos, audio, axis=0).astype(np.float32)
    except Exception:
        win = max(3, int(sr / cutoff))
        kernel = np.ones(win, dtype=np.float32) / win
        return np.vstack([np.convolve(audio[:, c], kernel, mode="same") for c in range(audio.shape[1])]).T


def _coerce_tuple(value) -> tuple:
    if isinstance(value, tuple):
        return value
    if isinstance(value, list):
        return tuple(value)
    return value


def _load_roformer_config(config_path: Path) -> dict:
    import yaml

    raw = yaml.load(config_path.read_text(encoding="utf-8"), Loader=yaml.FullLoader) or {}
    for section in ("audio", "model", "training", "inference", "loss_multistft"):
        if section not in raw:
            raw[section] = {}
    for key in ("multi_stft_resolutions_window_sizes",):
        if key in raw["model"]:
            raw["model"][key] = _coerce_tuple(raw["model"][key])
    for key in ("instruments",):
        if key in raw["training"]:
            raw["training"][key] = list(raw["training"][key])
    return raw


def _roformer_code_root() -> Path:
    for root in ROFORMER_CODE_ROOTS:
        if root is None:
            continue
        root = root.expanduser()
        if (root / "models" / "bs_roformer").exists():
            return root
    tried = ", ".join(str(root) for root in ROFORMER_CODE_ROOTS if root is not None)
    raise RuntimeError(
        "Missing RoFormer code checkout with models/bs_roformer. "
        f"Tried: {tried}"
    )


@contextmanager
def _prepend_sys_path(path: Path):
    path_s = str(path.resolve())
    saved_models = {name: module for name, module in list(sys.modules.items()) if name == "models" or name.startswith("models.")}
    for name in saved_models:
        sys.modules.pop(name, None)
    sys.path.insert(0, path_s)
    try:
        yield
    finally:
        for name in [name for name in list(sys.modules) if name == "models" or name.startswith("models.")]:
            sys.modules.pop(name, None)
        sys.modules.update(saved_models)
        try:
            sys.path.remove(path_s)
        except ValueError:
            pass


def _resolve_roformer_assets(local_dir: Path | None = None) -> tuple[Path, Path]:
    local_dir = Path(local_dir or ROFORMER_LOCAL_DIR)
    candidates = [
        local_dir,
        local_dir / ROFORMER_MODEL_SUBDIR,
    ]
    for base in candidates:
        config_path = base / "config.yaml"
        weights_path = base / "model.safetensors"
        if config_path.exists() and weights_path.exists():
            return config_path, weights_path
    try:
        from huggingface_hub import snapshot_download

        endpoint = os.environ.get("HF_ENDPOINT") or "https://hf-mirror.com"
        snapshot_download(
            repo_id=ROFORMER_MODEL_ID,
            local_dir=str(local_dir),
            local_dir_use_symlinks=False,
            allow_patterns=[f"{ROFORMER_MODEL_SUBDIR}/*"],
            endpoint=endpoint,
        )
    except Exception as exc:
        raise RuntimeError(
            "RoFormer weights are missing and automatic download failed. "
            f"Expected files under {local_dir}. Set HF_ENDPOINT=https://hf-mirror.com and retry."
        ) from exc
    for base in candidates:
        config_path = base / "config.yaml"
        weights_path = base / "model.safetensors"
        if config_path.exists() and weights_path.exists():
            return config_path, weights_path
    raise RuntimeError(f"RoFormer assets not found under {local_dir}")


def _build_roformer_model(model_name: str, config_path: Path):
    cfg = _load_roformer_config(config_path)
    model_cfg = dict(cfg["model"])
    with _prepend_sys_path(_roformer_code_root()):
        if "mel_band" in model_name.lower():
            from models.bs_roformer import MelBandRoformer

            model = MelBandRoformer(**model_cfg)
        else:
            from models.bs_roformer import BSRoformer

            model = BSRoformer(**model_cfg)
    return model, cfg


def _load_roformer_weights(model, weights_path: Path) -> None:
    from safetensors.torch import load_file

    state = load_file(str(weights_path), device="cpu")
    if "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    if any(key.startswith("model.") for key in state):
        state = {key.removeprefix("model."): value for key, value in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [key for key in missing if not key.endswith("rotary_embed.freqs")]
    if missing:
        raise RuntimeError(f"RoFormer checkpoint is missing {len(missing)} parameters, first: {missing[:5]}")
    if unexpected:
        raise RuntimeError(f"RoFormer checkpoint has unexpected parameters, first: {unexpected[:5]}")


def _get_overlap_window(chunk_size: int, fade_size: int) -> np.ndarray:
    window = np.ones(chunk_size, dtype=np.float32)
    if fade_size <= 0:
        return window
    fadein = np.linspace(0.0, 1.0, fade_size, dtype=np.float32)
    fadeout = np.linspace(1.0, 0.0, fade_size, dtype=np.float32)
    window[:fade_size] = fadein
    window[-fade_size:] = fadeout
    return window


def _run_roformer_chunks(model, cfg: dict, audio: np.ndarray, device: str) -> dict[str, np.ndarray]:
    import torch

    instruments = list(cfg["training"].get("instruments", ("drums", "bass", "other", "vocals")))
    chunk_size = int(cfg["audio"].get("chunk_size") or cfg["inference"].get("chunk_size") or len(audio))
    num_overlap = max(1, int(cfg["inference"].get("num_overlap", 4)))
    batch_size = max(1, int(cfg["inference"].get("batch_size", 1)))
    use_amp = bool(cfg["training"].get("use_amp", True)) and device.startswith("cuda")
    fade_size = chunk_size // 10
    step = max(1, chunk_size // num_overlap)
    border = max(0, chunk_size - step)
    length_init = int(audio.shape[1])
    mix = audio
    if length_init > 2 * border and border > 0:
        mix = np.pad(mix, ((0, 0), (border, border)), mode="reflect")
    window = _get_overlap_window(chunk_size, fade_size)
    num_sources = len(instruments)
    result = np.zeros((num_sources, mix.shape[0], mix.shape[1]), dtype=np.float32)
    counter = np.zeros_like(result)

    starts = list(range(0, mix.shape[1], step))
    for batch_start in range(0, len(starts), batch_size):
        batch_items = []
        batch_meta = []
        current = starts[batch_start : batch_start + batch_size]
        for start in current:
            part = mix[:, start : start + chunk_size]
            seg_len = part.shape[1]
            if seg_len < chunk_size:
                pad_mode = "reflect" if seg_len > chunk_size // 2 else "constant"
                pad_width = chunk_size - seg_len
                if pad_mode == "reflect" and seg_len <= 1:
                    pad_mode = "constant"
                part = np.pad(part, ((0, 0), (0, pad_width)), mode=pad_mode)
            batch_items.append(part)
            batch_meta.append((start, seg_len))
        batch = torch.tensor(np.stack(batch_items, axis=0), dtype=torch.float32, device=device)
        with torch.inference_mode():
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    pred = model(batch)
            else:
                pred = model(batch)
        pred_np = pred.detach().float().cpu().numpy()
        for index, (start, seg_len) in enumerate(batch_meta):
            local_window = window.copy()
            if start == 0:
                local_window[:fade_size] = 1.0
            if start + chunk_size >= mix.shape[1]:
                local_window[-fade_size:] = 1.0
            result[..., start : start + seg_len] += pred_np[index, ..., :seg_len] * local_window[:seg_len]
            counter[..., start : start + seg_len] += local_window[:seg_len]
    estimated = result / np.maximum(counter, 1e-8)
    if length_init > 2 * border and border > 0:
        estimated = estimated[..., border:-border]
    output = {}
    for stem, data in zip(instruments, estimated):
        output[stem] = data.T.astype(np.float32)
    return output


def _run_roformer_api(input_path: Path, output_dir: Path, model_name: str) -> dict:
    import torch

    config_path, weights_path = _resolve_roformer_assets()
    model, cfg = _build_roformer_model(model_name, config_path)
    _load_roformer_weights(model, weights_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    sample_rate = int(cfg["audio"].get("sample_rate", 44100))
    audio, sr = read_audio(input_path, target_sr=sample_rate)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    mix = audio.T.astype(np.float32)
    stems = _run_roformer_chunks(model, cfg, mix, device)
    ordered = {}
    for stem in STEMS:
        data = stems.get(stem)
        if data is None:
            raise RuntimeError(f"RoFormer output missing stem: {stem}")
        if np.max(np.abs(data)) > 0.98:
            data = normalize_peak(data, 0.98)
        write_audio(output_dir / f"{stem}.wav", data, sample_rate)
        ordered[stem] = data
    return {
        "backend": "roformer_api",
        "device": device,
        "model_repo": ROFORMER_MODEL_ID,
        "model_subdir": ROFORMER_MODEL_SUBDIR,
        "weights_path": str(weights_path),
        "config_path": str(config_path),
        "sources": list(STEMS),
        "sample_rate": sample_rate,
    }


def _run_roformer_worker(input_path: Path, output_dir: Path, model_name: str) -> dict:
    cmd = [
        sys.executable,
        "-m",
        "vocalbridge.separation",
        "--roformer-worker",
        "--input",
        str(input_path),
        "--output-dir",
        str(output_dir),
        "--model",
        model_name,
    ]
    project_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(project_root) + os.pathsep + env.get("PYTHONPATH", "")
    for old_name in ("metadata.json", "vocals.wav", "drums.wav", "bass.wav", "other.wav"):
        old_path = output_dir / old_name
        if old_path.exists():
            old_path.unlink()
    proc = subprocess.run(cmd, cwd=str(project_root), env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(detail or f"RoFormer worker exited with code {proc.returncode}")
    meta_path = output_dir / "metadata.json"
    payload = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if payload.get("status") != "ok":
        raise RuntimeError(payload.get("reason") or "RoFormer worker did not write ok metadata")
    return {k: v for k, v in payload.items() if k not in {"input", "model", "status"}}


def _run_demucs_api(input_path: Path, output_dir: Path, model_name: str) -> dict:
    import torch
    import static_ffmpeg
    from demucs.apply import apply_model
    from demucs.repo import BagOfModels
    from demucs.separate import get_model_from_args, get_parser, load_track

    static_ffmpeg.add_paths()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    parser = get_parser()
    args = parser.parse_args(["-n", model_name, "--device", device, "--shifts", "1", "--overlap", "0.25", str(input_path)])
    model = get_model_from_args(args)
    model.to(device)
    model.eval()
    wav = load_track(input_path, model.audio_channels, model.samplerate)
    ref = wav.mean(0)
    wav -= ref.mean()
    wav /= ref.std()
    sources = apply_model(
        model,
        wav[None],
        device=device,
        shifts=args.shifts,
        split=args.split,
        overlap=args.overlap,
        progress=False,
        num_workers=args.jobs,
        segment=args.segment,
    )[0]
    sources *= ref.std()
    sources += ref.mean()
    for source, name in zip(sources, model.sources):
        data = source.detach().cpu().numpy().T.astype(np.float32)
        if np.max(np.abs(data)) > 0.98:
            data = normalize_peak(data, 0.98)
        write_audio(output_dir / f"{name}.wav", data, model.samplerate)
    return {
        "backend": "demucs_api",
        "device": device,
        "sources": list(model.sources),
        "bag_models": len(model.models) if isinstance(model, BagOfModels) else 1,
        "sample_rate": model.samplerate,
    }


def separate_song(
    input_path: str | Path,
    output_dir: str | Path,
    model: str = "mel_band_roformer_4stems_large",
    sr: int = 44100,
) -> dict:
    input_path = Path(input_path)
    output_dir = ensure_dir(output_dir)
    meta = {"input": str(input_path), "model": model, "status": "ok"}
    roformer_requested = model.lower() in {
        "roformer",
        "roformer_4stem",
        "mel_band_roformer",
        "mel_band_roformer_4stems",
        "mel_band_roformer_4stems_large",
        "4stems_large",
    }
    if roformer_requested:
        try:
            meta.update(_run_roformer_worker(input_path, output_dir, "mel_band_roformer_4stems_large"))
            write_json(output_dir / "metadata.json", meta)
            return meta
        except Exception as exc:
            meta["status"] = "failed"
            meta["failed_backend"] = "roformer_worker"
            meta["reason"] = str(exc)
            write_json(output_dir / "metadata.json", meta)
            raise RuntimeError(f"RoFormer separation failed: {exc}") from exc
    if importlib.util.find_spec("demucs") is not None:
        try:
            meta.update(_run_demucs_api(input_path, output_dir, model))
            write_json(output_dir / "metadata.json", meta)
            return meta
        except Exception as exc:
            meta["status"] = "failed"
            meta["failed_backend"] = "demucs_api"
            meta["reason"] = str(exc)
            write_json(output_dir / "metadata.json", meta)
            raise RuntimeError(f"Demucs separation failed: {exc}") from exc
        meta["backend"] = "demucs_cli"
    else:
        raise RuntimeError(f"Demucs is not installed for model {model}")
    tmp_root = output_dir / "_demucs_tmp"
    cmd = [sys.executable, "-m", "demucs.separate", "-n", model, "-o", str(tmp_root), str(input_path)]
    try:
        env = os.environ.copy()
        try:
            import static_ffmpeg

            static_ffmpeg.add_paths()
            env["PATH"] = os.environ.get("PATH", env.get("PATH", ""))
        except Exception:
            pass
        try:
            import imageio_ffmpeg

            ffmpeg_dir = str(Path(imageio_ffmpeg.get_ffmpeg_exe()).parent)
            env["PATH"] = ffmpeg_dir + os.pathsep + env.get("PATH", "")
        except Exception:
            pass
        result = subprocess.run(cmd, text=True, capture_output=True, check=True, env=env)
        meta["stdout"] = result.stdout[-4000:]
        meta["stderr"] = result.stderr[-4000:]
        stem_root = next(tmp_root.glob(f"{model}/*"), None)
        if not stem_root:
            raise RuntimeError("Demucs output directory not found")
        for stem in STEMS:
            src = stem_root / f"{stem}.wav"
            if not src.exists():
                raise RuntimeError(f"missing Demucs stem {stem}")
            shutil.copy2(src, output_dir / f"{stem}.wav")
    except Exception as exc:
        meta["status"] = "failed"
        meta["failed_backend"] = "demucs_cli"
        meta["reason"] = str(exc)
        if isinstance(exc, subprocess.CalledProcessError):
            meta["stdout"] = (exc.stdout or "")[-4000:]
            meta["stderr"] = (exc.stderr or "")[-4000:]
        write_json(output_dir / "metadata.json", meta)
        raise RuntimeError(f"Demucs CLI separation failed: {exc}") from exc
    write_json(output_dir / "metadata.json", meta)
    return meta


def separation_qa(session_dir: str | Path) -> dict:
    session_dir = Path(session_dir)
    report = {}
    for song in ("A", "B"):
        report[song] = {}
        for stem in STEMS:
            path = session_dir / "separation" / song / f"{stem}.wav"
            if path.exists():
                audio, sr = read_audio(path)
                report[song][stem] = audio_stats(audio, sr) | {"missing": False}
            else:
                report[song][stem] = {"missing": True}
        report[song]["failures"] = [
            stem for stem, qa in report[song].items() if isinstance(qa, dict) and (qa.get("missing") or qa.get("peak", 0) >= 0.999)
        ]
    write_json(session_dir / "separation" / "qa_separation.json", report)
    return report


def _run_worker_cli() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--roformer-worker", action="store_true")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="mel_band_roformer_4stems_large")
    args = parser.parse_args()
    if not args.roformer_worker:
        parser.error("Only --roformer-worker is supported")
    input_path = Path(args.input)
    output_dir = ensure_dir(args.output_dir)
    meta = {"input": str(input_path), "model": args.model, "status": "ok"}
    try:
        meta.update(_run_roformer_api(input_path, output_dir, args.model))
        write_json(output_dir / "metadata.json", meta)
        return 0
    except Exception as exc:
        meta["status"] = "failed"
        meta["failed_backend"] = "roformer_api"
        meta["reason"] = str(exc)
        write_json(output_dir / "metadata.json", meta)
        raise


if __name__ == "__main__":
    raise SystemExit(_run_worker_cli())

