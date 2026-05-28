from __future__ import annotations

import shutil
import subprocess
import sys
import importlib.util
import os
from pathlib import Path

import numpy as np

from .audio_io import audio_stats, ensure_dir, normalize_peak, read_audio, write_audio, write_json


STEMS = ("vocals", "drums", "bass", "other")


def _fallback_stems(input_path: Path, output_dir: Path, sr: int) -> dict:
    audio, sr = read_audio(input_path, target_sr=sr)
    if audio.shape[1] == 1:
        vocals = audio.copy()
        side = np.zeros_like(audio)
    else:
        mid = audio.mean(axis=1, keepdims=True)
        side = (audio[:, :1] - audio[:, 1:2]) * 0.5
        vocals = np.repeat(mid, audio.shape[1], axis=1)
    drums = np.repeat(side, audio.shape[1], axis=1) * 0.35
    bass = lowpass(vocals, sr, 180.0) * 0.35
    other = audio - vocals * 0.55
    stems = {"vocals": vocals, "drums": drums, "bass": bass, "other": other}
    for name, stem in stems.items():
        write_audio(output_dir / f"{name}.wav", normalize_peak(stem, 0.95), sr)
    return {"backend": "fallback_center_extract", "sample_rate": sr}


def lowpass(audio: np.ndarray, sr: int, cutoff: float) -> np.ndarray:
    try:
        from scipy.signal import butter, sosfiltfilt

        sos = butter(3, cutoff / (sr * 0.5), btype="lowpass", output="sos")
        return sosfiltfilt(sos, audio, axis=0).astype(np.float32)
    except Exception:
        win = max(3, int(sr / cutoff))
        kernel = np.ones(win, dtype=np.float32) / win
        return np.vstack([np.convolve(audio[:, c], kernel, mode="same") for c in range(audio.shape[1])]).T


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


def separate_song(input_path: str | Path, output_dir: str | Path, model: str = "htdemucs_ft", sr: int = 44100) -> dict:
    input_path = Path(input_path)
    output_dir = ensure_dir(output_dir)
    meta = {"input": str(input_path), "model": model, "status": "ok"}
    if importlib.util.find_spec("demucs") is not None:
        try:
            meta.update(_run_demucs_api(input_path, output_dir, model))
            write_json(output_dir / "metadata.json", meta)
            return meta
        except Exception as exc:
            meta["status"] = "fallback"
            meta["failed_backend"] = "demucs_api"
            meta["reason"] = str(exc)
            meta.update(_fallback_stems(input_path, output_dir, sr))
            write_json(output_dir / "metadata.json", meta)
            return meta
        meta["backend"] = "demucs_cli"
    else:
        meta.update(_fallback_stems(input_path, output_dir, sr))
        return meta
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
        meta["status"] = "fallback"
        meta["failed_backend"] = "demucs_cli"
        meta["reason"] = str(exc)
        if isinstance(exc, subprocess.CalledProcessError):
            meta["stdout"] = (exc.stdout or "")[-4000:]
            meta["stderr"] = (exc.stderr or "")[-4000:]
        meta.update(_fallback_stems(input_path, output_dir, sr))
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
