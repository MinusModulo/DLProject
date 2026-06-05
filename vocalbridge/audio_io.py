from __future__ import annotations

import json
import math
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: str | Path, data: Any) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path: str | Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg: dict[str, Any] = {}
    if path and Path(path).exists():
        try:
            import yaml

            cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        except Exception:
            cfg = {}
    return cfg


def command_exists(name: str) -> bool:
    if name == "ffmpeg" and ffmpeg_exe() is not None:
        return True
    try:
        import static_ffmpeg

        static_ffmpeg.add_paths()
    except Exception:
        pass
    return shutil.which(name) is not None


def ffmpeg_exe() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import static_ffmpeg

        static_ffmpeg.add_paths()
        found = shutil.which("ffmpeg")
        if found:
            return found
    except Exception:
        pass
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        return str(exe) if exe else None
    except Exception:
        return None


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sr = wf.getframerate()
        width = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if width == 2:
        data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        data = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        data = np.frombuffer(frames, dtype=np.uint8).astype(np.float32)
        data = (data - 128.0) / 128.0
    if channels > 1:
        data = data.reshape(-1, channels)
    else:
        data = data.reshape(-1, 1)
    return data, sr


def read_audio(path: str | Path, target_sr: int | None = None, mono: bool = False) -> tuple[np.ndarray, int]:
    path = Path(path).expanduser()
    try:
        import soundfile as sf

        audio, sr = sf.read(str(path), always_2d=True, dtype="float32")
    except Exception:
        if path.suffix.lower() != ".wav":
            tmp = path.with_suffix(".vb_tmp.wav")
            convert_audio(path, tmp, sample_rate=target_sr)
            audio, sr = _read_wav(tmp)
            tmp.unlink(missing_ok=True)
        else:
            audio, sr = _read_wav(path)
    if target_sr and sr != target_sr:
        audio = resample_audio(audio, sr, target_sr)
        sr = target_sr
    if mono and audio.ndim == 2:
        audio = audio.mean(axis=1, keepdims=True)
    return audio.astype(np.float32), sr


def write_audio(path: str | Path, audio: np.ndarray, sr: int) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        audio = audio[:, None]
    audio = np.nan_to_num(audio)
    audio = np.clip(audio, -1.0, 1.0)
    try:
        import soundfile as sf

        sf.write(str(path), audio, sr)
    except Exception:
        pcm = (audio * 32767.0).astype("<i2")
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(audio.shape[1])
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())


def convert_audio(src: str | Path, dst: str | Path, sample_rate: int | None = 44100) -> None:
    src = Path(src).expanduser()
    dst = Path(dst)
    ensure_dir(dst.parent)
    ffmpeg = ffmpeg_exe()
    if ffmpeg:
        cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src)]
        if sample_rate:
            cmd += ["-ar", str(sample_rate)]
        cmd += [str(dst)]
        subprocess.run(cmd, check=True)
    else:
        if src.suffix.lower() == ".wav":
            shutil.copy2(src, dst)
        else:
            try:
                import soundfile as sf

                audio, sr = sf.read(str(src), always_2d=True, dtype="float32")
                if sample_rate and sr != sample_rate:
                    audio = resample_audio(audio, sr, sample_rate)
                    sr = sample_rate
                write_audio(dst, audio, sr)
            except Exception as exc:
                raise RuntimeError("ffmpeg or libsndfile MP3 support is required to convert non-WAV input") from exc


def export_mp3(src_wav: str | Path, dst_mp3: str | Path, bitrate: str = "192k") -> bool:
    ensure_dir(Path(dst_mp3).parent)
    ffmpeg = ffmpeg_exe()
    if ffmpeg:
        subprocess.run(
            [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src_wav), "-b:a", bitrate, str(dst_mp3)],
            check=True,
        )
        return True
    try:
        import soundfile as sf

        audio, sr = sf.read(str(src_wav), always_2d=True, dtype="float32")
        sf.write(str(dst_mp3), audio, sr, format="MP3")
        return True
    except Exception:
        return False


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio.astype(np.float32)
    try:
        from scipy.signal import resample_poly

        gcd = math.gcd(orig_sr, target_sr)
        return resample_poly(audio, target_sr // gcd, orig_sr // gcd, axis=0).astype(np.float32)
    except Exception:
        ratio = target_sr / orig_sr
        new_len = max(1, int(round(len(audio) * ratio)))
        x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
        x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
        channels = [np.interp(x_new, x_old, audio[:, c]) for c in range(audio.shape[1])]
        return np.stack(channels, axis=1).astype(np.float32)


def audio_stats(audio: np.ndarray, sr: int) -> dict[str, float]:
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    rms = float(np.sqrt(np.mean(mono**2))) if mono.size else 0.0
    clipping = float(np.mean(np.abs(mono) >= 0.999)) if mono.size else 0.0
    active = float(np.mean(np.abs(mono) > max(0.01, rms * 0.4))) if mono.size else 0.0
    return {
        "duration": float(len(mono) / sr) if sr else 0.0,
        "sample_rate": float(sr),
        "peak": peak,
        "rms": rms,
        "clipping_fraction": clipping,
        "vocal_activity_ratio": active,
        "loudness_proxy": float(20 * np.log10(rms + 1e-9)),
    }


def normalize_peak(audio: np.ndarray, target: float = 0.97) -> np.ndarray:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak <= 1e-8:
        return audio.astype(np.float32)
    return (audio * min(target / peak, 16.0)).astype(np.float32)


def db_to_gain(db: float) -> float:
    return float(10 ** (db / 20.0))


def cut_audio(audio: np.ndarray, sr: int, start: float, end: float) -> np.ndarray:
    i0 = max(0, int(round(start * sr)))
    i1 = min(len(audio), int(round(end * sr)))
    return audio[i0:i1].copy()


def pad_or_trim(audio: np.ndarray, length: int) -> np.ndarray:
    if len(audio) > length:
        return audio[:length]
    if len(audio) < length:
        pad = np.zeros((length - len(audio), audio.shape[1]), dtype=np.float32)
        return np.concatenate([audio, pad], axis=0)
    return audio


def fade(audio: np.ndarray, sr: int, fade_seconds: float = 0.03) -> np.ndarray:
    out = audio.copy()
    n = min(len(out) // 2, int(sr * fade_seconds))
    if n > 1:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
        out[:n] *= ramp
        out[-n:] *= ramp[::-1]
    return out
