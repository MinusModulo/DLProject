from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np


def extract_features(audio_path: Path, hop_seconds: float) -> tuple[np.ndarray, float]:
    y, sr = librosa.load(audio_path, sr=22050, mono=True)
    hop = max(1, int(sr * hop_seconds))
    n_fft = 2048

    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop)[0]
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=n_fft, hop_length=hop)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, hop_length=hop)
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, hop_length=hop)
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=n_fft, hop_length=hop)[0]

    parts = [rms[None], onset[None], zcr[None], chroma, mfcc, contrast]
    min_frames = min(part.shape[1] for part in parts)
    x = np.concatenate([part[:, :min_frames] for part in parts], axis=0).T
    x = np.nan_to_num(x).astype(np.float32)
    x = (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-5)
    return x, float(len(y) / sr)


def fmt_time(seconds: float) -> str:
    minutes = int(seconds // 60)
    secs = seconds - minutes * 60
    return f"{minutes:02d}:{secs:05.2f}"
