from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio_io import read_audio


def plot_waveform(audio_path: str | Path, out_png: str | Path, title: str = "") -> bool:
    try:
        import matplotlib.pyplot as plt

        audio, sr = read_audio(audio_path, mono=True)
        t = np.arange(len(audio)) / sr
        plt.figure(figsize=(8, 2.4))
        plt.plot(t, audio[:, 0], linewidth=0.5)
        plt.title(title)
        plt.xlabel("seconds")
        plt.tight_layout()
        Path(out_png).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_png)
        plt.close()
        return True
    except Exception:
        return False
