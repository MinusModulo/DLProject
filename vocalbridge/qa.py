from __future__ import annotations

from pathlib import Path

from .audio_io import audio_stats, read_audio, write_json


def audio_file_qa(path: str | Path) -> dict:
    audio, sr = read_audio(path)
    qa = audio_stats(audio, sr)
    qa["path"] = str(path)
    qa["exists"] = Path(path).exists()
    return qa


def write_audio_qa(path: str | Path, audio_path: str | Path, extra: dict | None = None) -> dict:
    qa = audio_file_qa(audio_path)
    if extra:
        qa.update(extra)
    write_json(path, qa)
    return qa
