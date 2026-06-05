from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import json
from vocalbridge.audio_io import ffmpeg_exe


def has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", default="outputs/sessions/env_check")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    try:
        import torch

        torch_info = {"installed": True, "cuda": bool(torch.cuda.is_available())}
    except Exception as exc:
        torch_info = {"installed": False, "cuda": False, "error": str(exc)}
    report = {
        "python": sys.version,
        "ffmpeg": bool(ffmpeg_exe()),
        "ffmpeg_path": ffmpeg_exe(),
        "torch": torch_info,
        "demucs": has_module("demucs"),
        "basic_pitch": has_module("basic_pitch"),
        "transformers": has_module("transformers"),
        "timm": has_module("timm"),
        "huggingface_hub": has_module("huggingface_hub"),
        "laion_clap": has_module("laion_clap"),
        "msclap": has_module("msclap"),
        "soundfile": has_module("soundfile"),
        "numpy": has_module("numpy"),
        "scipy": has_module("scipy"),
        "AnyAccomp_path": Path("third_party/AnyAccomp").exists() or Path("../AnyAccomp").exists(),
        "AnyAccomp_pretrained": Path("third_party/AnyAccomp/pretrained").exists(),
        "AudioCraft_path": Path("../audiocraft").exists(),
    }
    Path(args.session).mkdir(parents=True, exist_ok=True)
    (Path(args.session) / "env_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {Path(args.session) / 'env_report.json'}")


if __name__ == "__main__":
    main()
