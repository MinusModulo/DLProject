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


def file_status(path: str) -> dict:
    p = Path(path)
    return {"path": path, "exists": p.exists(), "size": p.stat().st_size if p.is_file() else None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", default="outputs/sessions/env_check")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--no-fail", action="store_true", help="write the report without returning a failing exit code")
    args = parser.parse_args()
    try:
        import torch

        torch_info = {
            "installed": True,
            "version": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cuda": bool(torch.cuda.is_available()),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    except Exception as exc:
        torch_info = {"installed": False, "cuda": False, "error": str(exc)}
    try:
        import torchaudio

        torchaudio_info = {"installed": True, "version": torchaudio.__version__}
    except Exception as exc:
        torchaudio_info = {"installed": False, "error": str(exc)}
    required_modules = [
        "numpy",
        "scipy",
        "soundfile",
        "yaml",
        "matplotlib",
        "librosa",
        "huggingface_hub",
        "safetensors",
        "timm",
        "ml_collections",
        "rotary_embedding_torch",
        "beartype",
        "accelerate",
        "transformers",
        "tokenizers",
        "sentencepiece",
        "pyworld",
        "ruamel.yaml",
        "einops",
        "imageio_ffmpeg",
    ]
    assets = {
        "roformer_code": Path("third_party/Music-Source-Separation-Training").exists(),
        "roformer_config": file_status("pretrained/roformer/mel_band_roformer/4stems_large/config.yaml"),
        "roformer_weights": file_status("pretrained/roformer/mel_band_roformer/4stems_large/model.safetensors"),
        "anyaccomp_code": Path("third_party/AnyAccomp").exists(),
        "anyaccomp_vq": file_status("third_party/AnyAccomp/pretrained/vq/pytorch_model.bin"),
        "anyaccomp_flow": file_status("third_party/AnyAccomp/pretrained/flow_matching/pytorch_model.bin"),
        "anyaccomp_vocoder": file_status("third_party/AnyAccomp/pretrained/vocoder/model.safetensors"),
    }
    module_status = {name: has_module(name) for name in required_modules}
    missing = []
    if not torch_info.get("installed"):
        missing.append("torch")
    if not torch_info.get("cuda"):
        missing.append("torch_cuda")
    if not torchaudio_info.get("installed"):
        missing.append("torchaudio")
    missing.extend(name for name, ok in module_status.items() if not ok)
    if not assets["roformer_code"]:
        missing.append("third_party/Music-Source-Separation-Training")
    for key in ("roformer_config", "roformer_weights", "anyaccomp_vq", "anyaccomp_flow", "anyaccomp_vocoder"):
        if not assets[key]["exists"]:
            missing.append(assets[key]["path"])
    if not assets["anyaccomp_code"]:
        missing.append("third_party/AnyAccomp")
    report = {
        "status": "ok" if not missing else "failed",
        "missing": missing,
        "python": sys.version,
        "ffmpeg": bool(ffmpeg_exe()),
        "ffmpeg_path": ffmpeg_exe(),
        "torch": torch_info,
        "torchaudio": torchaudio_info,
        "required_modules": module_status,
        "optional_modules": {
            "basic_pitch": has_module("basic_pitch"),
            "allin1": has_module("allin1"),
            "beat_this": has_module("beat_this"),
            "demucs": has_module("demucs"),
            "gradio": has_module("gradio"),
        },
        "assets": assets,
    }
    Path(args.session).mkdir(parents=True, exist_ok=True)
    (Path(args.session) / "env_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {Path(args.session) / 'env_report.json'}")
    if missing and not args.no_fail:
        print("missing required environment entries:")
        for item in missing:
            print(f"  - {item}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
