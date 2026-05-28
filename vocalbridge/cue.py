from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio_io import audio_stats, ensure_dir, read_audio, write_json


def _energy_fallback(audio_path: str | Path, song: str, out: Path) -> list[dict]:
    audio, sr = read_audio(audio_path, mono=True)
    mono = audio[:, 0]
    dur = audio_stats(audio, sr)["duration"]
    frame = max(1, int(sr * 0.5))
    energy = np.array([np.sqrt(np.mean(mono[i : i + frame] ** 2)) for i in range(0, len(mono), frame)])
    if len(energy) > 2:
        novelty = np.abs(np.diff(energy, prepend=energy[0]))
        idx = np.argsort(novelty)[-8:]
    else:
        idx = np.array([0])
    candidates = [{"time": float(min(dur, i * 0.5)), "confidence": float(novelty[i] / (novelty.max() + 1e-9)) if len(energy) > 2 else 0.1, "source": "energy_novelty"} for i in sorted(idx)]
    return candidates


_CUE_DETR_CACHE: dict[str, object] = {}


def _scale_scores(scores: list[float]) -> list[float]:
    arr = np.asarray(scores, dtype=np.float32)
    if arr.size == 0:
        return []
    denom = float(arr.max() - arr.min())
    if denom <= 1e-9:
        return [float(v) for v in arr]
    return [float(v) for v in ((arr - arr.min()) / denom)]


def _load_cue_detr(checkpoint: str, device: str):
    key = f"{checkpoint}:{device}"
    if key in _CUE_DETR_CACHE:
        return _CUE_DETR_CACHE[key]
    import torch
    from transformers import DetrForObjectDetection, DetrImageProcessor

    processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
    model = DetrForObjectDetection.from_pretrained(checkpoint)
    model.to(device)
    model.eval()
    _CUE_DETR_CACHE[key] = (processor, model)
    return processor, model


def _audio_to_cue_image(audio_path: str | Path):
    import librosa
    from matplotlib import cm
    from PIL import Image

    y, _ = librosa.load(str(audio_path), sr=22050, mono=True)
    mel = librosa.feature.melspectrogram(y=y, sr=22050, n_fft=2048)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    arr = mel_db[::-1]
    sm = cm.ScalarMappable(cmap="viridis")
    sm.set_clim(float(arr.min()), float(arr.max()))
    rgba = sm.to_rgba(arr, bytes=True)
    rgb_shape = (rgba.shape[1], rgba.shape[0])
    rgba = np.require(rgba, requirements="C")
    image = Image.frombuffer("RGBA", rgb_shape, rgba, "raw", "RGBA", 0, 1)
    return np.array(image)[:, :, :3]


def _cue_detr_candidates(
    audio_path: str | Path,
    checkpoint: str = "disco-eth/cue-detr",
    sensitivity: float = 0.9,
    radius_frames: int = 16,
) -> list[dict]:
    import librosa
    import torch
    from scipy.signal import find_peaks

    overlap = 0.75
    window_width = 355
    padding = 266
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor, model = _load_cue_detr(checkpoint, device)
    image = _audio_to_cue_image(audio_path)

    padded_w = image.shape[1] + padding
    n_windows = int(np.floor(padded_w / (window_width * (1 - overlap))))
    images = []
    borders = []
    for i in range(n_windows):
        left = int(np.floor(i * window_width * (1 - overlap))) - padding
        right = left + window_width
        borders.append(left)
        if left < 0:
            segment = image[:, :right]
            segment = np.pad(segment, ((0, 0), (-left, 0), (0, 0)), mode="linear_ramp")
        elif right > image.shape[1]:
            segment = image[:, left:]
            segment = np.pad(segment, ((0, 0), (0, right - left - segment.shape[1]), (0, 0)), mode="linear_ramp")
        else:
            segment = image[:, left:right]
        images.append(segment)

    encoding = processor.preprocess(images, do_resize=False, return_tensors="pt")
    pixel_values = encoding["pixel_values"].to(device)
    scores: list[float] = []
    positions: list[int] = []
    batch_size = 12
    with torch.no_grad():
        for start in range(0, pixel_values.shape[0], batch_size):
            batch = pixel_values[start : start + batch_size]
            outputs = model(batch)
            target_sizes = [(128, 355)] * batch.shape[0]
            predictions = processor.post_process_object_detection(outputs, threshold=0, target_sizes=target_sizes)
            for pred, border in zip(predictions, borders[start : start + batch_size]):
                if len(pred["scores"]) == 0:
                    continue
                scores.extend(pred["scores"].detach().cpu().tolist())
                centers = ((pred["boxes"][:, 0] + pred["boxes"][:, 2]) // 2 + border).long()
                positions.extend(centers.detach().cpu().tolist())

    valid = [(p, s) for p, s in zip(positions, _scale_scores(scores)) if p >= 0]
    if not valid:
        return []
    positions_sorted, scores_sorted = zip(*sorted(valid))
    peak_idx, props = find_peaks(scores_sorted, height=sensitivity, distance=radius_frames)
    candidates = []
    for idx in peak_idx:
        frame = int(positions_sorted[idx])
        time_s = float(librosa.frames_to_time(frame, sr=22050, hop_length=512, n_fft=2048))
        candidates.append(
            {
                "time": time_s,
                "frame": frame,
                "confidence": float(scores_sorted[idx]),
                "source": "cue_detr",
            }
        )
    return candidates


def _write_cue_plot(audio_path: str | Path, out_png: Path, cues: list[dict], title: str) -> None:
    try:
        import matplotlib.pyplot as plt

        audio, sr = read_audio(audio_path, mono=True)
        mono = audio[:, 0]
        frame = max(1, int(sr * 0.1))
        rms = np.array([np.sqrt(np.mean(mono[i : i + frame] ** 2)) for i in range(0, len(mono), frame)])
        t = np.arange(len(rms)) * frame / sr
        plt.figure(figsize=(10, 2.8))
        plt.plot(t, rms, linewidth=0.8)
        for cue in cues:
            plt.axvline(cue["time"], color="tab:red", alpha=0.55)
        plt.title(title)
        plt.xlabel("seconds")
        plt.tight_layout()
        plt.savefig(out_png)
        plt.close()
    except Exception:
        pass


def detect_cues(
    audio_path: str | Path,
    song: str,
    session_dir: str | Path,
    backend: str = "cue_detr",
    checkpoint: str = "disco-eth/cue-detr",
    sensitivity: float = 0.9,
    radius_frames: int = 16,
) -> list[dict]:
    out = ensure_dir(Path(session_dir) / "cue")
    meta = {"song": song, "backend": backend, "checkpoint": checkpoint, "candidates": []}
    try:
        if backend == "cue_detr":
            candidates = _cue_detr_candidates(audio_path, checkpoint=checkpoint, sensitivity=sensitivity, radius_frames=radius_frames)
            meta["candidates"] = candidates
            if not candidates:
                meta["warning"] = "cue_detr_returned_no_candidates"
        else:
            candidates = _energy_fallback(audio_path, song, out)
            meta["backend"] = "energy_fallback"
            meta["candidates"] = candidates
    except Exception as exc:
        candidates = _energy_fallback(audio_path, song, out)
        meta = {
            "song": song,
            "backend": "energy_fallback",
            "failed_backend": backend,
            "checkpoint": checkpoint,
            "reason": str(exc),
            "candidates": candidates,
        }
    write_json(out / f"{song}_cue_detr_candidates.json", meta)
    _write_cue_plot(audio_path, out / f"{song}_cue_plot.png", candidates, f"{song} cue candidates ({meta['backend']})")
    return candidates
