from __future__ import annotations

import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vocalbridge.anyaccomp_backend import generate_anyaccomp
from vocalbridge.audio_io import (
    audio_stats,
    convert_audio,
    cut_audio,
    ensure_dir,
    export_mp3,
    fade,
    read_audio,
    read_json,
    write_audio,
    write_json,
)
from vocalbridge.mix_master import mix_pair
from vocalbridge.separation import separate_song
from vocalbridge.vocal_cleanup import cleanup_vocal


DATA_ROOT = ROOT / "outputs" / "dataset_builder"
AUDIO_DIR = DATA_ROOT / "audio"
CACHE_DIR = DATA_ROOT / "song_cache"
CATALOG_PATH = DATA_ROOT / "catalog.json"
DOWNLOADS = Path.home() / "Downloads"
SUPPORTED_MEDIA = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".mp4", ".m4v", ".mov", ".mkv", ".webm"}
VIDEO_EXTS = {".mp4", ".m4v", ".mov", ".mkv", ".webm"}


def _free_port(start: int = 7860, end: int = 7899) -> int:
    requested = os.environ.get("GRADIO_SERVER_PORT") or os.environ.get("PORT")
    if requested:
        return int(requested)
    for port in range(start, end + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise OSError(f"No free localhost port in {start}-{end}")


def _slug(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip())
    text = re.sub(r"_+", "_", text).strip("._")
    return text or "song"


def _catalog() -> dict[str, Any]:
    raw = read_json(CATALOG_PATH, {})
    return raw if isinstance(raw, dict) else {}


def _save_catalog(catalog: dict[str, Any]) -> None:
    ensure_dir(DATA_ROOT)
    write_json(CATALOG_PATH, catalog)


def _audio_duration(path: Path) -> float:
    try:
        audio, sr = read_audio(path, mono=True)
        return float(len(audio) / sr)
    except Exception:
        return 0.0


def _row(item: dict[str, Any]) -> list[Any]:
    return [
        item.get("id", ""),
        item.get("title", ""),
        bool(item.get("in_dataset", False)),
        item.get("b_start"),
        item.get("a_end"),
        round(float(item.get("duration", 0.0)), 2),
        item.get("audio_path", ""),
    ]


def _table(catalog: dict[str, Any] | None = None) -> list[list[Any]]:
    catalog = catalog or _catalog()
    return [_row(item) for item in sorted(catalog.values(), key=lambda x: str(x.get("title", "")).lower())]


def _choices(dataset_only: bool = False) -> list[str]:
    catalog = _catalog()
    values = []
    for item in sorted(catalog.values(), key=lambda x: str(x.get("title", "")).lower()):
        if dataset_only and not item.get("in_dataset"):
            continue
        values.append(str(item["id"]))
    return values


def _ffmpeg_extract_mp3(src: Path, dst: Path) -> None:
    ensure_dir(dst.parent)
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-vn", "-b:a", "192k", str(dst)],
        check=True,
    )


def scan_and_convert_downloads() -> tuple[list[list[Any]], list[str], list[str], str]:
    ensure_dir(AUDIO_DIR)
    catalog = _catalog()
    by_source = {str(item.get("source_path")): sid for sid, item in catalog.items()}
    converted = 0
    imported = 0
    skipped = 0
    errors: list[str] = []
    media = sorted([p for p in DOWNLOADS.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_MEDIA])
    used_ids = set(catalog)
    for src in media:
        key = str(src.resolve())
        if key in by_source:
            skipped += 1
            continue
        base = _slug(src.stem)
        sid = base
        n = 2
        while sid in used_ids:
            sid = f"{base}_{n}"
            n += 1
        used_ids.add(sid)
        dst = AUDIO_DIR / f"{sid}.mp3"
        try:
            if src.suffix.lower() in VIDEO_EXTS:
                _ffmpeg_extract_mp3(src, dst)
                converted += 1
            elif src.suffix.lower() == ".mp3":
                shutil.copy2(src, dst)
                imported += 1
            else:
                tmp_wav = AUDIO_DIR / f"{sid}.wav"
                convert_audio(src, tmp_wav, 44100)
                export_mp3(tmp_wav, dst)
                tmp_wav.unlink(missing_ok=True)
                imported += 1
            catalog[sid] = {
                "id": sid,
                "title": src.stem,
                "source_path": key,
                "audio_path": str(dst),
                "duration": _audio_duration(dst),
                "b_start": None,
                "a_end": None,
                "in_dataset": False,
                "created_at": time.time(),
            }
        except Exception as exc:
            errors.append(f"{src.name}: {exc}")
    _save_catalog(catalog)
    msg = f"scan complete: converted video={converted}, imported audio={imported}, skipped existing={skipped}, errors={len(errors)}"
    if errors:
        msg += "\n" + "\n".join(errors[:8])
    choices = _choices(dataset_only=False)
    dataset = _choices(dataset_only=True)
    return _table(catalog), choices, dataset, msg


def load_song(song_id: str | None) -> tuple[str | None, float | None, float | None, bool, str]:
    if not song_id:
        return None, None, None, False, "No song selected."
    item = _catalog().get(song_id)
    if not item:
        return None, None, None, False, f"Missing song id: {song_id}"
    return (
        item.get("audio_path"),
        item.get("b_start"),
        item.get("a_end"),
        bool(item.get("in_dataset", False)),
        f"{item.get('title')} ({item.get('duration', 0):.2f}s)",
    )


def save_markers(song_id: str | None, b_start: float | None, a_end: float | None, in_dataset: bool) -> tuple[list[list[Any]], list[str], str]:
    if not song_id:
        return _table(), _choices(True), "No song selected."
    catalog = _catalog()
    item = catalog.get(song_id)
    if not item:
        return _table(catalog), _choices(True), f"Missing song id: {song_id}"
    duration = float(item.get("duration", 0.0))
    b = None if b_start is None else max(0.0, min(float(b_start), duration))
    a = None if a_end is None else max(0.0, min(float(a_end), duration))
    item["b_start"] = b
    item["a_end"] = a
    item["in_dataset"] = bool(in_dataset)
    item["updated_at"] = time.time()
    _save_catalog(catalog)
    return _table(catalog), _choices(True), f"Saved {song_id}: B start={b}, A end={a}, in_dataset={bool(in_dataset)}"


def clear_markers(song_id: str | None) -> tuple[list[list[Any]], list[str], float | None, float | None, str]:
    if not song_id:
        return _table(), _choices(True), None, None, "No song selected."
    catalog = _catalog()
    if song_id in catalog:
        catalog[song_id]["b_start"] = None
        catalog[song_id]["a_end"] = None
        catalog[song_id]["updated_at"] = time.time()
        _save_catalog(catalog)
    return _table(catalog), _choices(True), None, None, f"Cleared markers for {song_id}."


def toggle_dataset(song_id: str | None) -> tuple[list[list[Any]], list[str], bool, str]:
    if not song_id:
        return _table(), _choices(True), False, "No song selected."
    catalog = _catalog()
    item = catalog.get(song_id)
    if not item:
        return _table(catalog), _choices(True), False, f"Missing song id: {song_id}"
    item["in_dataset"] = not bool(item.get("in_dataset", False))
    item["updated_at"] = time.time()
    _save_catalog(catalog)
    return _table(catalog), _choices(True), bool(item["in_dataset"]), f"{song_id} in_dataset={item['in_dataset']}"


def _copy_tree_files(src_dir: Path, dst_dir: Path) -> None:
    ensure_dir(dst_dir)
    for src in src_dir.glob("*"):
        if src.is_file():
            dst = dst_dir / src.name
            if not dst.exists():
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)


def _ensure_song_cache(song_id: str) -> Path:
    catalog = _catalog()
    item = catalog.get(song_id)
    if not item:
        raise ValueError(f"Unknown song id: {song_id}")
    cache = ensure_dir(CACHE_DIR / song_id)
    source_wav = cache / "input" / "original.wav"
    if not source_wav.exists():
        convert_audio(item["audio_path"], source_wav, 44100)
    sep = cache / "separation"
    required = [sep / f"{stem}.wav" for stem in ("vocals", "drums", "bass", "other")]
    if not all(p.exists() for p in required):
        separate_song(source_wav, sep)
    cleanup = cache / "cleanup"
    if not (cleanup / "selected.wav").exists():
        cleanup_vocal(sep / "vocals.wav", cleanup)
    return cache


def _install_cached_song(session: Path, role: str, song_id: str) -> None:
    cache = _ensure_song_cache(song_id)
    inp = ensure_dir(session / "input")
    shutil.copy2(cache / "input" / "original.wav", inp / f"{role}_original.wav")
    shutil.copy2(cache / "input" / "original.wav", inp / f"{role}_normalized.wav")
    _copy_tree_files(cache / "separation", session / "separation" / role)
    _copy_tree_files(cache / "cleanup", session / "cleanup" / role)


def _make_manual_candidate(session: Path, a_id: str, b_id: str, a_end: float, b_start: float, phrase_seconds: float = 15.0) -> Path:
    from vocalbridge.vocal_cleanup import cleaned_vocal_path

    cand = ensure_dir(session / "candidates" / f"cand_{a_id}_to_{b_id}_manual")
    a_start = max(0.0, float(a_end) - phrase_seconds)
    b_end = float(b_start) + phrase_seconds
    a_audio, sr = read_audio(cleaned_vocal_path(session, "A"))
    b_audio, _ = read_audio(cleaned_vocal_path(session, "B"), target_sr=sr)
    a_seg = fade(cut_audio(a_audio, sr, a_start, a_end), sr)
    b_seg = fade(cut_audio(b_audio, sr, b_start, b_end), sr)
    stitched = np.concatenate([a_seg, b_seg], axis=0)
    write_audio(cand / "A_phrase.wav", a_seg, sr)
    write_audio(cand / "B_phrase.wav", b_seg, sr)
    write_audio(cand / "stitched_vocal.wav", stitched, sr)
    write_audio(cand / "click_track.wav", np.zeros_like(stitched), sr)
    meta = {
        "status": "dataset_builder_manual",
        "A_song_id": a_id,
        "B_song_id": b_id,
        "A_phrase": {"start": a_start, "end": float(a_end), "duration": len(a_seg) / sr},
        "B_phrase": {"start": float(b_start), "end": b_end, "duration": len(b_seg) / sr},
        "gap_seconds": 0.0,
        "gap_beats": 0,
        "prompt_layout": {"left_prompt_seconds": 2.0, "right_prompt_seconds": 2.0, "total_seconds": len(stitched) / sr},
        "edit_mode": "ilvr_light",
        "ilvr": {"lambda_max": 0.08, "lambda_min": 0.01, "beta": 1.5, "pull_until_t": 0.5},
        "qa": {"A_phrase": audio_stats(a_seg, sr), "B_phrase": audio_stats(b_seg, sr), "stitched_vocal": audio_stats(stitched, sr)},
    }
    write_json(cand / "metadata.json", meta)
    write_json(cand / "beat_grid.json", {"gap_seconds": 0.0, "transition_seconds": len(stitched) / sr})
    return cand


def generate_dataset_bridge(a_id: str | None, b_id: str | None) -> tuple[str | None, str | None, str]:
    if not a_id or not b_id:
        return None, None, "Choose A and B from the dataset first."
    catalog = _catalog()
    a = catalog.get(a_id)
    b = catalog.get(b_id)
    if not a or not b:
        return None, None, "Missing selected songs."
    if not a.get("in_dataset") or not b.get("in_dataset"):
        return None, None, "Both songs must be marked in_dataset."
    if a.get("a_end") is None:
        return None, None, f"{a_id} has no A end marker."
    if b.get("b_start") is None:
        return None, None, f"{b_id} has no B start marker."
    session = ensure_dir(ROOT / "outputs" / "sessions" / f"dataset_{a_id}_to_{b_id}_{time.strftime('%Y%m%d_%H%M%S')}")
    _install_cached_song(session, "A", a_id)
    _install_cached_song(session, "B", b_id)
    cand = _make_manual_candidate(session, a_id, b_id, float(a["a_end"]), float(b["b_start"]))
    sample = ensure_dir(cand / "sample_ilvr_prompt2")
    meta = generate_anyaccomp(
        cand / "stitched_vocal.wav",
        sample,
        seed=0,
        device="cuda",
        n_timesteps=50,
        cfg=3.0,
        fallback_on_error=False,
        edit_modes=["ilvr"],
        ilvr_lambda_max=0.08,
        ilvr_lambda_min=0.01,
        ilvr_beta=1.5,
        ilvr_pull_until_t=0.5,
        left_prompt_seconds=2.0,
        right_prompt_seconds=2.0,
    )
    mix_pair(cand / "stitched_vocal.wav", sample / "accompaniment.wav", sample)
    out = ensure_dir(session / "final_dataset_bridge")
    shutil.copy2(sample / "mixed.wav", out / "mixed_transition.wav")
    shutil.copy2(sample / "mixed_preview.mp3", out / "mixed_transition.mp3")
    shutil.copy2(sample / "accompaniment.wav", out / "accompaniment.wav")
    export_mp3(out / "accompaniment.wav", out / "accompaniment.mp3")
    write_json(out / "summary.json", {"session": str(session), "candidate": str(cand), "sample": str(sample), "generation": meta})
    return str(out / "mixed_transition.mp3"), str(session), f"Generated {out / 'mixed_transition.mp3'}"


def main() -> None:
    try:
        import gradio as gr
    except Exception as exc:
        raise SystemExit(f"Install gradio to run the web demo: {exc}")

    ensure_dir(DATA_ROOT)
    css = """
    #song-player { min-height: 150px; }
    #song-player .wrap, #song-player .audio-container { min-height: 120px; }
    #catalog-table { max-height: 320px; overflow: auto; }
    .marker-row input { font-variant-numeric: tabular-nums; }
    """
    read_current_time_js = """
    (x) => {
      function findAudio(root) {
        if (!root) return null;
        const stack = [root];
        while (stack.length) {
          const node = stack.pop();
          if (!node) continue;
          if (node.tagName && node.tagName.toLowerCase() === 'audio') return node;
          if (node.shadowRoot) stack.push(node.shadowRoot);
          if (node.children) {
            for (const child of node.children) stack.push(child);
          }
        }
        return null;
      }
      const root = document.querySelector('#song-player') || document.body;
      const audio = findAudio(root) || findAudio(document.body);
      if (!audio) return 0;
      return Number((audio.currentTime || 0).toFixed(3));
    }
    """
    with gr.Blocks(title="VocalBridge Dataset Builder") as demo:
        gr.Markdown("# VocalBridge Dataset Builder")
        gr.Markdown("Convert Downloads videos to MP3, mark B-start/A-end points, toggle dataset membership, then generate a default light-ILVR bridge from any two dataset songs.")
        status = gr.Textbox(label="Status", lines=4)
        with gr.Row():
            scan = gr.Button("Scan Downloads / Convert MP4 to MP3", variant="primary")
            refresh = gr.Button("Refresh catalog")
        table = gr.Dataframe(
            headers=["id", "title", "in_dataset", "B start", "A end", "duration", "audio_path"],
            value=_table(),
            interactive=False,
            wrap=True,
            label="Catalog",
            elem_id="catalog-table",
        )
        with gr.Row():
            song = gr.Dropdown(label="Selected song", choices=_choices(False))
            load = gr.Button("Load selected")
        player = gr.Audio(label="Song audio", type="filepath", elem_id="song-player")
        with gr.Row(elem_classes=["marker-row"]):
            current_time = gr.Number(label="Current position seconds", precision=3, step=0.001, interactive=False)
            get_time = gr.Button("Read current time")
            set_b = gr.Button("Set current as B start")
            set_a = gr.Button("Set current as A end")
        with gr.Row(elem_classes=["marker-row"]):
            b_start = gr.Number(label="B start seconds", precision=3, step=0.001)
            a_end = gr.Number(label="A end seconds", precision=3, step=0.001)
            in_dataset = gr.Checkbox(label="In dataset")
        with gr.Row():
            save = gr.Button("Save / relabel")
            clear = gr.Button("Clear markers")
            toggle = gr.Button("Toggle dataset")
        with gr.Row():
            a_choice = gr.Dropdown(label="Song A (uses A end)", choices=_choices(True))
            b_choice = gr.Dropdown(label="Song B (uses B start)", choices=_choices(True))
        generate = gr.Button("Generate default light-ILVR bridge", variant="primary")
        output_audio = gr.Audio(label="Mixed transition", type="filepath")
        output_session = gr.Textbox(label="Output session")

        def _refresh():
            all_choices = _choices(False)
            dataset_choices = _choices(True)
            return (
                _table(),
                gr.update(choices=all_choices),
                gr.update(choices=dataset_choices),
                gr.update(choices=dataset_choices),
                "Catalog refreshed.",
            )

        def _scan_ui():
            rows, all_choices, dataset_choices, msg = scan_and_convert_downloads()
            return (
                rows,
                gr.update(choices=all_choices),
                gr.update(choices=dataset_choices),
                gr.update(choices=dataset_choices),
                msg,
            )

        def _save_ui(song_id, b_value, a_value, enabled):
            rows, dataset_choices, msg = save_markers(song_id, b_value, a_value, enabled)
            return rows, gr.update(choices=dataset_choices), gr.update(choices=dataset_choices), msg

        def _clear_ui(song_id):
            rows, dataset_choices, b_value, a_value, msg = clear_markers(song_id)
            return rows, gr.update(choices=dataset_choices), gr.update(choices=dataset_choices), b_value, a_value, msg

        def _toggle_ui(song_id):
            rows, dataset_choices, enabled, msg = toggle_dataset(song_id)
            return rows, gr.update(choices=dataset_choices), gr.update(choices=dataset_choices), enabled, msg

        def _identity_number(value):
            return value

        scan.click(_scan_ui, outputs=[table, song, a_choice, b_choice, status])
        refresh.click(_refresh, outputs=[table, song, a_choice, b_choice, status])
        load.click(load_song, inputs=[song], outputs=[player, b_start, a_end, in_dataset, status])
        get_time.click(_identity_number, inputs=current_time, outputs=current_time, js=read_current_time_js)
        set_b.click(_identity_number, inputs=b_start, outputs=b_start, js=read_current_time_js).then(
            _identity_number, inputs=b_start, outputs=current_time
        )
        set_a.click(_identity_number, inputs=a_end, outputs=a_end, js=read_current_time_js).then(
            _identity_number, inputs=a_end, outputs=current_time
        )
        save.click(_save_ui, inputs=[song, b_start, a_end, in_dataset], outputs=[table, a_choice, b_choice, status])
        clear.click(_clear_ui, inputs=[song], outputs=[table, a_choice, b_choice, b_start, a_end, status])
        toggle.click(_toggle_ui, inputs=[song], outputs=[table, a_choice, b_choice, in_dataset, status])
        generate.click(generate_dataset_bridge, inputs=[a_choice, b_choice], outputs=[output_audio, output_session, status])
    demo.launch(server_name="127.0.0.1", server_port=_free_port(), css=css)


if __name__ == "__main__":
    main()
