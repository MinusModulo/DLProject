from __future__ import annotations

import shutil
import time
from pathlib import Path

from .audio_io import convert_audio, ensure_dir, export_mp3, read_audio, write_audio, write_json
from .beat_grid import beat_grid_qa, extract_beat_grid
from .candidate_generation import generate_accompaniments
from .melody import extract_melody, melody_qa
from .music_boundary import propose_session_music_boundaries
from .mix_master import mix_candidates
from .pairwise_cut_scorer import score_cut_pairs
from .ranker import rank_candidates
from .separation import separate_song, separation_qa
from .vocal_cleanup import cleaned_vocal_path, cleanup_session_vocals
from .vocal_cut_selector import select_session_vocal_cutpoints
from .vocal_stitch import stitch_vocals


def prepare_inputs(song_a: str | Path, song_b: str | Path, session_dir: str | Path, sr: int = 44100) -> None:
    inp = ensure_dir(Path(session_dir) / "input")
    convert_audio(song_a, inp / "A_original.wav", sr)
    convert_audio(song_b, inp / "B_original.wav", sr)
    for song in ("A", "B"):
        audio, got_sr = read_audio(inp / f"{song}_original.wav", target_sr=sr)
        write_audio(inp / f"{song}_normalized.wav", audio, got_sr)


def run_pipeline(song_a: str | Path, song_b: str | Path, session_dir: str | Path, samples_per_vocal: int = 4, backend: str = "anyaccomp") -> dict:
    session_dir = ensure_dir(session_dir)
    write_json(session_dir / "run_metadata.json", {"started_at": time.time(), "song_a": str(song_a), "song_b": str(song_b)})
    prepare_inputs(song_a, song_b, session_dir)
    for song in ("A", "B"):
        separate_song(session_dir / "input" / f"{song}_normalized.wav", session_dir / "separation" / song)
    separation_qa(session_dir)
    cleanup_session_vocals(session_dir)
    for song in ("A", "B"):
        extract_melody(cleaned_vocal_path(session_dir, song), song, session_dir)
    melody_qa(session_dir)
    beat_summaries = [extract_beat_grid(session_dir, song) for song in ("A", "B")]
    beat_grid_qa(session_dir, beat_summaries)
    propose_session_music_boundaries(session_dir)
    select_session_vocal_cutpoints(session_dir)
    score_cut_pairs(session_dir)
    stitch_vocals(session_dir)
    generate_accompaniments(session_dir, backend=backend, samples_per_vocal=samples_per_vocal)
    mix_candidates(session_dir)
    best = rank_candidates(session_dir)
    export_final(session_dir)
    return best


def export_final(session_dir: str | Path) -> dict:
    session_dir = Path(session_dir)
    final = ensure_dir(session_dir / "final")
    best = (session_dir / "ranking" / "best_candidate.json")
    import json

    payload = json.loads(best.read_text(encoding="utf-8")) if best.exists() else {}
    mixed = Path(payload.get("best_candidate_path", ""))
    if not mixed.is_absolute():
        mixed = session_dir / mixed
    if mixed.exists():
        shutil.copy2(mixed, final / "final.wav")
        mp3 = mixed.parent / "mixed_preview.mp3"
        if mp3.exists():
            shutil.copy2(mp3, final / "final.mp3")
        else:
            export_mp3(mixed, final / "final.mp3")
        cand = mixed.parent.parent
        for src, dst in [("A_phrase.wav", "A_phrase.wav"), ("B_phrase.wav", "B_phrase.wav"), ("stitched_vocal.wav", "stitched_vocal_only.wav")]:
            if (cand / src).exists():
                shutil.copy2(cand / src, final / dst)
        if (cand / "stitched_vocal.wav").exists():
            shutil.copy2(cand / "stitched_vocal.wav", final / "baseline_vocal_gap.wav")
        if (mixed.parent / "accompaniment.wav").exists():
            shutil.copy2(mixed.parent / "accompaniment.wav", final / "accompaniment_only.wav")
    write_json(final / "final_summary.json", payload)
    write_json(final / "final_qa.json", {"best": payload, "final_exists": (final / "final.wav").exists()})
    return payload
