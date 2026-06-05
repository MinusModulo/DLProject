from __future__ import annotations

import shutil
import time
from pathlib import Path

from .audio_io import convert_audio, ensure_dir, export_mp3, load_config, read_audio, write_audio, write_json
from .beat_grid import beat_grid_qa, extract_beat_grid
from .candidate_generation import generate_accompaniments
from .melody import extract_melody, melody_qa
from .music_boundary import propose_session_music_boundaries
from .mix_master import mix_candidates
from .pairwise_cut_scorer import score_cut_pairs
from .ranker import rank_candidates
from .separation import separate_song, separation_qa
from .structure_cut_selector import select_session_structure_cutpoints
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


def run_pipeline(
    song_a: str | Path,
    song_b: str | Path,
    session_dir: str | Path,
    samples_per_vocal: int = 4,
    backend: str = "anyaccomp",
    config_path: str | Path = "configs/default.yaml",
    cut_selector: str | None = None,
    transition_score: str | None = None,
    gap_beats: int | None = None,
    top_k: int | None = None,
    context_window_seconds: float | None = None,
    structure_model: str | None = None,
    structure_cache: str | Path | None = None,
    device: str | None = None,
    separation_model: str | None = None,
) -> dict:
    session_dir = ensure_dir(session_dir)
    cfg = load_config(config_path)
    audio_cfg = cfg.get("audio", {})
    sep_cfg = cfg.get("separation", {})
    cut_cfg = cfg.get("cut_selection", {})
    score_cfg = cfg.get("transition_scoring", {})
    structure_cfg = cfg.get("structure", {})
    cut_selector = cut_selector or cut_cfg.get("selector", "beat")
    transition_score = transition_score or score_cfg.get("mode", "compatibility")
    gap_beats = gap_beats if gap_beats is not None else score_cfg.get("gap_beats")
    top_k = int(top_k if top_k is not None else score_cfg.get("top_k", cfg.get("session", {}).get("candidate_limit", 5)))
    context_window_seconds = float(context_window_seconds if context_window_seconds is not None else score_cfg.get("context_window_seconds", 4.0))
    structure_model = structure_model or structure_cfg.get("model", "harmonix-all")
    structure_cache = structure_cache or structure_cfg.get("cache_dir")
    separation_model = separation_model or sep_cfg.get("model", "mel_band_roformer_4stems_large")
    write_json(
        session_dir / "run_metadata.json",
        {
            "started_at": time.time(),
            "song_a": str(song_a),
            "song_b": str(song_b),
            "config_path": str(config_path),
            "cut_selector": cut_selector,
            "transition_score": transition_score,
            "gap_beats": gap_beats,
            "top_k": top_k,
            "separation_model": separation_model,
            "generation_backend": backend,
            "context_window_seconds": context_window_seconds,
        },
    )
    prepare_inputs(song_a, song_b, session_dir, sr=int(audio_cfg.get("sample_rate", 44100)))
    for song in ("A", "B"):
        separate_song(
            session_dir / "input" / f"{song}_normalized.wav",
            session_dir / "separation" / song,
            model=separation_model,
        )
    separation_qa(session_dir)
    cleanup_session_vocals(session_dir)
    for song in ("A", "B"):
        extract_melody(cleaned_vocal_path(session_dir, song), song, session_dir)
    melody_qa(session_dir)
    beat_summaries = [extract_beat_grid(session_dir, song) for song in ("A", "B")]
    beat_grid_qa(session_dir, beat_summaries)
    if cut_selector == "structure":
        select_session_structure_cutpoints(
            session_dir,
            model_name=structure_model,
            cache_dir=structure_cache,
            device=device,
            max_candidates=int(structure_cfg.get("max_candidates", 64)),
            min_phrase_seconds=float(structure_cfg.get("min_phrase_seconds", 4.0)),
            max_phrase_seconds=float(structure_cfg.get("max_phrase_seconds", 16.0)),
        )
    elif cut_selector == "beat":
        propose_session_music_boundaries(session_dir)
        select_session_vocal_cutpoints(session_dir)
    else:
        raise ValueError(f"Unknown cut_selector: {cut_selector}")
    score_cut_pairs(
        session_dir,
        top_k=top_k,
        mode=transition_score,
        gap_beats=gap_beats,
        context_window_seconds=context_window_seconds,
    )
    candidate_dirs = stitch_vocals(session_dir)
    if not candidate_dirs:
        raise RuntimeError(f"No stitched vocal candidates were produced for {session_dir}")
    sample_dirs = generate_accompaniments(
        session_dir,
        backend=backend,
        samples_per_vocal=samples_per_vocal,
        anyaccomp_root=cfg.get("generation", {}).get("anyaccomp_root"),
        device=device or cfg.get("generation", {}).get("anyaccomp_device", "cuda"),
        n_timesteps=int(cfg.get("generation", {}).get("anyaccomp_n_timesteps", 50)),
        cfg=float(cfg.get("generation", {}).get("anyaccomp_cfg", 3.0)),
        fallback_on_error=bool(cfg.get("generation", {}).get("anyaccomp_fallback_on_error", False)),
    )
    if not sample_dirs:
        raise RuntimeError(f"No accompaniment samples were produced for {session_dir}")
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
    best_candidate_path = payload.get("best_candidate_path")
    if not best_candidate_path:
        failure = {
            **payload,
            "status": "failed",
            "reason": payload.get("reason", "missing_best_candidate_path"),
        }
        write_json(final / "final_summary.json", failure)
        write_json(final / "final_qa.json", {"best": failure, "final_exists": False})
        raise RuntimeError(f"No ranked candidate is available for {session_dir}")
    mixed = Path(best_candidate_path)
    if not mixed.is_absolute():
        mixed = session_dir / mixed
    if not mixed.is_file():
        failure = {
            **payload,
            "status": "failed",
            "reason": "ranked_candidate_file_missing",
            "resolved_path": str(mixed),
        }
        write_json(final / "final_summary.json", failure)
        write_json(final / "final_qa.json", {"best": failure, "final_exists": False})
        raise RuntimeError(f"Ranked candidate file does not exist: {mixed}")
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
