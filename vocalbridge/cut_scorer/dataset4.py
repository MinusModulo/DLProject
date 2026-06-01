from __future__ import annotations

from pathlib import Path
from typing import Any

from ..audio_io import read_json, write_json


DATASET4_METADATA = {
    "bnght_to_cd": "outputs/sessions/dataset_bnght_to_cd_20260601_002124/candidates/cand_bnght_to_cd_manual/metadata.json",
    "cd_to_dh": "outputs/sessions/dataset_cd_to_dh_20260601_002243/candidates/cand_cd_to_dh_manual/metadata.json",
    "dh_to_glow": "outputs/sessions/dataset_dh_to_glow_20260601_002417/candidates/cand_dh_to_glow_manual/metadata.json",
    "glow_to_bnght": "outputs/sessions/dataset_glow_to_bnght_20260601_002524/candidates/cand_glow_to_bnght_manual/metadata.json",
}


def _side_payload(metadata_path: Path, side: str, song_id: str, cut_time: float) -> dict[str, Any]:
    session_dir = metadata_path.parents[2]
    return {
        "song_id": song_id,
        "role": "A_out" if side == "A" else "B_in",
        "time": float(cut_time),
        "quality": 1.0,
        "source_metadata": str(metadata_path),
        "session_dir": str(session_dir),
        "side": side,
        "vocal_path": str(session_dir / "cleanup" / side / "selected.wav"),
        "fullmix_path": str(session_dir / "input" / f"{side}_original.wav"),
        "label": "manual_dataset_cut",
    }


def build_dataset4_annotations(repo_root: str | Path, out_path: str | Path | None = None) -> dict[str, Any]:
    repo_root = Path(repo_root)
    labels: dict[tuple[str, str], dict[str, Any]] = {}
    source_files = {}
    for name, rel_path in DATASET4_METADATA.items():
        path = repo_root / rel_path
        meta = read_json(path, {})
        if not meta:
            raise FileNotFoundError(f"missing dataset metadata: {path}")
        source_files[name] = str(path)
        a_song = str(meta["A_song_id"])
        b_song = str(meta["B_song_id"])
        labels[(a_song, "A_out")] = _side_payload(path, "A", a_song, float(meta["A_phrase"]["end"]))
        labels[(b_song, "B_in")] = _side_payload(path, "B", b_song, float(meta["B_phrase"]["start"]))

    songs = []
    for song_id in sorted({song for song, _role in labels}):
        cuts = []
        for role in ("A_out", "B_in"):
            if (song_id, role) in labels:
                cuts.append(labels[(song_id, role)])
        songs.append({"song_id": song_id, "cuts": cuts})

    payload = {
        "version": 1,
        "description": "Four-song overfit check labels extracted from dataset builder metadata.",
        "source_files": source_files,
        "songs": songs,
    }
    if out_path is not None:
        write_json(out_path, payload)
    return payload
