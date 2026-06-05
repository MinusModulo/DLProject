from __future__ import annotations

import argparse
import time
from pathlib import Path

import _bootstrap  # noqa: F401
from vocalbridge.pipeline import run_pipeline


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--song-a", default=str(Path.home() / "Downloads" / "dd.mp3"))
    p.add_argument("--song-b", default=str(Path.home() / "Downloads" / "md.mp3"))
    p.add_argument("--session", default="")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--backend", default="anyaccomp", choices=["anyaccomp"])
    p.add_argument("--samples-per-vocal", type=int, default=4)
    p.add_argument("--cut-selector", default=None, choices=["beat", "structure"])
    p.add_argument("--transition-score", default=None, choices=["compatibility", "energy_flow", "low_to_high", "low_to_low", "balanced"])
    p.add_argument("--gap-beats", type=int, default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--context-window-seconds", type=float, default=None)
    p.add_argument("--structure-model", default=None)
    p.add_argument("--structure-cache", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--separation-model", default=None)
    args = p.parse_args()
    session = args.session or f"outputs/sessions/demo_{time.strftime('%Y%m%d_%H%M%S')}"
    best = run_pipeline(
        args.song_a,
        args.song_b,
        session,
        samples_per_vocal=args.samples_per_vocal,
        backend=args.backend,
        config_path=args.config,
        cut_selector=args.cut_selector,
        transition_score=args.transition_score,
        gap_beats=args.gap_beats,
        top_k=args.top_k,
        context_window_seconds=args.context_window_seconds,
        structure_model=args.structure_model,
        structure_cache=args.structure_cache,
        device=args.device,
        separation_model=args.separation_model,
    )
    print(f"session: {session}")
    print(f"best: {best}")


if __name__ == "__main__":
    main()
