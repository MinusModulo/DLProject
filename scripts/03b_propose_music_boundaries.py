from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from vocalbridge.music_boundary import propose_session_music_boundaries


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--max-candidates", type=int, default=20)
    args = p.parse_args()
    propose_session_music_boundaries(args.session, max_candidates=args.max_candidates)


if __name__ == "__main__":
    main()
