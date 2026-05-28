from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from vocalbridge.vocal_cut_selector import select_session_vocal_cutpoints


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--config", default="configs/default.yaml")
    args = p.parse_args()
    select_session_vocal_cutpoints(args.session)


if __name__ == "__main__":
    main()
