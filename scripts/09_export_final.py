from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from vocalbridge.pipeline import export_final


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--config", default="configs/default.yaml")
    args = p.parse_args()
    print(export_final(args.session))


if __name__ == "__main__":
    main()
