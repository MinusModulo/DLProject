from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from vocalbridge.structure_cut_selector import select_session_structure_cutpoints
from vocalbridge.vocal_cut_selector import select_session_vocal_cutpoints


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--selector", default="beat", choices=["beat", "structure"])
    p.add_argument("--structure-model", default="harmonix-all")
    p.add_argument("--structure-cache", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--max-candidates", type=int, default=64)
    args = p.parse_args()
    if args.selector == "structure":
        select_session_structure_cutpoints(
            args.session,
            model_name=args.structure_model,
            cache_dir=args.structure_cache,
            device=args.device,
            max_candidates=args.max_candidates,
        )
    else:
        select_session_vocal_cutpoints(args.session)


if __name__ == "__main__":
    main()
