from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from vocalbridge.candidate_generation import generate_accompaniments_with_options


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--backend", default="anyaccomp", choices=["anyaccomp", "jasco", "fallback"])
    p.add_argument("--samples-per-vocal", type=int, default=4)
    p.add_argument("--jasco-model", default="facebook/jasco-chords-drums-melody-400M")
    p.add_argument("--anyaccomp-root", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--n-timesteps", type=int, default=50)
    p.add_argument("--cfg-scale", type=float, default=3.0)
    p.add_argument("--no-fallback", action="store_true")
    args = p.parse_args()
    generate_accompaniments_with_options(
        args.session,
        backend=("anyaccomp" if args.backend == "fallback" else args.backend),
        samples_per_vocal=args.samples_per_vocal,
        anyaccomp_root=args.anyaccomp_root,
        device=args.device,
        n_timesteps=args.n_timesteps,
        cfg=args.cfg_scale,
        fallback_on_error=not args.no_fallback,
    )


if __name__ == "__main__":
    main()
