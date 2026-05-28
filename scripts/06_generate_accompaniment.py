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
    p.add_argument("--edit-modes", nargs="+", default=["none"], choices=["none", "sdedit", "repaint", "hybrid", "ilvr"])
    p.add_argument("--sdedit-t-starts", nargs="+", type=float, default=[0.35, 0.50, 0.65])
    p.add_argument("--repaint-m-min", type=float, default=0.15)
    p.add_argument("--repaint-alpha", type=float, default=1.0)
    p.add_argument("--apply-pull-until-ratio", type=float, default=0.7)
    p.add_argument("--repaint-decay-rate", type=float, default=4.0)
    p.add_argument("--ilvr-lambda-max", type=float, default=0.15)
    p.add_argument("--ilvr-lambda-min", type=float, default=0.02)
    p.add_argument("--ilvr-alpha", type=float, default=2.0)
    p.add_argument("--ilvr-beta", type=float, default=1.0)
    p.add_argument("--ilvr-lowpass-factor", type=int, default=16)
    p.add_argument("--ilvr-pull-until-t", type=float, default=0.7)
    p.add_argument("--left-prompt-seconds", type=float, default=0.0)
    p.add_argument("--right-prompt-seconds", type=float, default=0.0)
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
        edit_modes=args.edit_modes,
        sdedit_t_starts=args.sdedit_t_starts,
        repaint_m_min=args.repaint_m_min,
        repaint_alpha=args.repaint_alpha,
        apply_pull_until_ratio=args.apply_pull_until_ratio,
        repaint_decay_rate=args.repaint_decay_rate,
        ilvr_lambda_max=args.ilvr_lambda_max,
        ilvr_lambda_min=args.ilvr_lambda_min,
        ilvr_alpha=args.ilvr_alpha,
        ilvr_beta=args.ilvr_beta,
        ilvr_lowpass_factor=args.ilvr_lowpass_factor,
        ilvr_pull_until_t=args.ilvr_pull_until_t,
        left_prompt_seconds=args.left_prompt_seconds,
        right_prompt_seconds=args.right_prompt_seconds,
    )


if __name__ == "__main__":
    main()
