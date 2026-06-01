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
    p.add_argument("--edit-modes", nargs="+", default=["none"], choices=["none", "sdedit", "repaint", "hybrid", "ilvr", "freedom", "energy_guided", "ilvr_freedom"])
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
    p.add_argument("--cfg-schedule", default="constant", choices=["constant", "linear_up", "linear_down", "cosine_down", "two_stage"])
    p.add_argument("--cfg-min", type=float, default=None)
    p.add_argument("--cfg-max", type=float, default=None)
    p.add_argument("--freedom-scale", type=float, default=0.02)
    p.add_argument("--freedom-normalize-guidance", action="store_true")
    p.add_argument("--freedom-eta", type=float, default=0.10)
    p.add_argument("--freedom-eta-min", type=float, default=0.0)
    p.add_argument("--freedom-eta-schedule", default="constant", choices=["constant", "linear_down", "cosine_down"])
    p.add_argument("--freedom-guidance-max-ratio", type=float, default=0.0)
    p.add_argument("--freedom-energy-weight", type=float, default=1.0)
    p.add_argument("--freedom-lowband-energy-weight", type=float, default=0.0)
    p.add_argument("--freedom-playback-edge-weight", type=float, default=0.0)
    p.add_argument("--freedom-playback-edge-alpha", type=float, default=2.0)
    p.add_argument("--freedom-edge-weight", type=float, default=0.5)
    p.add_argument("--freedom-beat-weight", type=float, default=0.0)
    p.add_argument("--freedom-lowband-onset-weight", type=float, default=0.0)
    p.add_argument("--freedom-lowband-bins", type=int, default=32)
    p.add_argument("--freedom-lowband-onset-factor", type=int, default=4)
    p.add_argument("--freedom-accent-weight", type=float, default=0.0)
    p.add_argument("--freedom-accent-quantile", type=float, default=0.80)
    p.add_argument("--freedom-accent-non-target-weight", type=float, default=0.05)
    p.add_argument("--freedom-rhythm-weight", type=float, default=0.0)
    p.add_argument("--freedom-target-space", default="xt", choices=["xt", "x_hat"])
    p.add_argument("--freedom-rhythm-loss", default="mse", choices=["mse", "event"])
    p.add_argument("--freedom-rhythm-non-target-weight", type=float, default=0.05)
    p.add_argument("--freedom-rhythm-bpm", type=float, default=120.0)
    p.add_argument("--freedom-rhythm-bar-offset-seconds", type=float, default=0.0)
    p.add_argument("--freedom-rhythm-pattern", default="0,1,2,3")
    p.add_argument("--freedom-rhythm-width-frames", type=float, default=1.5)
    p.add_argument("--freedom-anti-silence-weight", type=float, default=0.1)
    p.add_argument("--freedom-until-t", type=float, default=0.65)
    p.add_argument("--freedom-lowband-grad-only", action="store_true")
    p.add_argument("--freedom-target-stems", nargs="+", default=None, choices=["drums", "bass", "other"])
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
        cfg_schedule=args.cfg_schedule,
        cfg_min=args.cfg_min,
        cfg_max=args.cfg_max,
        freedom_scale=args.freedom_scale,
        freedom_normalize_guidance=args.freedom_normalize_guidance,
        freedom_eta=args.freedom_eta,
        freedom_eta_min=args.freedom_eta_min,
        freedom_eta_schedule=args.freedom_eta_schedule,
        freedom_guidance_max_ratio=args.freedom_guidance_max_ratio,
        freedom_energy_weight=args.freedom_energy_weight,
        freedom_lowband_energy_weight=args.freedom_lowband_energy_weight,
        freedom_playback_edge_weight=args.freedom_playback_edge_weight,
        freedom_playback_edge_alpha=args.freedom_playback_edge_alpha,
        freedom_edge_weight=args.freedom_edge_weight,
        freedom_beat_weight=args.freedom_beat_weight,
        freedom_lowband_onset_weight=args.freedom_lowband_onset_weight,
        freedom_lowband_bins=args.freedom_lowband_bins,
        freedom_lowband_onset_factor=args.freedom_lowband_onset_factor,
        freedom_accent_weight=args.freedom_accent_weight,
        freedom_accent_quantile=args.freedom_accent_quantile,
        freedom_accent_non_target_weight=args.freedom_accent_non_target_weight,
        freedom_rhythm_weight=args.freedom_rhythm_weight,
        freedom_target_space=args.freedom_target_space,
        freedom_rhythm_loss=args.freedom_rhythm_loss,
        freedom_rhythm_non_target_weight=args.freedom_rhythm_non_target_weight,
        freedom_rhythm_bpm=args.freedom_rhythm_bpm,
        freedom_rhythm_bar_offset_seconds=args.freedom_rhythm_bar_offset_seconds,
        freedom_rhythm_pattern=args.freedom_rhythm_pattern,
        freedom_rhythm_width_frames=args.freedom_rhythm_width_frames,
        freedom_anti_silence_weight=args.freedom_anti_silence_weight,
        freedom_until_t=args.freedom_until_t,
        freedom_lowband_grad_only=args.freedom_lowband_grad_only,
        freedom_target_stems=args.freedom_target_stems,
        left_prompt_seconds=args.left_prompt_seconds,
        right_prompt_seconds=args.right_prompt_seconds,
    )


if __name__ == "__main__":
    main()
