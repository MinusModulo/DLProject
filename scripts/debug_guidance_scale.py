from __future__ import annotations

import argparse
import contextlib
import random
import sys
from pathlib import Path

import numpy as np
import torch

import _bootstrap  # noqa: F401
from vocalbridge.anyaccomp_backend import _anyaccomp_root, _ensure_anyaccomp_import, _ensure_pretrained_layout, _pushd
from vocalbridge.anyaccomp_edit import (
    _predict_flow,
    _xt_input,
    build_init_accompaniment_audio,
    freedom_energy_loss,
    freedom_guidance_scale_curve,
    audio_to_anyaccomp_mel,
    split_edge_prompts,
)
from vocalbridge.audio_io import ensure_dir, write_json


def _load_pipeline(root: Path, device: str):
    _ensure_anyaccomp_import(root)
    _ensure_pretrained_layout(root)
    from anyaccomp.inference_utils import Sing2SongInferencePipeline

    with _pushd(root):
        pipeline = Sing2SongInferencePipeline(
            "./pretrained/flow_matching",
            "./config/flow_matching.json",
            "./pretrained/vocoder",
            "./config/vocoder.json",
            device=device,
        )
        pipeline.sample_rate = 24000
    return pipeline


def _norm(x: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(x.detach().float()).cpu())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", default="outputs/sessions/jishou_jounetsu_blank_sweep_20260531_224858/candidates/cand_gap_0p00s")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--anyaccomp-root", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-timesteps", type=int, default=50)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--cfg", type=float, default=3.0)
    p.add_argument("--left-prompt-seconds", type=float, default=2.0)
    p.add_argument("--right-prompt-seconds", type=float, default=2.0)
    p.add_argument("--target-space", default="x_hat", choices=["xt", "x_hat"])
    p.add_argument("--freedom-scale", type=float, default=0.012)
    p.add_argument("--accent-weight", type=float, default=1.5)
    p.add_argument("--rhythm-weight", type=float, default=0.0)
    p.add_argument("--rhythm-loss", default="event", choices=["mse", "event"])
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    candidate = Path(args.candidate)
    sample_dir = ensure_dir(candidate / "sample_guidance_debug")
    out_dir = ensure_dir(args.out_dir or sample_dir / "guidance_debug")
    root = _anyaccomp_root(args.anyaccomp_root)
    pipeline = _load_pipeline(root, args.device)

    import librosa

    vocal_audio, _ = librosa.load(str(candidate / "stitched_vocal.wav"), sr=24000, mono=True)
    vocal_tensor = torch.tensor(vocal_audio, dtype=torch.float32).unsqueeze(0).to(args.device)
    with torch.no_grad():
        vocal_mel = pipeline.encode_vocal(vocal_tensor)

    init_path, _ = build_init_accompaniment_audio(candidate, candidate.parent.parent, sample_dir / "edit" / "init_audio.wav")
    init_mel, _ = audio_to_anyaccomp_mel(init_path, pipeline, return_metadata=True)
    hop_size = int(pipeline.cfg.preprocess.hop_size)
    sample_rate = int(pipeline.cfg.preprocess.sample_rate)
    left_frames = int(round(args.left_prompt_seconds * sample_rate / hop_size))
    right_frames = int(round(args.right_prompt_seconds * sample_rate / hop_size))
    prompt, init_middle, right_prompt, _ = split_edge_prompts(init_mel, int(vocal_mel.shape[1]), left_frames, right_frames)

    cond = pipeline.model.vocal_mel_proj(vocal_mel)
    prompt_len = prompt.shape[1] if prompt is not None else 0
    right_prompt_len = right_prompt.shape[1] if right_prompt is not None else 0
    middle_len = int(vocal_mel.shape[1]) - prompt_len - right_prompt_len
    x_mask = torch.ones(cond.shape[0], middle_len, device=cond.device)
    prompt_mask = torch.ones(cond.shape[0], prompt_len, device=cond.device) if prompt is not None else None
    right_prompt_mask = torch.ones(cond.shape[0], right_prompt_len, device=cond.device) if right_prompt is not None else None
    if prompt is not None and right_prompt is not None:
        xt_mask = torch.cat([prompt_mask, x_mask, right_prompt_mask], dim=1)
    elif prompt is not None:
        xt_mask = torch.cat([prompt_mask, x_mask], dim=1)
    elif right_prompt is not None:
        xt_mask = torch.cat([x_mask, right_prompt_mask], dim=1)
    else:
        xt_mask = x_mask

    init_middle = init_middle.to(device=cond.device, dtype=cond.dtype)
    xt = torch.randn_like(init_middle)
    sigma = float(getattr(pipeline.model, "sigma", 1e-5))
    h = 1.0 / max(1, args.n_timesteps)
    freedom_curve = freedom_guidance_scale_curve(args.n_timesteps, cond.device, cond.dtype, scale=args.freedom_scale, until_t=0.55)
    rows = []
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if args.device.startswith("cuda") else contextlib.nullcontext()

    for i in range(min(args.steps, args.n_timesteps)):
        t_scalar = (i + 0.5) * h
        t = t_scalar * torch.ones(init_middle.shape[0], dtype=cond.dtype, device=cond.device)
        with amp_ctx:
            with torch.no_grad():
                flow = _predict_flow(
                    pipeline.model,
                    _xt_input(xt, prompt, right_prompt),
                    t,
                    xt_mask,
                    cond,
                    prompt_len,
                    middle_len,
                    args.cfg,
                    0.75,
                )
        flow_delta = flow * h

        with torch.enable_grad():
            x_for_grad = xt.detach().requires_grad_(True)
            with amp_ctx:
                if args.target_space == "x_hat":
                    flow_for_grad = _predict_flow(
                        pipeline.model,
                        _xt_input(x_for_grad, prompt, right_prompt),
                        t,
                        xt_mask,
                        cond,
                        prompt_len,
                        middle_len,
                        args.cfg,
                        0.75,
                    )
                    a_t = 1.0 - (1.0 - sigma) * t_scalar
                    loss_target = (1.0 - sigma) * x_for_grad + a_t * flow_for_grad
                else:
                    loss_target = x_for_grad
                loss, parts = freedom_energy_loss(
                    loss_target,
                    init_middle,
                    energy_weight=0.05,
                    edge_weight=0.03,
                    accent_weight=args.accent_weight,
                    accent_quantile=0.80,
                    accent_non_target_weight=0.05,
                    rhythm_weight=args.rhythm_weight,
                    rhythm_loss=args.rhythm_loss,
                    rhythm_non_target_weight=0.05,
                    rhythm_bpm=58.7269,
                    rhythm_pattern="0,1,2,3",
                    anti_silence_weight=0.1,
                    lowband_bins=32,
                    lowband_onset_factor=2,
                )
            grad = torch.autograd.grad(loss, x_for_grad, retain_graph=False, create_graph=False)[0]
        guidance_delta = freedom_curve[i] * grad
        row = {
            "step": i,
            "t": float(t_scalar),
            "loss": float(loss.detach().float().cpu()),
            "freedom_scale_step": float(freedom_curve[i].detach().float().cpu()),
            "xt_norm": _norm(xt),
            "flow_norm": _norm(flow),
            "flow_delta_norm": _norm(flow_delta),
            "grad_norm": _norm(grad),
            "guidance_delta_norm": _norm(guidance_delta),
            "guidance_to_flow_delta": _norm(guidance_delta) / max(_norm(flow_delta), 1e-12),
            "target_space": args.target_space,
            "parts": parts,
        }
        rows.append(row)
        xt = (xt - guidance_delta).detach()
        xt = (xt + flow_delta).detach()

    write_json(out_dir / "guidance_scale_debug.json", {"rows": rows, "args": vars(args)})
    for row in rows:
        print(
            f"step={row['step']:02d} t={row['t']:.3f} loss={row['loss']:.4f} "
            f"flow_delta={row['flow_delta_norm']:.4f} grad={row['grad_norm']:.4f} "
            f"guidance_delta={row['guidance_delta_norm']:.6f} ratio={row['guidance_to_flow_delta']:.6f}"
        )
    print(out_dir / "guidance_scale_debug.json")


if __name__ == "__main__":
    main()
