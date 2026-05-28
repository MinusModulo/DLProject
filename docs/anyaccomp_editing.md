# AnyAccomp Editing Modes

This document describes the local VocalBridge wrapper around AnyAccomp sampling.
The third-party AnyAccomp source and pretrained weights are not modified.

## Goal

For a stitched vocal bridge, generate accompaniment that:

- follows the stitched vocal guide;
- preserves original-song style near the left and right edges;
- leaves the center bridge freer for AnyAccomp to generate a smoother transition;
- can be crossfaded back into the original Song A and Song B mixes.

The implementation lives in:

```text
vocalbridge/anyaccomp_edit.py
vocalbridge/anyaccomp_backend.py
vocalbridge/candidate_generation.py
scripts/06_generate_accompaniment.py
```

## AnyAccomp Flow Direction

AnyAccomp flow matching samples from noise to accompaniment features:

```text
t = 0: noise
t = 1: accompaniment mel/features
```

The local edit modes keep that direction. Vanilla generation remains unchanged
unless edit options are explicitly passed.

## Edit Modes

### none

Default AnyAccomp behavior. If no prompt seconds are provided, this delegates to
the original AnyAccomp `reverse_diffusion` path.

If `--left-prompt-seconds` or `--right-prompt-seconds` is set, `none` uses
AnyAccomp native `prompt/right_prompt` conditioning but does not apply SDEdit,
RePaint, or ILVR.

### sdedit

Initializes the sampled middle region from a noised version of an instrumental
stem-based initialization:

```python
xt = (1 - (1 - sigma) * t_start) * noise + t_start * init_mel
```

Then integrates from `t_start` to `1.0`.

Larger `t_start` keeps the result closer to the initialization. Smaller
`t_start` gives the model more freedom.

### repaint

Legacy direct RePaint-style pull. This mode is kept only for comparison because
forcing full-resolution mel features toward the initialization can reduce
quality or produce overly copied/blank output.

### ilvr

Recommended mode. ILVR applies only a low-frequency temporal correction toward
the original instrumental initialization:

```python
xt = xt + lambda * (temporal_downup(yt) - temporal_downup(xt))
```

This preserves coarse energy and phrasing near the edges without forcing
fine-grained mel detail. The lambda curve is strongest at the left/right edges
and weakest in the center:

```text
edge:   higher original-song influence
center: lower original-song influence
```

Sampling-time decay is:

```python
lambda_step = (1 - t) ** beta
```

so the original-song influence is stronger early and fades as the flow sampler
approaches data time.

### hybrid

Combines SDEdit initialization with ILVR refinement. It does not use the direct
RePaint mask path.

## Prompt Handling

AnyAccomp already supports known left/right accompaniment mel prompts:

```text
prompt | generated middle | right_prompt
```

The wrapper now builds these from the left and right edges of `init_mel`, which
comes from separated instrumental stems:

```text
separation/A/{drums,bass,other}.wav
separation/B/{drums,bass,other}.wav
```

When prompt seconds are enabled:

1. `init_mel` is length-matched to the full vocal condition.
2. The left edge becomes `prompt`.
3. The right edge becomes `right_prompt`.
4. The middle region is generated or edited.
5. The full mel is reconstructed before vocoding:

```python
full_mel = torch.cat([left_prompt, generated_middle, right_prompt], dim=1)
```

Prompt tensors are saved under each sample:

```text
edit/left_prompt_mel.pt
edit/right_prompt_mel.pt
edit/init_mel_middle.pt
```

## Init Mel Normalization

The init audio is converted to the same normalized 24 kHz / 128-bin mel feature
space used by AnyAccomp:

```text
sample_rate = 24000
n_fft      = 1920
hop_size   = 480
win_size   = 1920
num_mels   = 128
fmin       = 0
fmax       = 12000
```

The wrapper applies AnyAccomp's preprocessing normalization:

```python
init_mel = (raw_log_mel - mel_mean) / sqrt(mel_var)
```

This normalization is important. Passing raw log-mel into the flow sampler can
make edit outputs collapse or sound blank.

## Command Examples

Vanilla AnyAccomp:

```bash
uv run python scripts/06_generate_accompaniment.py \
  --session outputs/sessions/<session_id> \
  --backend anyaccomp \
  --samples-per-vocal 1
```

Prompt-only ablation, no ILVR:

```bash
uv run python scripts/06_generate_accompaniment.py \
  --session outputs/sessions/<session_id> \
  --backend anyaccomp \
  --samples-per-vocal 1 \
  --edit-modes none \
  --left-prompt-seconds 2.0 \
  --right-prompt-seconds 2.0
```

Recommended ILVR light setting:

```bash
uv run python scripts/06_generate_accompaniment.py \
  --session outputs/sessions/<session_id> \
  --backend anyaccomp \
  --samples-per-vocal 1 \
  --edit-modes ilvr \
  --left-prompt-seconds 2.0 \
  --right-prompt-seconds 2.0 \
  --ilvr-lambda-max 0.08 \
  --ilvr-lambda-min 0.01 \
  --ilvr-alpha 2.0 \
  --ilvr-beta 1.5 \
  --ilvr-lowpass-factor 16 \
  --ilvr-pull-until-t 0.5
```

SDEdit sweep:

```bash
uv run python scripts/06_generate_accompaniment.py \
  --session outputs/sessions/<session_id> \
  --backend anyaccomp \
  --samples-per-vocal 1 \
  --edit-modes sdedit \
  --sdedit-t-starts 0.20 0.35 0.50
```

## Output Files

Each generated sample writes:

```text
candidates/cand_XXX/sample_YY/
  accompaniment.wav
  generation_config.json
  anyaccomp_log.txt
  edit/
    init_audio.wav
    init_mel.pt
    init_mel_middle.pt
    left_prompt_mel.pt
    right_prompt_mel.pt
    noise_ref.pt
    generated_middle_<mode>.pt
    generated_full_mel_<mode>.pt
    generated_audio_<mode>.wav
    final_full_song_<mode>.wav
    ilvr_lambda_curve.npy
    ilvr_lambda_curve.png
    ilvr_temporal_decay.npy
    ilvr_temporal_decay.png
    edit_summary.json
```

Direct RePaint mode additionally writes:

```text
mask_curve.npy
mask_curve.png
temporal_decay_curve.npy
temporal_decay_curve.png
```

ILVR and hybrid do not use the direct RePaint mask.

## Recent Ablation

The latest manual ablation was run on:

```text
outputs/sessions/glow_xzyh_beatgrid_cut_demo/candidates/cand_manual_endA_startB
```

Settings:

```text
seed = 7
n_timesteps = 50
cfg = 3.0
left_prompt_seconds = 2.0
right_prompt_seconds = 2.0
```

Compared variants:

```text
none + prompt
ilvr_light + prompt
```

The generated summary is local output and is not tracked by Git:

```text
outputs/sessions/glow_xzyh_beatgrid_cut_demo/ablation_prompt_ilvr_vs_none/summary.json
```

Observed QA:

```text
none + prompt:
  generated RMS: 0.1581
  clipping: 0.0

ilvr_light + prompt:
  generated RMS: 0.1347
  clipping: 0.0
```

Both variants use identical left/right prompts, so edge mel distance is the same
at the prompt regions. The listening comparison should focus on the generated
middle section and the full-song crossfade.

## Practical Notes

- Use `ilvr_light + prompt` as the current default experiment for listening.
- If the center sounds too copied from the original stems, lower
  `--ilvr-lambda-max`, lower `--ilvr-lambda-min`, or reduce
  `--ilvr-pull-until-t`.
- If the edges do not connect well, increase `--left-prompt-seconds` and
  `--right-prompt-seconds` to 3-4 seconds.
- If the output becomes too quiet or weak, compare against prompt-only `none`
  with the same seed before changing ILVR parameters.
- Do not use full mix as init audio in this implementation; it uses separated
  instrumental stems only to reduce ghost-vocal risk.

## Verification

Syntax check:

```bash
uv run python -m py_compile \
  vocalbridge/anyaccomp_edit.py \
  vocalbridge/anyaccomp_backend.py \
  vocalbridge/candidate_generation.py \
  scripts/06_generate_accompaniment.py
```

Minimal tensor smoke:

```bash
uv run python - <<'PY'
import torch
from vocalbridge.anyaccomp_edit import split_edge_prompts, reverse_diffusion_edit

class Dummy:
    sigma = 1e-5
    def vocal_mel_proj(self, x):
        return x
    def diff_estimator(self, xt_input, t, xt_mask, cond):
        return torch.zeros_like(xt_input)
    def reverse_diffusion(self, **kwargs):
        target = kwargs["vocal_mel"].shape[1]
        left = kwargs["prompt"].shape[1] if kwargs.get("prompt") is not None else 0
        right = kwargs["right_prompt"].shape[1] if kwargs.get("right_prompt") is not None else 0
        return torch.zeros(1, target - left - right, 128)

init = torch.randn(1, 100, 128)
prompt, middle, right_prompt, meta = split_edge_prompts(init, 100, 10, 10)
out = reverse_diffusion_edit(
    Dummy(),
    vocal_mel=torch.randn(1, 100, 128),
    prompt=prompt,
    right_prompt=right_prompt,
    init_mel=middle,
    edit_mode="none",
    return_full_mel=True,
)
assert out.shape == (1, 100, 128)
print(meta)
PY
```
