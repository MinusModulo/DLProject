# Audio Bridge Method Research

Date: 2026-05-31

## Current Position

The project currently has one strong practical component:

```text
AnyAccomp left_prompt + middle generation + right_prompt
```

This is useful because the model was already trained to see known accompaniment context on the left and right while updating only the middle region. In practice, this is stronger and cleaner than our local ILVR/RePaint hacks.

The weak point is not only the sampler. The weak point is the task distribution:

```text
vocal medley bridge + hard style/tempo transition + OOD songs
```

AnyAccomp can struggle when the input song is outside its training distribution: unclear beat, unusual tempo, dense rhythm, sparse percussion, very fast phrasing, or stems with artifacts. A sampler-side trick cannot fully fix that.

## Summary Recommendation

For the project report, the best story is:

```text
Use AnyAccomp native left/right prompt as the primary bridge mechanism.
Use ILVR as a lightweight exploratory refinement, not the main contribution.
Propose a stronger future direction: diffusion/flow bridge-region inpainting with explicit left/right audio context.
```

If we want something more convincing than ILVR, the most promising directions are:

1. **Bridge-region audio inpainting / continuation**
2. **Schrodinger Bridge / conditional transport between A and B**
3. **Prompt-conditioned music foundation models for bridge generation**
4. **Beat/tempo-normalized bridge generation before AnyAccomp**
5. **Fine-tuning or LoRA on transition-specific examples**

## Method Comparison

| Method | Fit for this project | Engineering cost | Ablation value | Risk |
|---|---:|---:|---:|---:|
| AnyAccomp left/right prompt | High | Already working | High | Limited by AnyAccomp training distribution |
| ILVR low-frequency refinement | Medium-low | Done | Medium-low | Effect is subtle and hard to prove |
| SDEdit from stitched instrumental init | Medium | Done-ish | Medium | Can copy bad artifacts or over-constrain |
| RePaint full-res mel pull | Low | Done | Low | Quality drop / blankness risk |
| Audio inpainting model | High | Medium-high | High | Need compatible pretrained model |
| Schrodinger Bridge transition | High conceptually | High | High | Hard to implement well quickly |
| ACE-Step / MusicGen / Stable Audio continuation | Medium | Medium-high | Medium | Text/music models may ignore vocal guide |
| Fine-tune AnyAccomp | High | High | High | Dataset and GPU cost |

## 1. Native Left/Right Prompt Is Already the Best Baseline

AnyAccomp's prompt mechanism is not a text prompt. It is known accompaniment mel/features placed before and after the unknown middle:

```text
[left_prompt | generated_middle | right_prompt]
```

The model sees the full sequence but only updates the middle. This is exactly the kind of architecture we want for:

```text
A accompaniment context -> generated transition -> B accompaniment context
```

This should remain the main baseline and probably the main positive result.

Suggested ablations:

```text
0s prompt + 30s generated
2s + 26s + 2s
7s + 16s + 7s
9s + 12s + 9s
```

This is a clean ablation because the mechanism is native to the model and the variable is interpretable: how much context the bridge generator sees.

## 2. Why ILVR Is Not a Big Enough Main Method

ILVR-style refinement is attractive because it is simple:

```text
only pull low-frequency temporal structure toward init accompaniment
do not force full-resolution mel details
decay the pull over sampling time
```

That is better than direct RePaint-style replacement, but it is still a sampler-side heuristic. It does not teach the model a new transition skill. It can help preserve coarse energy or edge consistency, but it will not solve:

- wrong groove
- missing beat
- OOD tempo
- bad vocal/accompaniment lock
- stylistic mismatch between two songs
- source separation artifacts

Recommendation:

```text
Keep ILVR as an optional exploratory module.
Do not make ILVR the central claim.
Use it as "coarse temporal consistency regularization" if needed.
```

## 3. Stronger Direction: Bridge-Region Audio Inpainting

The best conceptual fit is audio inpainting:

```text
known A context + unknown middle + known B context
```

This directly matches the problem. Instead of generating a whole accompaniment from a vocal guide, the model should fill the missing center while respecting both sides.

Relevant literature direction:

- RePaint showed that diffusion models can do inpainting by repeatedly enforcing known regions during reverse diffusion: https://arxiv.org/abs/2201.09865
- AudioLDM 2 is a latent diffusion framework for general audio generation and has influenced later audio editing/inpainting systems: https://arxiv.org/abs/2308.05734
- Stable Audio Open describes latent diffusion transformer audio generation with timing/control signals, relevant as a stronger music continuation family: https://arxiv.org/abs/2407.14358

How it would fit this repo:

```text
Build a 30s accompaniment canvas:
  first 2-7s = original A instrumental prompt
  middle 16-26s = masked bridge
  last 2-7s = original B instrumental prompt

Condition additionally on:
  stitched vocal
  beat grid
  target tempo
  optional chord/chroma

Generate only the masked middle.
```

Why this is better than ILVR:

```text
The model is trained or designed for missing-region completion.
The known edge audio is a first-class condition, not a weak lowpass correction.
```

Downside:

```text
We need a pretrained music inpainting model or we need to fine-tune.
```

## 4. Stronger Direction: Schrodinger Bridge / Conditional Transport

Schrodinger Bridge methods model a stochastic path between two distributions or endpoints. For this project, the appealing story is:

```text
transport accompaniment style from A edge to B edge while following vocal condition
```

Relevant source:

- A2SB / Audio-to-Audio Schrodinger Bridge from NVIDIA: https://research.nvidia.com/labs/adlr/A2SB/

Why it is attractive:

```text
It is more principled than ILVR.
It naturally frames "transition from source audio to target audio".
It can be explained as learning a bridge process rather than forcing a sampler.
```

Why it is hard:

```text
Most SB systems are not drop-in music bridge generators.
We would need either:
  1. a pretrained audio-to-audio SB model usable for music, or
  2. training/fine-tuning data for transitions.
```

Recommendation:

```text
Good future-work section.
Risky as immediate implementation.
```

## 5. Music Foundation Models: Useful, But Not Directly Solving This

### MusicGen

MusicGen supports controllable music generation and melody conditioning, and it is a strong reference for prompt/melody-conditioned music generation:

https://arxiv.org/abs/2306.05284

Potential use:

```text
Generate a transition bed using text + melody/chroma/beat condition.
```

Problem:

```text
It is not designed as a vocal-conditioned accompaniment generator for a precise stitched vocal.
It may generate plausible music but fail to lock tightly to the vocal guide.
```

### Stable Audio Open

Stable Audio Open is relevant because it targets controllable audio generation at music-length timescales:

https://arxiv.org/abs/2407.14358

Potential use:

```text
Use A/B context or metadata to synthesize a transition bed.
```

Problem:

```text
Prompt adherence and vocal-accompaniment synchronization are uncertain.
```

### ACE-Step

ACE-Step is relevant as a modern music generation foundation model direction:

https://github.com/ace-step/ACE-Step

Potential use:

```text
Generate or refine final bridge audio with stronger music prior.
```

Problem:

```text
It is not a direct replacement for AnyAccomp's vocal-to-accompaniment alignment.
It may be better as a final polishing/fine-tuning direction than as the core bridge generator.
```

## 6. Most Practical Stronger Method for This Repo

The best next method is not another sampler hack. It is:

```text
Prompted AnyAccomp + explicit beat/tempo-normalized bridge construction
```

Before calling AnyAccomp:

1. Choose A/B sections manually or from structure metadata.
2. Time-align B phrase to A beat grid if tempo mismatch is moderate.
3. Build exactly:

```text
left_prompt = A instrumental edge
xt vocal guide = A vocal tail + B vocal head
right_prompt = B instrumental edge
```

4. Use native left/right prompt.
5. Avoid ILVR unless the transition lacks coarse energy continuity.

This is more defensible than ILVR because it fixes the input distribution:

```text
beat-aligned prompt context
clean vocal guide
explicit prompt/middle/right partition
```

## 7. Possible Project Claims

Strong claims:

```text
We convert vocal medley generation into a prompt-conditioned bridge infilling problem.
We use source-separated instrumental edges as native AnyAccomp left/right prompts.
We compare prompt lengths and show that prompt context improves edge consistency.
```

Medium claims:

```text
We add ILVR-style low-frequency temporal refinement as an optional consistency regularizer.
```

Avoid overclaiming:

```text
ILVR solves OOD songs.
Sampler-side editing fixes rhythm mismatch.
AnyAccomp can handle arbitrary songs.
```

## 8. Recommended Ablation Table

Use the same A/B cuts and same seed:

| Variant | Description |
|---|---|
| V0 | AnyAccomp vanilla, no prompt |
| V1 | 2s left/right prompt |
| V2 | 7s left/right prompt |
| V3 | 9s left/right prompt |
| V4 | 2s prompt + light ILVR |
| V5 | 2s prompt + SDEdit t=0.20 |

Metrics:

```text
edge mel distance to A/B instrumental context
vocal/accompaniment onset correlation
clipping / silence / RMS
human preference
```

Expected result:

```text
Prompt length matters more than ILVR.
ILVR may help edge energy but can be subtle.
Too much prompt reduces generation freedom.
```

## 9. Implementation Priority

Recommended next engineering work:

1. Make manual-cut prompt pipeline a first-class script.
2. Add prompt-length ablation automation.
3. Add objective edge consistency metrics.
4. Add a listening-test export page.
5. Keep ILVR optional.
6. Put A2SB / audio inpainting / ACE-Step in future work.

## Sources

- RePaint: Inpainting using Denoising Diffusion Probabilistic Models, https://arxiv.org/abs/2201.09865
- AudioLDM 2: Learning Holistic Audio Generation with Self-supervised Pretraining, https://arxiv.org/abs/2308.05734
- MusicGen: Simple and Controllable Music Generation, https://arxiv.org/abs/2306.05284
- Stable Audio Open, https://arxiv.org/abs/2407.14358
- A2SB: Audio-to-Audio Schrodinger Bridge, https://research.nvidia.com/labs/adlr/A2SB/
- ACE-Step repository, https://github.com/ace-step/ACE-Step
