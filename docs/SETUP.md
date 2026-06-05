# VocalBridgeFM-TF Setup and Runbook

This document is the practical setup/runbook for teammates. It focuses on the code paths that are currently useful for the project.

## 1. What Is In This Repository

Core package:

```text
vocalbridge/
  separation.py              # source separation wrapper; default is Mel-Band RoFormer 4-stem
  vocal_cleanup.py           # conservative vocal cleanup after separation
  beat_grid.py               # beat/downbeat extraction with fallbacks
  structure_cut_selector.py  # optional structure-aware cut selector
  vocal_stitch.py            # builds stitched vocal candidates
  anyaccomp_backend.py       # local AnyAccomp runtime wrapper
  anyaccomp_edit.py          # l/r prompt, ILVR, SDEdit, RePaint, FreeDoM controls
  bridge_metrics.py          # objective transition metrics
  llm_audio_judge.py         # Gemini audio judge for candidate selection
  cut_scorer/                # small training-based cut scorer feasibility code
```

Main scripts:

```text
scripts/run_full_pipeline.py              # separation -> cuts -> stitch -> generation -> mix/rank/export
scripts/01_separate.py                    # source separation only
scripts/01b_cleanup_vocals.py             # vocal cleanup only
scripts/03a_extract_beat_grid.py          # beat grid extraction
scripts/03c_select_vocal_cutpoints.py     # beat/structure cut selection
scripts/04c_score_cut_pairs.py            # cut pair scoring
scripts/05_stitch_vocals.py               # stitched vocal candidates
scripts/06_generate_accompaniment.py      # AnyAccomp/JASCO/fallback accompaniment generation
scripts/07_mix_candidates.py              # mix generated accompaniment with stitched vocal
scripts/08b_compute_bridge_metrics.py     # objective bridge metrics
scripts/08e_select_candidates.py          # metric-based selection helper
scripts/09_export_final.py                # final export
scripts/11_judge_candidates.py            # Gemini LLM-as-judge ranking
scripts/build_prompt_bridge_candidate.py  # manual A/B cut -> prompt-layout candidate
```

Generated sessions, weights, model caches, third-party checkouts, and audio files are intentionally ignored by Git.

## 2. Python Environment

Recommended:

```text
Linux or WSL
Python >= 3.10 and < 3.14
CUDA GPU for AnyAccomp generation
uv for environment management
```

Install Python dependencies:

```bash
cd /path/to/VocalBridgeFM_TF
UV_INDEX_URL=https://mirrors.aliyun.com/pypi/simple uv sync
```

Check CUDA:

```bash
uv run python - <<'PY'
import torch
print("cuda:", torch.cuda.is_available())
print("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
print("torch:", torch.__version__, "cuda runtime:", torch.version.cuda)
PY
```

The repo automatically uses system `ffmpeg`, `static-ffmpeg`, or `imageio-ffmpeg` for compressed audio conversion. Having system `ffmpeg` installed is still useful for manual debugging:

```bash
ffmpeg -version
```

## 3. Required Local Assets

These directories are local artifacts and are ignored by Git:

```text
third_party/
pretrained/
models/
outputs/
.env
```

### 3.1 Source Separation: Mel-Band RoFormer

Clone the separation repo:

```bash
git clone --depth 1 https://github.com/ZFTurbo/Music-Source-Separation-Training.git \
  third_party/Music-Source-Separation-Training
```

Download `mel_band_roformer_4stems_large` weights:

```bash
HF_ENDPOINT=https://hf-mirror.com \
uv run python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="AEmotionStudio/roformer-models",
    local_dir="pretrained/roformer",
    local_dir_use_symlinks=False,
    allow_patterns=["mel_band_roformer/4stems_large/*"],
)
PY
```

Expected layout:

```text
third_party/Music-Source-Separation-Training/
pretrained/roformer/mel_band_roformer/4stems_large/
  config.yaml
  model.safetensors
```

### 3.2 AnyAccomp

AnyAccomp is not vendored by this repo. Put it here:

```text
third_party/AnyAccomp/
  config/
  pretrained/
    vq/
    flow_matching/
    vocoder/
```

The current wrapper imports AnyAccomp from `third_party/AnyAccomp` by default. You can override it with `--anyaccomp-root`.

### 3.3 Optional Structure Selector

The structure-aware selector is optional. Default pipeline can run without it.

Install optional packages:

```bash
uv run pip install allin1 beat-this
```

Download All-In-One model cache:

```bash
HF_ENDPOINT=https://hf-mirror.com \
uv run python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="taejunkim/allinone",
    local_dir="models/allinone",
    local_dir_use_symlinks=False,
)
PY
```

If `natten` fails to install, keep using the default beat selector. Structure mode is optional and not required for the final prompt + ILVR path.

### 3.4 Gemini Judge API

Create `.env`:

```bash
cat > .env <<'EOF'
GEMINI_API=your_api_key_here
GEMINI_JUDGE_MODEL=gemini-2.5-flash
EOF
```

`.env` is ignored by Git.

## 4. Current Useful Pipeline

The useful high-level pipeline is:

```text
two songs
  -> source separation
  -> vocal cleanup
  -> beat/melody/cut selection
  -> stitched vocal candidate
  -> AnyAccomp with native left/right prompts
  -> optional ILVR low-frequency temporal refinement
  -> mix/rank/export
  -> optional Gemini audio judge across multiple seeds/candidates
```

The project conclusion so far:

```text
AnyAccomp native left/right prompt is the strongest practical baseline.
ILVR can be kept as a light optional refinement / ablation.
Prompt boundary and cut-point quality matter more than heavy guidance.
SDEdit/RePaint/strong FreeDoM are research baselines, not recommended defaults.
```

## 5. Full Pipeline Command

Run full pipeline with default beat selector:

```bash
uv run python scripts/run_full_pipeline.py \
  --song-a ~/Downloads/song_a.mp3 \
  --song-b ~/Downloads/song_b.mp3 \
  --session outputs/sessions/demo_song_a_to_b \
  --backend anyaccomp \
  --samples-per-vocal 1 \
  --device cuda
```

Run structure-aware selector only if `allin1/natten` works locally:

```bash
uv run python scripts/run_full_pipeline.py \
  --song-a ~/Downloads/song_a.mp3 \
  --song-b ~/Downloads/song_b.mp3 \
  --session outputs/sessions/demo_structure \
  --cut-selector structure \
  --transition-score energy_flow \
  --gap-beats 0 \
  --top-k 20 \
  --backend anyaccomp \
  --samples-per-vocal 1 \
  --device cuda
```

The full pipeline currently exposes selector/scoring/gap parameters, but not every experimental AnyAccomp edit flag. For controlled prompt + ILVR generation, run `scripts/06_generate_accompaniment.py` on an existing session/candidate, or build a manual candidate first.

## 6. Manual 15s + 15s Candidate With Prompt Layout

For reproducible experiments, build the stitched vocal manually from fixed cut times:

```bash
uv run python scripts/build_prompt_bridge_candidate.py \
  --session outputs/sessions/<session_id> \
  --out-dir outputs/sessions/<session_id>/candidates/cand_manual_A_to_B \
  --a-cut <A_END_SECONDS> \
  --b-cut <B_START_SECONDS> \
  --a-duration 15.0 \
  --b-duration 15.0 \
  --prompt-mode fixed_seconds \
  --fixed-prompt-seconds 2.0
```

This creates:

```text
candidates/cand_manual_A_to_B/
  A_phrase.wav
  B_phrase.wav
  stitched_vocal.wav
  beat_grid.json
  metadata.json
```

For BPM-derived prompt seconds, use 4 perceived beats clamped to 4-8 seconds:

```bash
uv run python scripts/build_prompt_bridge_candidate.py \
  --session outputs/sessions/<session_id> \
  --out-dir outputs/sessions/<session_id>/candidates/cand_manual_A_to_B \
  --a-cut <A_END_SECONDS> \
  --b-cut <B_START_SECONDS> \
  --a-duration 15.0 \
  --b-duration 15.0 \
  --prompt-mode beats \
  --prompt-beats 4 \
  --min-prompt-seconds 4.0 \
  --max-prompt-seconds 8.0
```

The generated candidate metadata records:

```text
left_prompt_seconds
xt_seconds
right_prompt_seconds
```

## 7. Recommended AnyAccomp l/r Prompt + ILVR Command

This is the currently retained AnyAccomp generation setting:

```bash
uv run python scripts/06_generate_accompaniment.py \
  --session outputs/sessions/<session_id> \
  --backend anyaccomp \
  --anyaccomp-root third_party/AnyAccomp \
  --device cuda \
  --samples-per-vocal 3 \
  --n-timesteps 50 \
  --cfg-scale 3.0 \
  --edit-modes ilvr \
  --left-prompt-seconds 2.0 \
  --right-prompt-seconds 2.0 \
  --ilvr-lambda-max 0.08 \
  --ilvr-lambda-min 0.01 \
  --ilvr-alpha 2.0 \
  --ilvr-beta 1.5 \
  --ilvr-lowpass-factor 16 \
  --ilvr-pull-until-t 0.5 \
  --no-fallback
```

Meaning of the important parameters:

```text
--left-prompt-seconds
  Left known accompaniment context taken from separated A instrumental stems.

--right-prompt-seconds
  Right known accompaniment context taken from separated B instrumental stems.

--edit-modes ilvr
  Generate the middle with AnyAccomp, while applying low-frequency temporal refinement.

--ilvr-lambda-max / --ilvr-lambda-min
  Strength of coarse temporal pull toward original instrumental context.
  Light setting is 0.08 / 0.01.

--ilvr-alpha
  Shape of playback-time edge-vs-center curve.

--ilvr-beta
  Sampling-time decay. Larger beta means the pull fades faster.

--ilvr-lowpass-factor
  Temporal down/up factor. Larger value means coarser structure only.

--ilvr-pull-until-t
  Stop applying ILVR after this flow time.

--no-fallback
  Fail loudly instead of silently producing fallback synth accompaniment.
```

Prompt-only baseline:

```bash
uv run python scripts/06_generate_accompaniment.py \
  --session outputs/sessions/<session_id> \
  --backend anyaccomp \
  --anyaccomp-root third_party/AnyAccomp \
  --device cuda \
  --samples-per-vocal 3 \
  --n-timesteps 50 \
  --cfg-scale 3.0 \
  --edit-modes none \
  --left-prompt-seconds 2.0 \
  --right-prompt-seconds 2.0 \
  --no-fallback
```

ILVR stronger ablation:

```bash
uv run python scripts/06_generate_accompaniment.py \
  --session outputs/sessions/<session_id> \
  --backend anyaccomp \
  --device cuda \
  --samples-per-vocal 3 \
  --n-timesteps 50 \
  --cfg-scale 3.0 \
  --edit-modes ilvr \
  --left-prompt-seconds 2.0 \
  --right-prompt-seconds 2.0 \
  --ilvr-lambda-max 0.15 \
  --ilvr-lambda-min 0.02 \
  --ilvr-alpha 2.0 \
  --ilvr-beta 1.0 \
  --ilvr-lowpass-factor 16 \
  --ilvr-pull-until-t 0.7 \
  --no-fallback
```

## 8. Mixing, Metrics, Ranking, Export

After accompaniment generation:

```bash
uv run python scripts/07_mix_candidates.py --session outputs/sessions/<session_id>
uv run python scripts/08b_compute_bridge_metrics.py --session outputs/sessions/<session_id>
uv run python scripts/08_rank_candidates.py --session outputs/sessions/<session_id>
uv run python scripts/09_export_final.py --session outputs/sessions/<session_id>
```

Typical outputs:

```text
candidates/cand_*/sample_*/
  accompaniment.wav
  mixed_preview.wav/mp3
  edit/edit_summary.json
  edit/left_prompt_mel.pt
  edit/right_prompt_mel.pt
  edit/ilvr_lambda_curve.png
  edit/ilvr_temporal_decay.png

final/
  final.wav/mp3
  metadata.json
```

## 9. Gemini LLM-as-Judge Candidate Selection

Judge all seed-0 T2 candidates:

```bash
uv run python scripts/11_judge_candidates.py \
  --glob 'outputs/experiments/training_free_bridge_2p26p2/T2_glow_to_jounetsu/V*_seed0/mixed_transition.mp3' \
  --out outputs/experiments/llm_judge_T2_seed0
```

Judge candidates from a session:

```bash
uv run python scripts/11_judge_candidates.py \
  --glob 'outputs/sessions/<session_id>/candidates/cand_*/sample_*/mixed_preview.mp3' \
  --out outputs/sessions/<session_id>/llm_judge
```

Outputs:

```text
final_candidate_ranking.csv
selected_candidate.json
<candidate_id>/gemini_judge.json
<candidate_id>/final_score.json
```

Current judge scoring focuses on:

```text
transition_smoothness
accompaniment_continuity
rhythm_stability
vocal_accompaniment_fit
edge_continuity
audio_quality
```

It intentionally does not reject a candidate just because the transition point is audible.

## 10. Training-Based Cut Scorer Check

The small overfit feasibility check is separate from the main pipeline:

```bash
uv run python scripts/10a_build_dataset4_cut_scorer_check.py \
  --out outputs/experiments/cut_scorer_dataset4_overfit_check \
  --epochs 1500 \
  --embedding-backend auto
```

It currently verifies that a tiny scorer can overfit a four-song dataset. It is not yet a production cut selector.

## 11. Recommended Defaults

For demos and report-oriented experiments, start with:

```text
candidate layout:
  A 15s + B 15s

AnyAccomp:
  n_timesteps = 50
  cfg = 3.0
  left_prompt_seconds = 2.0
  right_prompt_seconds = 2.0

ILVR light:
  lambda_max = 0.08
  lambda_min = 0.01
  alpha = 2.0
  beta = 1.5
  lowpass_factor = 16
  pull_until_t = 0.5

gap:
  default 0s for manual prompt bridge experiments
```

Use prompt-only as the baseline. Use ILVR light as the retained optional method. Keep SDEdit, RePaint, strong FreeDoM, and rhythm-guidance variants as ablation/research artifacts unless there is a specific experiment.
