# VocalBridgeFM-TF

Training-free vocal medley prototype for stitching two songs into a short vocal-preserving transition.

The pipeline separates two full mixes, cleans the vocal stems, extracts melody/beat information, selects vocal phrase cut points, stitches an A phrase plus a bridge gap plus a B phrase, generates accompaniment with AnyAccomp, mixes candidates, ranks them, and exports the best result.

Generated sessions and model artifacts are intentionally not tracked by Git.

For a teammate-facing environment and command runbook, see [docs/SETUP.md](docs/SETUP.md).

## Repository Status

- Default pipeline includes vocal cleanup and BeatGrid-style cut-selection stages.
- CUE-DETR is kept only as an older/manual path and should not be treated as the main vocal cut selector.
- AnyAccomp must be installed locally with weights for full-quality generation.
- Large outputs, third-party checkouts, model weights, and virtual environments are ignored by `.gitignore`.

## Quick Start

```bash
cd VocalBridgeFM_TF
python3 -m venv .run_venv
source .run_venv/bin/activate
python -m pip install -U pip
pip install -r requirements/pipeline.txt
```

Install CUDA-matched `torch` and `torchaudio` before running generation. On the verified CUDA 12.8 remote environment, the matching torchaudio install was:

```bash
pip install --no-deps --index-url https://download.pytorch.org/whl/cu128 torchaudio==2.7.0+cu128
```

Install the default separation backend `mel_band_roformer_4stems_large`:

```bash
git clone --depth 1 https://github.com/ZFTurbo/Music-Source-Separation-Training.git \
  third_party/Music-Source-Separation-Training

HF_ENDPOINT=https://hf-mirror.com \
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='AEmotionStudio/roformer-models', local_dir='pretrained/roformer', local_dir_use_symlinks=False, allow_patterns=['mel_band_roformer/4stems_large/*'])"
```

Expected local layout:

```text
third_party/
  Music-Source-Separation-Training/

pretrained/
  roformer/
    mel_band_roformer/
      4stems_large/
        config.yaml
        model.safetensors
```

Run the full pipeline:

```bash
python scripts/run_full_pipeline.py \
  --song-a /path/to/song_a.mp3 \
  --song-b /path/to/song_b.mp3 \
  --session outputs/sessions/demo \
  --samples-per-vocal 1 \
  --backend anyaccomp \
  --device cuda
```

Run the structure-aware transition path:

```bash
python scripts/run_full_pipeline.py \
  --song-a /path/to/song_a.mp3 \
  --song-b /path/to/song_b.mp3 \
  --session outputs/sessions/structure_demo \
  --cut-selector structure \
  --transition-score energy_flow \
  --top-k 20 \
  --backend anyaccomp \
  --samples-per-vocal 1
```

The final export is written under:

```text
outputs/sessions/<session_id>/final/
```

To run only accompaniment generation for existing stitched vocal candidates:

```bash
python scripts/06_generate_accompaniment.py \
  --session outputs/sessions/<session_id> \
  --backend anyaccomp \
  --samples-per-vocal 1
```

## Main Pipeline Stages

```text
01_separate.py
01b_cleanup_vocals.py
02_extract_melody.py
03a_extract_beat_grid.py
03b_propose_music_boundaries.py
03c_select_vocal_cutpoints.py  # beat or structure selector
04c_score_cut_pairs.py         # compatibility or energy-flow scoring
05_stitch_vocals.py
06_generate_accompaniment.py
07_mix_candidates.py
08_rank_candidates.py
09_export_final.py
```

Useful non-expensive cut-selection smoke test:

```bash
python scripts/03a_extract_beat_grid.py --session outputs/sessions/<session_id>
python scripts/03b_propose_music_boundaries.py --session outputs/sessions/<session_id>
python scripts/03c_select_vocal_cutpoints.py --session outputs/sessions/<session_id>
python scripts/04c_score_cut_pairs.py --session outputs/sessions/<session_id>
python scripts/05_stitch_vocals.py --session outputs/sessions/<session_id>
```

Structure-aware cut-selection smoke test:

```bash
python scripts/03c_select_vocal_cutpoints.py \
  --session outputs/sessions/<session_id> \
  --selector structure \
  --structure-cache models/allinone \
  --device cuda \
  --max-candidates 64

python scripts/04c_score_cut_pairs.py \
  --session outputs/sessions/<session_id> \
  --mode energy_flow \
  --gap-beats 1 \
  --top-k 20

python scripts/05_stitch_vocals.py --session outputs/sessions/<session_id>
```

## CUDA Check

```bash
python - <<'PY'
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
PY
```

## External Assets

This repository does not include generated audio, pretrained model weights, or cloned third-party repositories.

The default separation stage uses `mel_band_roformer_4stems_large` from `AEmotionStudio/roformer-models`. `scripts/01_separate.py` already defaults to this model, and the loader expects:

```text
third_party/Music-Source-Separation-Training/
pretrained/roformer/mel_band_roformer/4stems_large/
```

If the RoFormer weights are missing, the code will try to download them automatically through `huggingface_hub`. To keep that path working in this environment, run commands with `HF_ENDPOINT=https://hf-mirror.com`.

Expected local layout when using AnyAccomp:

```text
third_party/
  AnyAccomp/
    pretrained/
```

Expected local layout when using structure-aware cut selection:

```text
models/
  allinone/
    models--taejunkim--allinone/
```

Install the structure-analysis packages:

```bash
pip install allin1 beat-this
```

Download the All-In-One structure model cache:

```bash
HF_ENDPOINT=https://hf-mirror.com \
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="taejunkim/allinone",
    local_dir="models/allinone",
    local_dir_use_symlinks=False,
)
PY
```

`beat-this` is optional for the current full pipeline because the default beat selector uses librosa when BeatThis is unavailable. If you want the BeatThis checkpoint locally for experiments:

```bash
mkdir -p models/beat_this
python - <<'PY'
import torch
torch.hub.load_state_dict_from_url(
    "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt",
    model_dir="models/beat_this",
    file_name="beat_this-final0.ckpt",
)
PY
```

Fallback generation is disabled by default. Missing AnyAccomp, RoFormer, checkpoints, or model weights should surface as hard errors instead of producing demo audio. Keep `configs/default.yaml` with `separation.fallback_center_extract: false` and `generation.anyaccomp_fallback_on_error: false` for production runs.

## Structure-Aware Cut Selection

The default `beat` selector is still available. The new `structure` selector plugs into the same pipeline and writes the same `cut/A_selected_cuts.json` and `cut/B_selected_cuts.json` files expected by later stages.

The `structure` selector does the following:

- uses All-In-One on separated stems to detect musical sections;
- uses vocal energy to move raw section boundaries away from active singing;
- keeps beat distance as a score term without forcing every cut onto a downbeat;
- emits many valid section candidates so pair scoring can compare all combinations.

`04c_score_cut_pairs.py --mode energy_flow` treats labels as weak hints only. The main score uses edge energy, chroma/key compatibility, tempo compatibility, melody proximity, boundary quality, and the requested energy flow. For medley transitions, `--mode low_to_high` or `--mode low_to_low` is often more natural than direct chorus-to-chorus matching.

By default the stitched bridge uses dynamic vocal-edge spacing: it trims long
silence before B's first vocal, preserves a short release after A's last vocal,
and inserts only enough explicit gap to keep the estimated vocal-to-vocal gap
near 0.25 seconds.

For debugging, you can still force a fixed beat gap:

```bash
--gap-beats 1   # one beat of empty bridge between stitched vocal phrases
--gap-beats 2   # two beats
--gap-beats 4   # one 4/4 bar
```

## Studio Frontend

A lightweight browser UI is available in `studio_frontend/` for manual A/B cut selection and AnyAccomp generation from the same project code. Run it from the verified remote environment:

```bash
cd /root/shared-nvme/dlproject_work/DLProject
/root/DLProject_pipeline_run/.run_venv/bin/python studio_frontend/app.py --host 0.0.0.0 --port 7870
```

The frontend serves static HTML/CSS/JS directly from Python; no Node build step is required. `Analyze` runs normalization, RoFormer separation, vocal cleanup, beat/melody extraction, and the v10 boundary model. `Generate AnyAccomp` calls the real AnyAccomp backend with `fallback_on_error=False`; if required assets or imports are missing, the job fails instead of writing fallback accompaniment. See `studio_frontend/README.md` for the endpoint workflow and output paths.

## AnyAccomp Editing Experiments

The local AnyAccomp wrapper supports optional edit modes for transition quality experiments:

- `none`: vanilla AnyAccomp, or prompt-only generation when left/right prompt seconds are set.
- `sdedit`: initialize sampling from a noised stem-based accompaniment.
- `repaint`: legacy direct mel pull, kept for ablation only.
- `ilvr`: recommended low-frequency temporal refinement.
- `hybrid`: SDEdit initialization plus ILVR refinement.

See [docs/anyaccomp_editing.md](docs/anyaccomp_editing.md) for implementation details, commands, and ablation notes.

## Web UI

```bash
python web/app.py
```

Open the printed local URL, upload two songs, and run the pipeline.

## TODO

1. Improve SDEdit / ILVR / prompt editing for consistency with original song.
2. Add a better learned transition-quality ranker after more listening data is available.
3. Optional: use ACE-Step or A2SB for finetuning the final mix.
