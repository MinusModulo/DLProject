# VocalBridgeFM-TF Setup and Runbook

This runbook is for the strict full pipeline:

```text
two songs -> RoFormer separation -> vocal cleanup -> beat/cut matching
          -> stitched vocal candidates -> AnyAccomp -> mix/rank/export
```

The pipeline is strict. Missing model assets or generation dependencies raise an error; no synthetic substitute accompaniment is exported.

## 1. Repository Layout

Useful entry points:

```text
scripts/00_check_env.py                 # environment and asset check
scripts/run_full_pipeline.py            # full two-song pipeline
scripts/01_separate.py                  # source separation only
scripts/01b_cleanup_vocals.py           # vocal cleanup only
scripts/03a_extract_beat_grid.py        # beat grid extraction
scripts/03b_propose_music_boundaries.py # music-boundary proposals
scripts/03c_select_vocal_cutpoints.py   # vocal cut selection
scripts/04c_score_cut_pairs.py          # A/B cut matching
scripts/05_stitch_vocals.py             # stitched vocal candidates
scripts/06_generate_accompaniment.py    # AnyAccomp generation
scripts/07_mix_candidates.py            # mix vocals and accompaniment
scripts/08_rank_candidates.py           # rank generated mixes
scripts/09_export_final.py              # final wav/mp3 export
```

Large runtime artifacts are ignored by Git:

```text
third_party/
pretrained/
models/
outputs/
.run_venv/
.env
```

## 2. Python Environment

Use Linux with a CUDA GPU for full AnyAccomp generation. Python 3.10 to 3.12 is recommended.

Create a virtual environment:

```bash
python3 -m venv .run_venv
source .run_venv/bin/activate
python -m pip install -U pip
```

Install PyTorch first, using the wheel index that matches your CUDA runtime. On the verified remote machine, PyTorch was already available with CUDA 12.8, and the matching torchaudio wheel was:

```bash
pip install --no-deps --index-url https://download.pytorch.org/whl/cu128 torchaudio==2.7.0+cu128
```

For a fresh CUDA 12.8 environment, use matching PyTorch and torchaudio wheels from the same index. Do not install CPU or mismatched CUDA torchaudio wheels.

Install the main pipeline dependencies:

```bash
pip install -r requirements/pipeline.txt
```

If your network is slow from China, use a PyPI mirror:

```bash
pip install -i https://mirrors.aliyun.com/pypi/simple -r requirements/pipeline.txt
```

Compressed audio conversion uses system `ffmpeg` if available; otherwise `imageio-ffmpeg` supplies a local binary. System ffmpeg is still useful for debugging:

```bash
ffmpeg -version
```

## 3. Required Assets

### 3.1 RoFormer Separation

Clone the source-separation code:

```bash
mkdir -p third_party pretrained/roformer
git clone --depth 1 https://github.com/ZFTurbo/Music-Source-Separation-Training.git \
  third_party/Music-Source-Separation-Training
```

Download `mel_band_roformer_4stems_large`:

```bash
HF_ENDPOINT=https://hf-mirror.com python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="AEmotionStudio/roformer-models",
    local_dir="pretrained/roformer",
    local_dir_use_symlinks=False,
    allow_patterns=["mel_band_roformer/4stems_large/*"],
)
PY
```

Expected files:

```text
pretrained/roformer/mel_band_roformer/4stems_large/config.yaml
pretrained/roformer/mel_band_roformer/4stems_large/model.safetensors
```

### 3.2 AnyAccomp

Clone AnyAccomp:

```bash
git clone --depth 1 https://github.com/AmphionTeam/AnyAccomp.git third_party/AnyAccomp
```

Download the pretrained weights:

```bash
cd third_party/AnyAccomp
HF_ENDPOINT=https://hf-mirror.com python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="amphion/anyaccomp",
    repo_type="model",
    local_dir=".",
    local_dir_use_symlinks=False,
    allow_patterns=["pretrained/*"],
)
PY
cd ../..
```

Expected files:

```text
third_party/AnyAccomp/pretrained/vq/pytorch_model.bin
third_party/AnyAccomp/pretrained/flow_matching/pytorch_model.bin
third_party/AnyAccomp/pretrained/vocoder/model.safetensors
```

Do not blindly install `third_party/AnyAccomp/requirements.txt` on a CUDA machine. It pins its own torch and torchaudio versions, which can conflict with the host CUDA build. Use `requirements/pipeline.txt` plus a CUDA-matched torch/torchaudio install instead.

## 4. Environment Check

Run:

```bash
python scripts/00_check_env.py --session outputs/sessions/env_check
cat outputs/sessions/env_check/env_report.json
```

The report should show:

```text
torch.cuda = true
torchaudio.installed = true
ffmpeg = true
all required_modules = true
roformer_code = true
roformer_config.exists = true
roformer_weights.exists = true
anyaccomp_code = true
anyaccomp_vq.exists = true
anyaccomp_flow.exists = true
anyaccomp_vocoder.exists = true
```

## 5. Full Pipeline

Run the strict pipeline:

```bash
python scripts/run_full_pipeline.py \
  --song-a /path/to/song_a.mp3 \
  --song-b /path/to/song_b.mp3 \
  --session outputs/sessions/demo_song_a_to_b \
  --backend anyaccomp \
  --samples-per-vocal 1 \
  --device cuda
```

Final outputs:

```text
outputs/sessions/demo_song_a_to_b/final/final.wav
outputs/sessions/demo_song_a_to_b/final/final.mp3
outputs/sessions/demo_song_a_to_b/final/final_summary.json
outputs/sessions/demo_song_a_to_b/final/final_qa.json
```

Important intermediate outputs:

```text
separation/A/metadata.json
separation/B/metadata.json
cut/A_selected_cuts.json
cut/B_selected_cuts.json
phrase_pairs/selected_cut_pairs.json
candidates/cand_*/stitched_vocal.wav
candidates/cand_*/sample_00/accompaniment.wav
candidates/cand_*/sample_00/mixed.wav
ranking/best_candidate.json
```

## 6. Stage-By-Stage Debug Commands

Use these only when debugging a failed full run:

```bash
python scripts/03a_extract_beat_grid.py --session outputs/sessions/<session_id>
python scripts/03b_propose_music_boundaries.py --session outputs/sessions/<session_id>
python scripts/03c_select_vocal_cutpoints.py --session outputs/sessions/<session_id>
python scripts/04c_score_cut_pairs.py --session outputs/sessions/<session_id> --mode compatibility --top-k 5
python scripts/05_stitch_vocals.py --session outputs/sessions/<session_id>
python scripts/06_generate_accompaniment.py --session outputs/sessions/<session_id> --backend anyaccomp --samples-per-vocal 1 --device cuda
python scripts/07_mix_candidates.py --session outputs/sessions/<session_id>
python scripts/08_rank_candidates.py --session outputs/sessions/<session_id>
python scripts/09_export_final.py --session outputs/sessions/<session_id>
```

## 7. Optional Tools

Optional packages are listed in `requirements/optional.txt`:

```bash
pip install -r requirements/optional.txt
```

They are not required for the default strict pipeline.

Use structure-aware selection only if `v10 boundary model` and its NATTEN stack work on your machine:

```bash
python scripts/run_full_pipeline.py \
  --song-a /path/to/song_a.mp3 \
  --song-b /path/to/song_b.mp3 \
  --session outputs/sessions/structure_demo \
  --cut-selector structure \
  --transition-score energy_flow \
  --top-k 20 \
  --backend anyaccomp \
  --samples-per-vocal 1 \
  --device cuda
```

Run the Web UI only after the default pipeline passes:

```bash
pip install '.[web]'
python web/app.py
```
