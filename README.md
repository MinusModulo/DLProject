# VocalBridgeFM-TF

Training-free vocal medley prototype for stitching two songs into a short vocal-preserving transition.

The pipeline separates two full mixes, cleans the vocal stems, extracts melody/beat information, selects vocal phrase cut points, stitches an A phrase plus a bridge gap plus a B phrase, generates accompaniment with AnyAccomp/JASCO when available, mixes candidates, ranks them, and exports the best result.

Generated sessions and model artifacts are intentionally not tracked by Git.

## Repository Status

- Default pipeline includes vocal cleanup and BeatGrid-style cut-selection stages.
- CUE-DETR is kept only as an older/manual path and should not be treated as the main vocal cut selector.
- AnyAccomp/JASCO is optional at runtime and must be installed locally with its weights.
- Large outputs, third-party checkouts, model weights, and virtual environments are ignored by `.gitignore`.

## Quick Start

```bash
cd VocalBridgeFM_TF
uv sync
```

Run the full pipeline:

```bash
uv run python scripts/run_full_pipeline.py \
  --song-a /path/to/song_a.mp3 \
  --song-b /path/to/song_b.mp3 \
  --session outputs/sessions/demo \
  --samples-per-vocal 1 \
  --backend anyaccomp
```

The final export is written under:

```text
outputs/sessions/<session_id>/final/
```

To run only accompaniment generation for existing stitched vocal candidates:

```bash
uv run python scripts/06_generate_accompaniment.py \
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
03c_select_vocal_cutpoints.py
04c_score_cut_pairs.py
05_stitch_vocals.py
06_generate_accompaniment.py
07_mix_candidates.py
08_rank_candidates.py
09_export_final.py
```

Useful non-expensive cut-selection smoke test:

```bash
uv run python scripts/03a_extract_beat_grid.py --session outputs/sessions/<session_id>
uv run python scripts/03b_propose_music_boundaries.py --session outputs/sessions/<session_id>
uv run python scripts/03c_select_vocal_cutpoints.py --session outputs/sessions/<session_id>
uv run python scripts/04c_score_cut_pairs.py --session outputs/sessions/<session_id>
uv run python scripts/05_stitch_vocals.py --session outputs/sessions/<session_id>
```

## CUDA Check

```bash
uv run python - <<'PY'
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
PY
```

## External Assets

This repository does not include generated audio, pretrained model weights, or cloned third-party repositories.

Expected local layout when using AnyAccomp:

```text
third_party/
  AnyAccomp/
    pretrained/
```

If AnyAccomp is not available, the code can still run fallback/demo generation paths where supported, but those outputs are marked as fallback in metadata.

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

1. Add reasonable cut point selector.
2. Improve SDEdit / ILVR / prompt editing for consistency with original song.
3. Optional: use ACE-Step or A2SB for finetuning the final mix.
# DLProject
