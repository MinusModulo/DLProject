# Song Boundary v10 Pipeline

This folder contains the final in-house v10 boundary model pipeline. Historical experiments and benchmark scripts are intentionally excluded from this folder.

## Included entry points

- `train_boundary_lightconv_v10.py`: final v10 boundary training and evaluation.
- `train_medley_role_head_v10.py`: A/B entry-exit role-head fine-tuning on a v10 checkpoint.
- `run_medley_role_head_cv.py`: K-fold A/B evaluation wrapper.
- `run_smoke_pipeline.py`: synthetic end-to-end smoke test.

## Smoke test

From the repository root:

```bash
python song_boundary_pipeline/code/run_smoke_pipeline.py --workspace song_boundary_pipeline --device auto
```

Expected artifact:

```text
song_boundary_pipeline/runs/smoke_pipeline/pipeline_report.json
```

The smoke test generates tiny synthetic data, trains v10 for one epoch, then runs A/B CV with the generated v10 checkpoint.

## Real v10 boundary training

The feature directory must contain `manifest.json`; each manifest item points to a `.pt` file containing:

- `x`: frame features, shape `[T, D]`
- `y`: boundary target, shape `[T]`
- `label`: segment labels with `onset_time`, `offset_time`, and `structure`
- `boundaries`: ground-truth boundary times in seconds
- `duration`
- `hop_seconds`

```bash
python song_boundary_pipeline/code/train_boundary_lightconv_v10.py \
  --feature-dir /path/to/ccmusic_features \
  --run-dir song_boundary_pipeline/runs/lightconv_v10 \
  --epochs 55 \
  --hidden 160 \
  --device auto
```

## A/B entry-exit fine-tuning

The A/B data directory must contain a `manifest.json` with annotated items. Annotation JSON files should include `cuts`, where each cut has `time` and `role` (`entry`, `exit`, or `both`).

```bash
python song_boundary_pipeline/code/run_medley_role_head_cv.py \
  --data-dir /path/to/medley_cuts_wav \
  --cache-dir /path/to/medley_cache \
  --base-checkpoint song_boundary_pipeline/runs/lightconv_v10/best.pt \
  --out-root song_boundary_pipeline/runs/medley_v10_ab_cv \
  --folds 5 \
  --epochs 15 \
  --device auto \
  --train-base
```

## Dependencies

The parent project already provides most audio/ML dependencies. The v10 pipeline requires:

- Python 3.10+
- `torch`
- `numpy`
- `scipy`
- `librosa`
- `soundfile`
