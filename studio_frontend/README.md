# VocalBridge Studio Frontend

A lightweight browser UI for the interactive workflow:

```text
upload Song A/B -> analyze with the in-house v10 boundary model -> inspect suggested A/B cut points
-> drag manual cut points -> generate an AnyAccomp transition and full-song preview
```

This is intentionally separate from the existing `web/app.py` Gradio demo. It uses Python standard-library HTTP serving plus the existing `vocalbridge` modules, so it can run in the verified remote `.run_venv` without installing FastAPI or Node.

## Start

```bash
cd /root/shared-nvme/dlproject_work/DLProject
/root/DLProject_pipeline_run/.run_venv/bin/python studio_frontend/app.py --host 0.0.0.0 --port 7870
```

Open the printed URL. If you are using SSH tunneling, forward the port first.

## Workflow

1. Upload Song A and Song B.
2. Click **Analyze**. The backend creates a session under `outputs/studio/<project_id>` and runs:
   - input conversion / normalization
   - RoFormer separation for A and B
   - vocal cleanup
   - melody extraction
   - beat grid extraction for snap markers
   - in-house v10 lightconv boundary prediction
   - v10 cut-point selection
3. Candidate cut points appear on the two waveforms. Click a suggested marker or drag the active marker. The main A/B players are bound to the original normalized audio for context; separated stems remain available in the project metadata.
4. Optionally set an extra gap. The default is `0.0s`, matching the current gap0/manual splice behavior.
5. Click **Generate AnyAccomp**. The backend builds a candidate transition around the selected cuts, calls the real AnyAccomp backend with `fallback_on_error=False`, and writes:
   - `aa_generate/transition_mix.wav`
   - `aa_generate/full_song.wav`
   - `aa_generate/full_song.mp3`
   - `aa_generate/generation.json`

## Notes

- This frontend edits manual endpoints. It does not replace the full automatic `scripts/run_full_pipeline.py` path.
- Separation, v10 analysis, and AnyAccomp generation are GPU-heavy. Jobs run in background threads and the UI polls status.
- The v10 checkpoint must exist at `models/v10/best.pt`, `checkpoints/v10/best.pt`, or the path given by `VOCALBRIDGE_V10_CHECKPOINT`.
- RoFormer and AnyAccomp assets must be installed in the local paths expected by the project. If model assets, imports, or CUDA runtime requirements are missing, the job fails with the underlying pipeline error instead of producing fallback audio.
