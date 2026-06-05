# Pipeline Validation

Validation date: 2026-06-05

Remote working directory:

```text
/root/DLProject_pipeline_run
```

Input songs used for the full run:

```text
input_audio/A_shanhai_caodong.mp3
input_audio/B_dafengchui_caodong.mp3
```

Environment check command:

```bash
.run_venv/bin/python scripts/00_check_env.py --session outputs/sessions/env_check_strict
```

Verified environment:

```text
Python: 3.12.3
GPU: NVIDIA GeForce RTX 4090
torch: 2.7.0a0+7c8ec84dab.nv25.03
torch CUDA runtime: 12.8
torchaudio: 2.7.0+cu128
ffmpeg: imageio-ffmpeg binary
```

Full command:

```bash
.run_venv/bin/python scripts/run_full_pipeline.py \
  --song-a /root/DLProject_pipeline_run/input_audio/A_shanhai_caodong.mp3 \
  --song-b /root/DLProject_pipeline_run/input_audio/B_dafengchui_caodong.mp3 \
  --session /root/DLProject_pipeline_run/outputs/sessions/final_strict_full_rerun_20260605 \
  --backend anyaccomp \
  --samples-per-vocal 1 \
  --device cuda
```

Result summary:

```text
session: /root/DLProject_pipeline_run/outputs/sessions/final_strict_full_rerun_20260605
separation status: A ok, B ok
selected vocal cuts: A 8, B 8
all cut pairs: 64
selected cut pairs: 5
AnyAccomp samples: 5/5 ok
best candidate: candidates/cand_002/sample_00/mixed.wav
best score: 0.7698147076653895
pair score: 0.8341588910026532
final_exists: true
```

Final files:

```text
final/A_phrase.wav              2116844 bytes
final/B_phrase.wav              2116844 bytes
final/accompaniment_only.wav    1221074 bytes
final/baseline_vocal_gap.wav    4487332 bytes
final/final.mp3                  611935 bytes
final/final.wav                 4487332 bytes
final/final_qa.json                 472 bytes
final/final_summary.json            408 bytes
final/stitched_vocal_only.wav   4487332 bytes
```

The run reached final export through RoFormer separation and AnyAccomp generation. All generated sample metadata files reported `status: ok`.
