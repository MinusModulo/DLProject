# VocalBridgeFM-TF Codex Instructions

You are implementing a training-free vocal-preserving medley pipeline.

Primary goal:
Given two full songs, extract vocals, select compatible vocal phrases, stitch the vocal phrases, generate a new accompaniment with pretrained flow-matching models, rank candidates, and export the best final mix.

Do not train models in V1.

Use pretrained neural models where possible:
- Demucs / htdemucs_ft for source separation.
- Basic Pitch for melody transcription.
- Essentia PredominantPitchMelodia as fallback.
- CUE-DETR / disco-eth/cue-detr for cue candidates if available.
- AnyAccomp / amphion/anyaccomp for accompaniment generation.
- JASCO / AudioCraft as optional backup.
- CLAP / LAION or MS-CLAP for candidate ranking.

Rules are allowed only for:
- safety checks
- clipping prevention
- file format conversion
- minimum compatibility gate
- loudness normalization
- candidate ranking fallback

Always save every intermediate file.
Never overwrite previous candidate outputs.
Every step must save metadata JSON and QA JSON.
Do not silently discard failed candidates; mark them failed with reason in metadata.

Use subagent-style implementation:
- separation_agent
- melody_agent
- cue_phrase_agent
- compatibility_agent
- vocal_stitch_agent
- accompaniment_agent
- mixing_agent
- ranking_agent
- web_agent

Every script must support:
--session <session_dir>
--config <config_path>

Run syntax checks after each phase:
python -m py_compile <changed_files>

Do not run expensive model inference unless explicitly asked.
