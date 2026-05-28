# Subagent TODOs

- project_manager: maintain configs, session layout, env report, run orchestration, and web integration.
- separation_agent: prefer Demucs stems, write fallback center-channel stems when Demucs is missing, and save reconstruction QA.
- melody_agent: prefer Basic Pitch and Essentia, write heuristic pitch contours and note JSON fallback.
- cue_phrase_agent: combine optional CUE-DETR, vocal activity, and melody boundaries into top phrase candidates with plots.
- compatibility_agent: score all A/B phrase pairs with audio/melody/energy features and optional CLAP embeddings.
- vocal_stitch_agent: cut phrases, create gap variants, preserve failed candidate metadata.
- accompaniment_agent: call AnyAccomp or JASCO when configured and available; otherwise synthesize clear fallback accompaniment and log it.
- mixing_agent: normalize, duck, limit, export WAV/MP3 previews, and write QA.
- ranking_agent: score all mixed candidates, reject clipped/silent options, and select best candidate.
- web_agent: provide upload UI, progress display, final player, and links to intermediate artifacts.
