# 2s A/B stem prompt regeneration

This is the strict prompt workflow used for the Leo package rerun on 2026-06-05.

The key rule is that the AnyAccomp prompt must come from source-separated A/B instrumental stems, not from a previously generated accompaniment. Each candidate directory must contain:

- `separation/A/drums.wav`
- `separation/A/bass.wav`
- `separation/A/other.wav`
- `separation/B/drums.wav`
- `separation/B/bass.wav`
- `separation/B/other.wav`

`scripts/regenerate_package_prompt2_stem_prompt.py` installs those stems for every selected candidate and then calls the existing AnyAccomp backend without monkey-patching `build_init_accompaniment_audio()`.

Use the native prompt path by default:

```bash
/root/DLProject_pipeline_run/.run_venv/bin/python scripts/regenerate_package_prompt2_stem_prompt.py \
  --source-package /root/DLProject_pipeline_run/outputs/sessions/<source_package> \
  --run-dir /root/DLProject_pipeline_run/outputs/sessions/<stem_prompt_package> \
  --out-package /root/DLProject_pipeline_run/outputs/sessions/<stem_prompt_package> \
  --prompt-stems-root /root/DLProject_pipeline_run/outputs/sessions/<song_stems_root> \
  --anyaccomp-root /root/DLProject_pipeline_run/third_party/AnyAccomp \
  --prompt-seconds 2.0 \
  --edit-modes none
```

Use `/root/DLProject_pipeline_run/.run_venv/bin/python` on the remote machine; the system `python` is missing `torchaudio` and will fall back to DSP synthesis instead of AnyAccomp. `--source-package` must contain `LISTENING_INDEX.json` and `selected_outputs/<pair_id>/<candidate>/stitched_vocal.wav`. `--prompt-stems-root` must contain one directory per song name used in each `<A>_to_<B>` pair id, with `drums.wav`, `bass.wav`, and `other.wav` inside each song directory. Keep `--run-dir` and `--out-package` the same unless there is enough free space for a second full package copy.

Expected audit checks:

- `generation_config.json` has `init.source == "instrumental_stems"`.
- `generation_config.json` has `prompts.source == "init_mel_edges_from_instrumental_stems"`.
- `generation_config.json` records `left_seconds == 2.0` and `right_seconds == 2.0`.
- `generation_config.json` records `modes == ["none"]` for the native prompt run.
- `edit/left_prompt_mel.pt` and `edit/right_prompt_mel.pt` exist. These `.pt` files are the model mel prompt tensors saved by the AnyAccomp stem-prompt path.

For the verified Leo rerun, the remote audit was `configs 24`, `mode_counts {('none',): 24}`, `init_counts {'instrumental_stems': 24}`, and `errors 0`.
