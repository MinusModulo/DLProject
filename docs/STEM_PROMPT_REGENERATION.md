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
python scripts/regenerate_package_prompt2_stem_prompt.py \
  --source-package outputs/sessions/<source_package> \
  --out-root outputs/sessions/<strict_prompt_package> \
  --prompt-stems-root outputs/sessions/<song_stems_root> \
  --prompt-seconds 2.0 \
  --edit-modes none
```

Expected audit checks:

- `generation_config.json` has `init.source == "stems"`.
- `generation_config.json` has `prompts.source == "init_audio"`.
- `generation_config.json` records `left_seconds == 2.0` and `right_seconds == 2.0`.
- `generation_config.json` records `modes == ["none"]` for the native prompt run.
- `edit/left_prompt_mel.pt` and `edit/right_prompt_mel.pt` exist. These `.pt` files are the model mel prompt tensors saved by the AnyAccomp stem-prompt path.

For the verified Leo rerun, the remote audit was `configs 24`, `mode_counts {('none',): 24}`, `init_counts {'stems': 24}`, and `errors 0`.
