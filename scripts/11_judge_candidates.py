from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from vocalbridge.llm_audio_judge import discover_candidate_audio, judge_candidates, load_dotenv


def main() -> None:
    p = argparse.ArgumentParser(description="Judge transition candidates with Gemini audio understanding.")
    p.add_argument("paths", nargs="*", help="Candidate directories or audio files.")
    p.add_argument("--glob", dest="glob_pattern", help="Glob pattern for candidate audio files.")
    p.add_argument("--audio-name", default="mixed_transition.mp3", help="Audio filename to look for inside candidate dirs.")
    p.add_argument("--out", help="Optional central output directory for judge files and ranking CSV.")
    p.add_argument("--model", default=None, help="Gemini model. Defaults to GEMINI_JUDGE_MODEL or gemini-2.5-flash.")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-output-tokens", type=int, default=2048)
    p.add_argument("--env", default=".env", help="Path to dotenv file containing GEMINI_API.")
    p.add_argument("--dry-run", action="store_true", help="Only list discovered candidate audio files.")
    args = p.parse_args()

    load_dotenv(args.env)
    paths = [Path(x) for x in args.paths]
    if args.glob_pattern:
        paths.extend(sorted(Path().glob(args.glob_pattern)))
    candidates = discover_candidate_audio(paths, audio_name=args.audio_name)
    if not candidates:
        raise SystemExit("No candidate audio found. Pass candidate dirs/files or --glob '**/mixed_transition.mp3'.")

    print(f"found {len(candidates)} candidate audio file(s):")
    for c in candidates:
        print(f"  {c.candidate_id}: {c.audio_path}")
    if args.dry_run:
        return

    import os

    model = args.model or os.environ.get("GEMINI_JUDGE_MODEL", "gemini-2.5-flash")
    result = judge_candidates(
        candidates,
        model=model,
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
        output_dir=args.out,
    )
    selected = result["summary"].get("selected_candidate")
    print(f"ranking: {result['ranking_csv']}")
    if selected:
        print(f"selected: {selected['candidate_id']} score={selected['average_score']} path={selected['path']}")


if __name__ == "__main__":
    main()
