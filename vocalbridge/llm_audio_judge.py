from __future__ import annotations

import csv
import json
import mimetypes
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .audio_io import ensure_dir, write_json


SYSTEM_PROMPT = """You are an expert music transition judge.

You will listen to one generated music transition candidate. The clip is a transition from Song A into Song B. It may contain vocals, generated accompaniment, and crossfade/context audio.

Your task is to judge whether this candidate is a usable music-transition candidate. This is a candidate selector, not a strict seamless-mastering evaluator.

Important judging rules:
- Judge by listening quality, not by file name, method name, loudness, or genre preference.
- Do not reward a candidate just because it is louder.
- Penalize obvious silence, collapse, clipping, distortion, robotic artifacts, or unstable accompaniment.
- A visible or audible transition point is acceptable if the rhythm stays stable and the arrangement remains musical.
- Do not over-penalize a normal stylistic change between Song A and Song B.
- A good candidate should keep a steady pulse/groove, avoid broken instrumentation, and should not make the vocal sound unsupported.
- If the two songs are inherently hard to connect, still score the candidate by how well it handles the difficulty.
- Use the full 1-10 range. Do not give every candidate similar scores.
- Return valid JSON only. No markdown.
"""


USER_PROMPT_TEMPLATE = """Listen to this transition candidate and score it.

Candidate ID: {candidate_id}

Evaluate the audio using these criteria:

1. transition_smoothness
How naturally the music moves from Song A into Song B.
10 = very natural and intentional.
7 = the transition is noticeable but musically acceptable.
1 = abrupt, confusing, or obviously broken.

2. accompaniment_continuity
How smooth and coherent the generated accompaniment is.
10 = accompaniment feels like a continuous musical backing.
1 = accompaniment is blank, fragmented, unstable, or collapses.

3. rhythm_stability
Whether the beat, pulse, groove, or timing feels stable through the transition.
10 = rhythm feels steady and musically convincing.
1 = rhythm feels off, drifting, chaotic, or unrelated to the songs.

4. vocal_accompaniment_fit
Whether the accompaniment supports the vocal instead of fighting it.
10 = vocal and accompaniment feel locked together.
1 = vocal feels unsupported, off-beat, masked, or disconnected.

5. edge_continuity
Whether the beginning and ending edges connect well to the surrounding A/B song context.
10 = both edges feel easy to crossfade into/out of.
7 = edges are noticeable but usable.
1 = severe jump, silence, or discontinuity at edges.

6. audio_quality
General sound quality.
10 = clean, musical, no major artifacts.
1 = clipped, distorted, silent, noisy, or obviously broken.

Return JSON with exactly this schema:

{{
  "candidate_id": "{candidate_id}",
  "scores": {{
    "transition_smoothness": 0.0,
    "accompaniment_continuity": 0.0,
    "rhythm_stability": 0.0,
    "vocal_accompaniment_fit": 0.0,
    "edge_continuity": 0.0,
    "audio_quality": 0.0
  }},
  "average_score": 0.0,
  "decision": "accept|maybe|reject",
  "main_strength": "one short sentence",
  "main_problem": "one short sentence",
  "short_reason": "2-3 short sentences"
}}

Scoring rule:
- Each score must be between 1.0 and 10.0.
- average_score must be the arithmetic mean of the six scores.
- Do not reject a candidate only because the transition is noticeable.
- Reject mainly for unstable rhythm, broken accompaniment, silence/collapse, clipping, severe artifacts, or vocal/accompaniment mismatch.
- decision:
  - accept: average_score >= 7.0 and rhythm_stability >= 6.0 and accompaniment_continuity >= 6.0 and audio_quality >= 6.0
  - maybe: average_score >= 5.5
  - reject: average_score < 5.5 or any severe failure such as silence/collapse/clipping/broken rhythm
"""


SCORE_KEYS = [
    "transition_smoothness",
    "accompaniment_continuity",
    "rhythm_stability",
    "vocal_accompaniment_fit",
    "edge_continuity",
    "audio_quality",
]


@dataclass(frozen=True)
class CandidateAudio:
    candidate_id: str
    candidate_dir: Path
    audio_path: Path


def load_dotenv(path: str | Path = ".env") -> None:
    env_path = Path(path)
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


def gemini_api_key() -> str:
    key = os.environ.get("GEMINI_API") or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("Missing GEMINI_API or GEMINI_API_KEY. Add it to .env or the environment.")
    return key


def guess_mime_type(path: Path) -> str:
    guessed, _ = mimetypes.guess_type(str(path))
    if guessed:
        return guessed
    suffix = path.suffix.lower()
    if suffix == ".mp3":
        return "audio/mpeg"
    if suffix == ".wav":
        return "audio/wav"
    if suffix == ".m4a":
        return "audio/mp4"
    return "application/octet-stream"


def _request_json(
    url: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 180,
    retries: int = 3,
) -> tuple[dict[str, Any], dict[str, str]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers or {})
    last_body = ""
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body) if body else {}, dict(resp.headers.items())
        except urllib.error.HTTPError as exc:
            last_body = exc.read().decode("utf-8", errors="replace")
            if exc.code not in {429, 500, 502, 503, 504} or attempt >= retries:
                raise RuntimeError(f"Gemini HTTP {exc.code}: {last_body[:2000]}") from exc
            time.sleep(min(2.0 * (2**attempt), 20.0))
        except TimeoutError as exc:
            if attempt >= retries:
                raise RuntimeError(f"Gemini request timed out: {last_body[:2000]}") from exc
            time.sleep(min(2.0 * (2**attempt), 20.0))
    raise RuntimeError(f"Gemini request failed after retries: {last_body[:2000]}")


def _request_bytes(
    url: str,
    data: bytes,
    headers: dict[str, str],
    timeout: int = 240,
    retries: int = 2,
) -> tuple[dict[str, Any], dict[str, str]]:
    req = urllib.request.Request(url, data=data, headers=headers)
    last_body = ""
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body) if body else {}, dict(resp.headers.items())
        except urllib.error.HTTPError as exc:
            last_body = exc.read().decode("utf-8", errors="replace")
            if exc.code not in {429, 500, 502, 503, 504} or attempt >= retries:
                raise RuntimeError(f"Gemini upload HTTP {exc.code}: {last_body[:2000]}") from exc
            time.sleep(min(2.0 * (2**attempt), 20.0))
    raise RuntimeError(f"Gemini upload failed after retries: {last_body[:2000]}")


def upload_file_to_gemini(audio_path: str | Path, api_key: str) -> dict[str, Any]:
    path = Path(audio_path)
    mime_type = guess_mime_type(path)
    size = path.stat().st_size
    start_url = f"https://generativelanguage.googleapis.com/upload/v1beta/files?key={api_key}"
    _, headers = _request_json(
        start_url,
        payload={"file": {"display_name": path.name}},
        headers={
            "Content-Type": "application/json",
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(size),
            "X-Goog-Upload-Header-Content-Type": mime_type,
        },
        timeout=60,
    )
    upload_url = headers.get("X-Goog-Upload-URL") or headers.get("x-goog-upload-url")
    if not upload_url:
        raise RuntimeError("Gemini upload did not return X-Goog-Upload-URL.")
    response, _ = _request_bytes(
        upload_url,
        data=path.read_bytes(),
        headers={
            "Content-Length": str(size),
            "X-Goog-Upload-Offset": "0",
            "X-Goog-Upload-Command": "upload, finalize",
        },
        timeout=240,
    )
    file_obj = response.get("file", response)
    file_obj.setdefault("mimeType", mime_type)
    return file_obj


def wait_for_file_active(file_obj: dict[str, Any], api_key: str, timeout_seconds: int = 120) -> dict[str, Any]:
    name = file_obj.get("name")
    if not name:
        return file_obj
    deadline = time.time() + timeout_seconds
    last = file_obj
    while time.time() < deadline:
        url = f"https://generativelanguage.googleapis.com/v1beta/{name}?key={api_key}"
        last, _ = _request_json(url, timeout=30)
        state = str(last.get("state", "")).upper()
        if state in {"", "ACTIVE"}:
            return last
        if state == "FAILED":
            raise RuntimeError(f"Gemini file processing failed: {last}")
        time.sleep(2.0)
    raise RuntimeError(f"Timed out waiting for Gemini file to become ACTIVE: {last}")


def _extract_text(response: dict[str, Any]) -> str:
    parts = response.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    return "".join(str(part.get("text", "")) for part in parts).strip()


def parse_json_response(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def normalize_judge_result(result: dict[str, Any], candidate_id: str) -> dict[str, Any]:
    scores = result.get("scores") or {}
    normalized_scores: dict[str, float] = {}
    for key in SCORE_KEYS:
        value = float(scores.get(key, 1.0))
        normalized_scores[key] = max(1.0, min(10.0, value))
    average = round(sum(normalized_scores.values()) / len(SCORE_KEYS), 4)
    min_score = min(normalized_scores.values())
    decision = str(result.get("decision") or "").lower()
    if decision not in {"accept", "maybe", "reject"}:
        if (
            average >= 7.0
            and normalized_scores["rhythm_stability"] >= 6.0
            and normalized_scores["accompaniment_continuity"] >= 6.0
            and normalized_scores["audio_quality"] >= 6.0
        ):
            decision = "accept"
        elif average >= 5.5:
            decision = "maybe"
        else:
            decision = "reject"
    return {
        "candidate_id": str(result.get("candidate_id") or candidate_id),
        "scores": normalized_scores,
        "average_score": average,
        "decision": decision,
        "main_strength": str(result.get("main_strength", "")),
        "main_problem": str(result.get("main_problem", "")),
        "short_reason": str(result.get("short_reason", "")),
    }


def judge_audio_with_gemini(
    audio_path: str | Path,
    candidate_id: str,
    model: str = "gemini-2.5-flash",
    temperature: float = 0.0,
    max_output_tokens: int = 2048,
    api_key: str | None = None,
) -> dict[str, Any]:
    api_key = api_key or gemini_api_key()
    path = Path(audio_path)
    file_obj = wait_for_file_active(upload_file_to_gemini(path, api_key), api_key)
    file_uri = file_obj.get("uri")
    mime_type = file_obj.get("mimeType") or guess_mime_type(path)
    if not file_uri:
        raise RuntimeError(f"Gemini upload response missing file uri: {file_obj}")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": f"{SYSTEM_PROMPT}\n\n{USER_PROMPT_TEMPLATE.format(candidate_id=candidate_id)}"},
                    {"file_data": {"mime_type": mime_type, "file_uri": file_uri}},
                ],
            }
        ],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
            "response_mime_type": "application/json",
        },
    }
    response, _ = _request_json(
        url,
        payload=payload,
        headers={"Content-Type": "application/json"},
        timeout=240,
    )
    text = _extract_text(response)
    parsed = normalize_judge_result(parse_json_response(text), candidate_id)
    return {
        "candidate_id": candidate_id,
        "audio_path": str(path),
        "model": model,
        "temperature": temperature,
        "gemini_file": {
            "name": file_obj.get("name"),
            "uri": file_uri,
            "mime_type": mime_type,
            "size_bytes": path.stat().st_size,
        },
        "raw_text": text,
        "result": parsed,
        "raw_response": response,
    }


def discover_candidate_audio(paths: list[str | Path], audio_name: str = "mixed_transition.mp3") -> list[CandidateAudio]:
    candidates: list[CandidateAudio] = []
    for item in paths:
        path = Path(item).expanduser()
        if path.is_dir():
            audio = path / audio_name
            if not audio.exists():
                alternatives = [path / "mixed_preview.mp3", path / "transition.mp3", path / "mixed_transition.wav"]
                audio = next((alt for alt in alternatives if alt.exists()), audio)
            if audio.exists():
                candidates.append(CandidateAudio(path.name, path, audio))
        elif path.is_file():
            candidate_dir = path.parent
            candidates.append(CandidateAudio(candidate_dir.name, candidate_dir, path))
    unique: dict[str, CandidateAudio] = {}
    for candidate in candidates:
        key = str(candidate.audio_path.resolve())
        unique[key] = candidate
    return list(unique.values())


def write_ranking_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    ensure_dir(Path(path).parent)
    fields = [
        "rank",
        "candidate_id",
        "average_score",
        *SCORE_KEYS,
        "decision",
        "path",
    ]
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def judge_candidates(
    candidates: list[CandidateAudio],
    model: str = "gemini-2.5-flash",
    temperature: float = 0.0,
    max_output_tokens: int = 2048,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    api_key = gemini_api_key()
    rows: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    for candidate in candidates:
        judge_dir = ensure_dir((Path(output_dir) / candidate.candidate_id) if output_dir else candidate.candidate_dir / "judge")
        response = judge_audio_with_gemini(
            candidate.audio_path,
            candidate.candidate_id,
            model=model,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            api_key=api_key,
        )
        result = response["result"]
        write_json(judge_dir / "gemini_judge.json", response)
        write_json(judge_dir / "final_score.json", result)
        row = {
            "candidate_id": candidate.candidate_id,
            "average_score": result["average_score"],
            "decision": result["decision"],
            "path": str(candidate.audio_path),
        }
        row.update(result["scores"])
        rows.append(row)
        details.append(response)
    rows.sort(key=lambda r: (float(r["average_score"]), min(float(r[k]) for k in SCORE_KEYS), float(r["audio_quality"])), reverse=True)
    for idx, row in enumerate(rows, start=1):
        row["rank"] = idx
    ranking_dir = ensure_dir(output_dir or (candidates[0].candidate_dir.parent / "judge") if candidates else "judge")
    write_ranking_csv(ranking_dir / "final_candidate_ranking.csv", rows)
    selected = rows[0] if rows else None
    summary = {"model": model, "temperature": temperature, "ranking": rows, "selected_candidate": selected}
    write_json(ranking_dir / "selected_candidate.json", summary)
    return {"summary": summary, "details": details, "ranking_csv": str(ranking_dir / "final_candidate_ranking.csv")}
