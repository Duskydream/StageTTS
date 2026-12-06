"""Durable stage results and versioned, lossless cluster audition audio."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from backend import config
from backend.schemas import ProjectScript
from backend.services.dialogue_cues import full_diarizen_clip_range


def write_json(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
        draft = Path(temporary) / path.name
        draft.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")
        draft.replace(path)


def read_json(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def cut(source: Path, output: Path, start: float, duration: float, *options: str) -> None:
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{start:.6f}", "-i", str(source),
        "-t", f"{duration:.6f}", *options, str(output),
    ], check=True, capture_output=True, text=True, timeout=max(120, duration * 4 + 60))


def _revision(facts) -> str:
    return hashlib.sha256(json.dumps(facts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def project_revision(script: ProjectScript) -> str:
    facts = [script.source_lang, script.media.vocals_wav, [
        (row.id, row.speaker, row.dub_start, row.dub_end, row.start, row.end,
         row.source_audio_start, row.source_audio_end, row.orig_text,
         row.speech_cue.speech_end if row.speech_cue else None,
         row.speech_cue.rms_dbfs if row.speech_cue else None,
         row.overlap_status, row.training_excluded, row.training_exclusion_reasons)
        for row in script.segments
    ]]
    if script.uses_full_diarizen:
        facts.extend(["diarizen-full", [
            (row.segment_timing_needs_review, row.speaker_needs_review) for row in script.segments
        ]])
    return _revision(facts)


def dubbing_revision(script: ProjectScript) -> str:
    return _revision([
        project_revision(script), script.media.source_video, script.media.bgm_wav,
        script.media.bgm_volume, script.glossary, script.show_bible,
        script.model_parameters.model_dump() if script.model_parameters else None,
        [(row.id, row.target_text, row.target_lang, row.keep_original, row.speed_factor, row.emotion)
         for row in script.segments],
        {speaker: [role.gpt_weights, role.sovits_weights, role.speaking_style,
                   role.emotion_refs["neutral"].model_dump() if "neutral" in role.emotion_refs else None]
         for speaker, role in script.characters.items()},
    ])


def get_manifest(script: ProjectScript) -> dict | None:
    folder = config.WORKSPACE_DIR / script.project_id / "clusters"
    current = read_json(folder / "manifest.json")
    if current and current.get("revision") == project_revision(script):
        return current
    return None


def publish_manifest(script: ProjectScript) -> dict:
    if current := get_manifest(script):
        return current
    if not script.segments or not script.media.vocals_wav:
        raise ValueError("请先完成对白切分")
    project = config.WORKSPACE_DIR / script.project_id
    folder = project / "clusters"
    folder.mkdir(exist_ok=True)
    revision = project_revision(script)
    source = config.resolve_media_path(script.media.vocals_wav)
    episodes = read_json(project / "sources.json", [])
    labels = {speaker: index for index, speaker in enumerate(sorted({
        row.speaker for row in script.segments if row.speaker != "UNKNOWN"
    }))}
    rows = []
    full = script.uses_full_diarizen
    with tempfile.TemporaryDirectory(dir=folder) as temporary:
        staging = Path(temporary) / revision
        staging.mkdir()
        for line in script.segments:
            cue = line.speech_cue
            if full:
                start, end = full_diarizen_clip_range(line)
            else:
                start = cue.speech_start if cue else line.start
                end = cue.speech_end if cue else line.end
            key = f"segment-{line.id}"
            cut(source, staging / f"{key}.wav", start, end - start,
                "-ac", "1", "-ar", "32000" if full else "24000", "-c:a", "pcm_s16le")
            take = next((item for item in episodes if item["start"] <= start < item["end"]), {})
            rows.append({
                "id": key, "segment_id": line.id, "episode": take.get("index", 1),
                "source_name": take.get("name"), "speaker": line.speaker,
                "cluster": labels.get(line.speaker, -1), "start": start, "end": end,
                "text": line.orig_text, "lang": script.source_lang,
                "overlap": line.overlap_status, "training_excluded": line.training_excluded,
                "training_exclusion_reasons": line.training_exclusion_reasons,
                **({
                    "segment_timing_needs_review": line.segment_timing_needs_review,
                    "speaker_needs_review": line.speaker_needs_review,
                } if full else {}),
                "rms_dbfs": cue.rms_dbfs if cue else None,
                "url": f"/workspace/{script.project_id}/clusters/{revision}/{key}.wav",
            })
        destination = folder / revision
        if not destination.exists():
            staging.replace(destination)
    manifest = {"revision": revision, "clips": rows, "labels": labels}
    write_json(folder / "manifest.json", manifest)
    return manifest
