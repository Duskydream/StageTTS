"""Canonical data contracts and converters for the StageTTS evaluation harness."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class CanonicalSegment(BaseModel):
    """Single diarized utterance unit shared across StageTTS and Omni baselines."""

    start: float = Field(ge=0.0, description="Segment start time in seconds")
    end: float = Field(gt=0.0, description="Segment end time in seconds")
    speaker: str = Field(min_length=1, description="Speaker identifier")
    text: str = Field(default="", description="Transcript text (source or target)")
    confidence: float | None = Field(default=None, description="Optional model confidence")

    @model_validator(mode="after")
    def _validate_span(self) -> "CanonicalSegment":
        if self.end <= self.start:
            raise ValueError(f"Segment end ({self.end}) must exceed start ({self.start})")
        self.speaker = str(self.speaker).strip() or "UNKNOWN"
        return self


class CanonicalTranscript(BaseModel):
    """Normalized output of any runner (StageTTS or Omni API) or gold annotation."""

    sample_id: str
    runner_id: str
    audio_source: Literal["raw", "dialogue"] = "raw"
    segments: list[CanonicalSegment] = Field(default_factory=list)
    elapsed_seconds: float | None = None
    cost_usd: float | None = None
    usage: dict[str, Any] = Field(default_factory=dict)
    meta: dict[str, Any] = Field(default_factory=dict)


class BenchmarkSample(BaseModel):
    """One benchmark item with raw/separated audio, optional gold annotations, and hints."""

    id: str
    raw_audio: str | None = None
    dialogue_audio: str | None = None
    video_path: str | None = None
    gold_json: str | None = None
    gold_rttm: str | None = None
    language: str | None = None
    stagetts_script: str | None = None
    speaker_hints: list[str] = Field(default_factory=list)


class RunnerSpec(BaseModel):
    """Configuration for a baseline or production pipeline runner."""

    id: str
    kind: Literal["stagetts_script", "openai_omni", "gemini_omni"]
    model: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    window_seconds: float = Field(default=90.0, gt=5.0)
    overlap_seconds: float = Field(default=10.0, ge=0.0)
    max_retries: int = Field(default=2, ge=0, le=5)
    extra: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_overlap(self) -> "RunnerSpec":
        if self.overlap_seconds >= self.window_seconds:
            raise ValueError("overlap_seconds must be smaller than window_seconds")
        return self


class BenchmarkManifest(BaseModel):
    """Top-level manifest driving multi-runner comparison runs."""

    protocol_version: str = "1.0"
    audio_sources: list[Literal["raw", "dialogue"]] = Field(default_factory=lambda: ["raw", "dialogue"])
    collar_seconds: float = Field(default=0.25, ge=0.0)
    runners: list[RunnerSpec] = Field(default_factory=list)
    samples: list[BenchmarkSample] = Field(default_factory=list)


def from_stagetts_script(
    script_path: Path,
    *,
    sample_id: str,
    runner_id: str = "stagetts",
    audio_source: Literal["raw", "dialogue"] = "dialogue",
    text_field: Literal["orig_text", "target_text"] = "orig_text",
) -> CanonicalTranscript:
    """Convert a StageTTS workspace script.json into a CanonicalTranscript."""
    raw = json.loads(Path(script_path).read_text(encoding="utf-8"))
    segs: list[CanonicalSegment] = []
    for item in raw.get("segments", []):
        start = float(item.get("source_audio_start") if item.get("source_audio_start") is not None else item["start"])
        end = float(item.get("source_audio_end") if item.get("source_audio_end") is not None else item["end"])
        if end <= start:
            continue
        text = str(item.get(text_field) or item.get("orig_text") or item.get("target_text") or "").strip()
        speaker = str(item.get("speaker") or "UNKNOWN").strip() or "UNKNOWN"
        segs.append(CanonicalSegment(start=round(start, 3), end=round(end, 3), speaker=speaker, text=text))
    segs.sort(key=lambda s: (s.start, s.end, s.speaker))
    return CanonicalTranscript(
        sample_id=sample_id,
        runner_id=runner_id,
        audio_source=audio_source,
        segments=segs,
        meta={"source_path": str(script_path), "text_field": text_field},
    )


def from_rttm(
    rttm_path: Path,
    *,
    sample_id: str,
    runner_id: str = "gold",
    audio_source: Literal["raw", "dialogue"] = "raw",
) -> CanonicalTranscript:
    """Parse NIST RTTM SPEAKER lines into a CanonicalTranscript."""
    segs: list[CanonicalSegment] = []
    for line in Path(rttm_path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            continue
        parts = line.split()
        if parts[0].upper() != "SPEAKER" or len(parts) < 8:
            continue
        start = float(parts[3])
        dur = float(parts[4])
        speaker = parts[7]
        if dur > 0:
            segs.append(CanonicalSegment(start=round(start, 3), end=round(start + dur, 3), speaker=speaker))
    segs.sort(key=lambda s: (s.start, s.end, s.speaker))
    return CanonicalTranscript(
        sample_id=sample_id,
        runner_id=runner_id,
        audio_source=audio_source,
        segments=segs,
        meta={"source_path": str(rttm_path)},
    )


def to_rttm(transcript: CanonicalTranscript, *, uri: str | None = None) -> str:
    """Serialize a CanonicalTranscript as standard NIST RTTM SPEAKER rows."""
    file_uri = re.sub(r"\s+", "_", (uri or transcript.sample_id).strip() or "sample")
    rows: list[str] = []
    for seg in sorted(transcript.segments, key=lambda s: (s.start, s.end, s.speaker)):
        dur = max(0.001, seg.end - seg.start)
        spk = re.sub(r"\s+", "_", seg.speaker.strip() or "UNKNOWN")
        rows.append(f"SPEAKER {file_uri} 1 {seg.start:.3f} {dur:.3f} <NA> <NA> {spk} <NA> <NA>")
    return ("\n".join(rows) + "\n") if rows else ""


def from_gold_json(
    gold_path: Path,
    *,
    sample_id: str,
    runner_id: str = "gold",
    audio_source: Literal["raw", "dialogue"] = "raw",
) -> CanonicalTranscript:
    """Load gold segments from either a CanonicalTranscript JSON or bare segment list JSON."""
    payload = json.loads(Path(gold_path).read_text(encoding="utf-8"))
    if isinstance(payload, list):
        raw_segs = payload
    elif isinstance(payload, dict):
        if "runner_id" in payload and "sample_id" in payload:
            return CanonicalTranscript.model_validate(payload)
        raw_segs = payload.get("segments") or []
    else:
        raise ValueError(f"Unsupported gold JSON structure in {gold_path}")

    segs = [CanonicalSegment.model_validate(item) for item in raw_segs]
    segs.sort(key=lambda s: (s.start, s.end, s.speaker))
    return CanonicalTranscript(
        sample_id=sample_id,
        runner_id=runner_id,
        audio_source=audio_source,
        segments=segs,
        meta={"source_path": str(gold_path)},
    )
