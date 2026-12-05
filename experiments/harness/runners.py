"""Runner adapters for StageTTS and Omni multimodal APIs."""

from __future__ import annotations

import base64
import json
import os
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

import httpx

from experiments.harness.schema import (
    BenchmarkSample,
    CanonicalSegment,
    CanonicalTranscript,
    RunnerSpec,
    from_stagetts_script,
)
from experiments.harness.windowing import AudioWindow, slice_audio_windows, stitch_window_segments

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _parse_timestamp(value: Any) -> float:
    """Parse float seconds or MM:SS(.ms) / HH:MM:SS(.ms) strings."""
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value or "").strip()
    if not text:
        raise ValueError("Empty timestamp")
    if ":" in text:
        parts = [float(p) for p in text.split(":")]
        if len(parts) == 2:
            return parts[0] * 60.0 + parts[1]
        if len(parts) == 3:
            return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
    return float(text)


def build_omni_diarization_prompt(
    window_duration: float,
    *,
    language: str | None = None,
    speaker_hints: list[str] | None = None,
    prior_context: str | None = None,
) -> str:
    """Build a precision-focused diarization+segmentation+ASR prompt for Omni models."""
    lines = [
        f"Analyze this {window_duration:.2f}-second audio clip and return speech segments with speaker diarization and verbatim transcription.",
        "Requirements:",
        f"1. Timestamps (start, end) MUST be numbers in seconds relative to THIS audio clip (0.00 to {window_duration:.2f}), precise to 0.01s.",
        "2. Split segments cleanly at natural speaker turns or pauses >= 0.4s; do not merge unrelated turns and do not include long silence padding.",
        "3. Use consistent speaker IDs (e.g. SPEAKER_00, SPEAKER_01, ... or provided character names) across the clip.",
        "4. Return STRICT JSON ONLY matching: {\"segments\": [{\"start\": 0.0, \"end\": 1.25, \"speaker\": \"SPEAKER_00\", \"text\": \"...\"}]}",
    ]
    if language:
        lines.append(f"5. Spoken language hint: {language}. Transcribe in the original spoken language without translating.")
    if speaker_hints:
        lines.append(f"Known speakers/hints: {', '.join(speaker_hints)}.")
    if prior_context:
        lines.append(
            "Continuity context from the immediately preceding overlapping audio (reuse these exact speaker IDs for the same voices):\n"
            + prior_context
        )
    return "\n".join(lines)


def extract_segments_from_json(raw_text: str, *, max_duration: float) -> list[CanonicalSegment]:
    """Extract and validate CanonicalSegment entries from an Omni model text response."""
    cleaned = _CODE_FENCE_RE.sub("", (raw_text or "").strip()).strip()
    if not cleaned:
        raise ValueError("Empty model response")
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", cleaned)
        if not match:
            raise ValueError("No valid JSON object or array found in response")
        parsed = json.loads(match.group(1))

    if isinstance(parsed, list):
        items = parsed
    elif isinstance(parsed, dict):
        items = parsed.get("segments") or parsed.get("turns") or parsed.get("utterances") or []
    else:
        raise ValueError("Parsed JSON is neither list nor object")

    segments: list[CanonicalSegment] = []
    upper = max_duration + 0.5
    for row in items:
        if not isinstance(row, dict):
            continue
        start = _parse_timestamp(row.get("start"))
        end = _parse_timestamp(row.get("end"))
        start = max(0.0, min(upper, start))
        end = max(0.0, min(upper, end))
        if end <= start + 0.02:
            continue
        speaker = str(row.get("speaker") or row.get("speaker_id") or "UNKNOWN").strip() or "UNKNOWN"
        text = str(row.get("text") or row.get("transcript") or "").strip()
        conf_raw = row.get("confidence")
        conf = float(conf_raw) if isinstance(conf_raw, (int, float)) else None
        segments.append(
            CanonicalSegment(
                start=round(start, 3),
                end=round(end, 3),
                speaker=speaker,
                text=text,
                confidence=conf,
            )
        )
    segments.sort(key=lambda s: (s.start, s.end, s.speaker))
    return segments


class BaseRunner(ABC):
    def __init__(self, spec: RunnerSpec) -> None:
        self.spec = spec

    @abstractmethod
    def run_sample(
        self,
        sample: BenchmarkSample,
        audio_source: Literal["raw", "dialogue"],
    ) -> CanonicalTranscript:
        raise NotImplementedError


class StageTTSArtifactRunner(BaseRunner):
    """Loads StageTTS's saved script.json output as canonical segments."""

    def run_sample(
        self,
        sample: BenchmarkSample,
        audio_source: Literal["raw", "dialogue"],
    ) -> CanonicalTranscript:
        if not sample.stagetts_script:
            raise ValueError(f"Sample {sample.id} is missing stagetts_script")
        script_path = Path(sample.stagetts_script)
        if not script_path.is_file():
            raise FileNotFoundError(f"StageTTS script not found: {script_path}")
        return from_stagetts_script(
            script_path,
            sample_id=sample.id,
            runner_id=self.spec.id,
            audio_source=audio_source,
        )


class _WindowedOmniRunner(BaseRunner, ABC):
    """Shared windowed execution, continuity context handoff, retries, and usage tracking."""

    def _resolve_api_key(self) -> str:
        env_name = self.spec.api_key_env or ""
        if env_name:
            key = os.environ.get(env_name, "").strip()
            if key:
                return key
            raise RuntimeError(f"Environment variable {env_name} is not set for runner {self.spec.id}")
        return str(self.spec.extra.get("api_key") or "").strip()

    @abstractmethod
    def _call_window(
        self,
        window: AudioWindow,
        prompt: str,
        api_key: str,
    ) -> tuple[str, dict[str, Any]]:
        """Invoke the concrete API for one window; return (response_text, usage_dict)."""
        raise NotImplementedError

    def _estimate_cost(self, usage: dict[str, int]) -> float | None:
        in_rate = self.spec.extra.get("input_cost_per_1m")
        out_rate = self.spec.extra.get("output_cost_per_1m")
        if in_rate is None and out_rate is None:
            return None
        in_tok = float(usage.get("input_tokens", 0))
        out_tok = float(usage.get("output_tokens", 0))
        cost = (in_tok / 1_000_000.0) * float(in_rate or 0.0) + (out_tok / 1_000_000.0) * float(out_rate or 0.0)
        return round(cost, 6)

    def run_sample(
        self,
        sample: BenchmarkSample,
        audio_source: Literal["raw", "dialogue"],
    ) -> CanonicalTranscript:
        audio_raw = sample.raw_audio if audio_source == "raw" else sample.dialogue_audio
        if not audio_raw:
            raise ValueError(f"Sample {sample.id} has no {audio_source}_audio path")
        audio_path = Path(audio_raw)
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio not found: {audio_path}")

        api_key = self._resolve_api_key()
        windows = slice_audio_windows(
            audio_path,
            window_seconds=self.spec.window_seconds,
            overlap_seconds=self.spec.overlap_seconds,
        )
        t0 = time.perf_counter()
        window_results: list[tuple[float, float, list[CanonicalSegment]]] = []
        total_usage: dict[str, int] = {"input_tokens": 0, "output_tokens": 0}
        prior_context: str | None = None
        failures = 0

        for win in windows:
            prompt = build_omni_diarization_prompt(
                win.duration,
                language=sample.language,
                speaker_hints=sample.speaker_hints,
                prior_context=prior_context,
            )
            last_err: Exception | None = None
            parsed_segs: list[CanonicalSegment] = []
            for attempt in range(self.spec.max_retries + 1):
                try:
                    raw_text, usage = self._call_window(win, prompt, api_key)
                    total_usage["input_tokens"] += int(usage.get("input_tokens") or 0)
                    total_usage["output_tokens"] += int(usage.get("output_tokens") or 0)
                    parsed_segs = extract_segments_from_json(raw_text, max_duration=win.duration)
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    failures += 1
                    if attempt >= self.spec.max_retries:
                        raise RuntimeError(
                            f"Runner {self.spec.id} failed on sample {sample.id} window {win.index}: {exc}"
                        ) from exc
            assert last_err is None
            window_results.append((win.start, win.end, parsed_segs))

            if parsed_segs:
                tail = [s for s in parsed_segs if s.end >= max(0.0, win.duration - max(12.0, self.spec.overlap_seconds))]
                tail = tail[-5:] if tail else parsed_segs[-5:]
                prior_context = "\n".join(
                    f"- [{s.start:.2f}-{s.end:.2f}] {s.speaker}: {s.text[:60]}" for s in tail
                )

        stitched = stitch_window_segments(window_results, overlap_seconds=self.spec.overlap_seconds)
        elapsed = round(time.perf_counter() - t0, 3)
        return CanonicalTranscript(
            sample_id=sample.id,
            runner_id=self.spec.id,
            audio_source=audio_source,
            segments=stitched,
            elapsed_seconds=elapsed,
            cost_usd=self._estimate_cost(total_usage),
            usage=total_usage,
            meta={
                "model": self.spec.model,
                "windows": len(windows),
                "retries_used": failures,
                "audio_path": str(audio_path),
            },
        )


class OpenAICompatibleOmniRunner(_WindowedOmniRunner):
    """Calls OpenAI-compatible audio chat completions (`input_audio` WAV payload)."""

    def _call_window(
        self,
        window: AudioWindow,
        prompt: str,
        api_key: str,
    ) -> tuple[str, dict[str, Any]]:
        base = (self.spec.base_url or "https://api.openai.com/v1").rstrip("/")
        model = self.spec.model or "gpt-4o-audio-preview"
        timeout = float(self.spec.extra.get("timeout_seconds", 180.0))
        b64_wav = base64.b64encode(window.wav_bytes).decode("ascii")
        audio_uri_opt = self.spec.extra.get("audio_data_uri", False)
        if isinstance(audio_uri_opt, str) and audio_uri_opt.startswith("data:"):
            audio_data = f"{audio_uri_opt}{b64_wav}"
        elif audio_uri_opt:
            audio_data = f"data:audio/wav;base64,{b64_wav}"
        else:
            audio_data = b64_wav

        stream = bool(self.spec.extra.get("stream", False))
        payload: dict[str, Any] = {
            "model": model,
            "temperature": float(self.spec.extra.get("temperature", 0.1)),
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "input_audio", "input_audio": {"data": audio_data, "format": "wav"}},
                    ],
                }
            ],
        }
        if "reasoning_effort" in self.spec.extra:
            payload["reasoning_effort"] = self.spec.extra["reasoning_effort"]
        if stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        resp = httpx.post(f"{base}/chat/completions", json=payload, headers=headers, timeout=timeout)
        resp.raise_for_status()
        if stream:
            chunks: list[str] = []
            raw_usage: dict[str, Any] = {}
            for line in resp.text.splitlines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[6:])
                if chunk.get("usage"):
                    raw_usage = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        chunks.append(str(delta["content"]))
            usage = {
                "input_tokens": int(raw_usage.get("prompt_tokens") or 0),
                "output_tokens": int(raw_usage.get("completion_tokens") or 0),
                "audio_tokens": int((raw_usage.get("prompt_tokens_details") or {}).get("audio_tokens") or 0),
            }
            return "".join(chunks), usage

        body = resp.json()
        choices = body.get("choices") or []
        if not choices:
            raise ValueError("OpenAI-compatible API returned no choices")
        content = choices[0].get("message", {}).get("content", "")
        if isinstance(content, list):
            content = "".join(str(part.get("text") or "") for part in content if isinstance(part, dict))
        raw_usage = body.get("usage") or {}
        usage = {
            "input_tokens": int(raw_usage.get("prompt_tokens") or 0),
            "output_tokens": int(raw_usage.get("completion_tokens") or 0),
            "audio_tokens": int((raw_usage.get("prompt_tokens_details") or {}).get("audio_tokens") or 0),
        }
        return str(content), usage


class GeminiOmniRunner(_WindowedOmniRunner):
    """Calls Google Gemini `generateContent` REST endpoint with inline WAV audio."""

    def _call_window(
        self,
        window: AudioWindow,
        prompt: str,
        api_key: str,
    ) -> tuple[str, dict[str, Any]]:
        base = (self.spec.base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        model = self.spec.model or "gemini-2.5-flash"
        timeout = float(self.spec.extra.get("timeout_seconds", 180.0))
        b64_wav = base64.b64encode(window.wav_bytes).decode("ascii")
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        {"inlineData": {"mimeType": "audio/wav", "data": b64_wav}},
                    ],
                }
            ],
            "generationConfig": {
                "temperature": float(self.spec.extra.get("temperature", 0.1)),
                "responseMimeType": "application/json",
            },
        }
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["x-goog-api-key"] = api_key
        url = f"{base}/models/{model}:generateContent"

        resp = httpx.post(url, json=payload, headers=headers, timeout=timeout)
        resp.raise_for_status()
        body = resp.json()
        candidates = body.get("candidates") or []
        if not candidates:
            raise ValueError("Gemini API returned no candidates")
        parts = candidates[0].get("content", {}).get("parts") or []
        text = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict))
        meta = body.get("usageMetadata") or {}
        usage = {
            "input_tokens": int(meta.get("promptTokenCount") or 0),
            "output_tokens": int(meta.get("candidatesTokenCount") or 0),
        }
        return text, usage


def create_runner(spec: RunnerSpec) -> BaseRunner:
    """Instantiate the appropriate runner for a RunnerSpec."""
    if spec.kind == "stagetts_script":
        return StageTTSArtifactRunner(spec)
    if spec.kind == "openai_omni":
        return OpenAICompatibleOmniRunner(spec)
    if spec.kind == "gemini_omni":
        return GeminiOmniRunner(spec)
    raise ValueError(f"Unsupported runner kind: {spec.kind}")
