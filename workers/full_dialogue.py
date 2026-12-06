"""Derive playback/training ranges without changing raw DiariZen activity."""

from __future__ import annotations

import math


def read_audio(path):
    """Retain the former ffmpeg mono/16k decoding, without importing WhisperX."""
    import subprocess

    import numpy as np

    result = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    mono = np.frombuffer(result.stdout, dtype="<f4").copy()
    if not len(mono) or not np.isfinite(mono).all():
        raise ValueError("Invalid dialogue audio")
    return mono


def clip_ranges(spans, duration):
    """Borrow only real activity-free gaps; never extend into any next voice."""
    from workers.overlap_scan import annotate_overlaps
    from workers.speaker_pipeline import validate_spans

    spans = validate_spans(spans, duration)
    rows = []
    for i, span in enumerate(spans):
        start, end = span["start"], min(duration, span["end"])
        if start >= end:
            continue
        overlap = any(j != i and other["start"] < end and other["end"] > start for j, other in enumerate(spans))
        future = [other["start"] for j, other in enumerate(spans) if j != i and other["start"] >= end]
        if overlap:
            stop = end
        elif future:
            stop = min(duration, end + 2, (end + min(future)) / 2)
        else:
            stop = min(duration, end + 0.25)
        rows.append(
            {
                "id": len(rows),
                "start": start,
                "end": end,
                "speech_end": end,
                "source_audio_start": start,
                "source_audio_end": stop,
                "speaker": span["speaker"],
                "orig_text": "",
                "words": [],
                "alignment_granularity": "segment",
                "timing_source": "diarizen_full",
                "segment_timing_needs_review": True,
                "alignment_needs_review": True,
                "speaker_needs_review": overlap,
                "speaker_fallback_reason": "source_overlap" if overlap else None,
                "boundary_provenance": [],
                "boundary_review_reasons": ["diarizen_segment_timing_requires_review"],
            }
        )
    annotate_overlaps(rows, spans)
    return rows


def _ensure_windows_cuda_dlls() -> None:
    """Register PyTorch's bundled CUDA/cuDNN DLLs so CTranslate2 finds cublas64_12/cudnn64_9 on Windows."""
    import os
    from pathlib import Path

    if os.name != "nt":
        return
    try:
        import torch  # noqa: F401
    except ImportError:
        return
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    if not torch_lib.is_dir():
        return
    if hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(str(torch_lib))
        except OSError:
            pass
    current_path = os.environ.get("PATH", "")
    lib_str = str(torch_lib)
    if lib_str.lower() not in current_path.lower():
        os.environ["PATH"] = f"{lib_str}{os.pathsep}{current_path}" if current_path else lib_str


def transcribe_clips(
    audio, rows, *, model_name="large-v3", device="cpu", compute_type="int8", language=None, factory=None
):
    """Whisper text only. No WhisperX/SaT/VAD, resegmentation or invented words."""
    if factory is None:
        if str(device).startswith("cuda"):
            _ensure_windows_cuda_dlls()
        from faster_whisper import WhisperModel

        factory = WhisperModel
    model = factory(model_name, device=device, compute_type=compute_type, local_files_only=True)
    languages = []
    for row in rows:
        first, last = round(row["source_audio_start"] * 16000), round(row["source_audio_end"] * 16000)
        clip = audio[first:last]
        if len(clip) == 0:
            raise ValueError("Empty DiariZen clip")
        segments, info = model.transcribe(
            clip, language=language, vad_filter=False, word_timestamps=False, condition_on_previous_text=False
        )
        parts = list(segments)
        row["orig_text"] = "".join(part.text for part in parts).strip()
        languages.append(info.language)
        # Timestamp/text disagreement is a review signal, never move activity.
        reasons = row.setdefault("training_exclusion_reasons", [])
        if not row["orig_text"]:
            reasons.append("asr_empty_text")
        if any(not math.isfinite(p.end) or p.end > row["speech_end"] - row["start"] + 0.05 for p in parts):
            reasons.append("asr_extends_beyond_diarizen_speech")
        # Segment-level timing still needs human confirmation before training.
        if reasons:
            row["training_excluded"] = True
    from collections import Counter

    return language or (Counter(languages).most_common(1)[0][0] if languages else "")
