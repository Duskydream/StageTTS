"""Audio slicing and cross-window speaker/segment stitching for fair Omni evaluation."""

from __future__ import annotations

import io
import math
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment
from scipy.signal import resample_poly

from experiments.harness.schema import CanonicalSegment


@dataclass(frozen=True)
class AudioWindow:
    index: int
    start: float
    end: float
    duration: float
    sample_rate: int
    wav_bytes: bytes


def _encode_pcm16_wav(samples: np.ndarray, sample_rate: int) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def slice_audio_windows(
    audio_path: Path,
    *,
    window_seconds: float = 90.0,
    overlap_seconds: float = 10.0,
    target_sr: int = 16000,
) -> list[AudioWindow]:
    """Read audio, convert to mono target_sr PCM16 WAV chunks over sliding windows."""
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")
    if overlap_seconds < 0 or overlap_seconds >= window_seconds:
        raise ValueError("overlap_seconds must satisfy 0 <= overlap < window_seconds")

    data, src_sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    if mono.size == 0:
        return []

    if src_sr != target_sr:
        gcd = math.gcd(int(src_sr), int(target_sr))
        up = int(target_sr) // gcd
        down = int(src_sr) // gcd
        mono = resample_poly(mono, up, down).astype(np.float32, copy=False)

    total_sec = len(mono) / float(target_sr)
    if total_sec <= window_seconds:
        return [
            AudioWindow(
                index=0,
                start=0.0,
                end=round(total_sec, 3),
                duration=round(total_sec, 3),
                sample_rate=target_sr,
                wav_bytes=_encode_pcm16_wav(mono, target_sr),
            )
        ]

    stride_sec = window_seconds - overlap_seconds
    windows: list[AudioWindow] = []
    start_sec = 0.0
    idx = 0
    while start_sec < total_sec - 1e-3:
        end_sec = min(total_sec, start_sec + window_seconds)
        i0 = max(0, int(round(start_sec * target_sr)))
        i1 = min(len(mono), int(round(end_sec * target_sr)))
        if i1 - i0 <= int(0.1 * target_sr):
            break
        windows.append(
            AudioWindow(
                index=idx,
                start=round(start_sec, 3),
                end=round(end_sec, 3),
                duration=round((i1 - i0) / float(target_sr), 3),
                sample_rate=target_sr,
                wav_bytes=_encode_pcm16_wav(mono[i0:i1], target_sr),
            )
        )
        if end_sec >= total_sec - 1e-3:
            break
        start_sec += stride_sec
        idx += 1
    return windows


def _interval_overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _match_overlap_speakers(
    prev_segs: list[CanonicalSegment],
    curr_segs: list[CanonicalSegment],
    overlap_start: float,
    overlap_end: float,
    existing_globals: set[str],
) -> dict[str, str]:
    """Align local speaker labels from current window onto global IDs using overlap IoU."""
    prev_in = [s for s in prev_segs if s.end > overlap_start and s.start < overlap_end]
    curr_in = [s for s in curr_segs if s.end > overlap_start and s.start < overlap_end]

    prev_labels = sorted({s.speaker for s in prev_in})
    curr_labels = sorted({s.speaker for s in curr_in})
    mapping: dict[str, str] = {}

    if prev_labels and curr_labels:
        scores = np.zeros((len(curr_labels), len(prev_labels)), dtype=np.float64)
        for ci, clab in enumerate(curr_labels):
            c_list = [s for s in curr_in if s.speaker == clab]
            for pi, plab in enumerate(prev_labels):
                p_list = [s for s in prev_in if s.speaker == plab]
                ov = sum(_interval_overlap(c.start, c.end, p.start, p.end) for c in c_list for p in p_list)
                # Slight bonus if the Omni model already emitted the identical character/speaker label
                bonus = 0.25 if clab == plab else 0.0
                scores[ci, pi] = ov + bonus
        row_ind, col_ind = linear_sum_assignment(-scores)
        for r, c in zip(row_ind, col_ind):
            if scores[r, c] > 0.1:
                mapping[curr_labels[r]] = prev_labels[c]

    all_curr = sorted({s.speaker for s in curr_segs})
    next_idx = len(existing_globals) + 1
    for lab in all_curr:
        if lab in mapping:
            continue
        # If the label is a descriptive name already seen earlier (not generic SPK/SPEAKER_xx), reuse it.
        generic = lab.upper().startswith(("SPEAKER", "SPK", "角色", "说话人"))
        if not generic and lab in existing_globals:
            mapping[lab] = lab
        elif lab not in existing_globals:
            mapping[lab] = lab
            existing_globals.add(lab)
        else:
            candidate = f"SPK_W{next_idx:02d}"
            while candidate in existing_globals:
                next_idx += 1
                candidate = f"SPK_W{next_idx:02d}"
            mapping[lab] = candidate
            existing_globals.add(candidate)
    return mapping


def stitch_window_segments(
    windows: list[tuple[float, float, list[CanonicalSegment]]],
    *,
    overlap_seconds: float = 10.0,
) -> list[CanonicalSegment]:
    """Shift window-local timestamps to global timeline, align speaker IDs, and deduplicate overlaps."""
    if not windows:
        return []

    stitched: list[CanonicalSegment] = []
    seen_globals: set[str] = set()

    for idx, (win_start, win_end, local_segs) in enumerate(windows):
        shifted = [
            CanonicalSegment(
                start=round(max(win_start, win_start + s.start), 3),
                end=round(min(win_end, win_start + s.end), 3),
                speaker=s.speaker,
                text=s.text,
                confidence=s.confidence,
            )
            for s in local_segs
            if (win_start + s.end) > (win_start + s.start)
        ]

        if idx == 0:
            for s in shifted:
                seen_globals.add(s.speaker)
            stitched.extend(shifted)
            continue

        prev_end = windows[idx - 1][1]
        ov_start = win_start
        ov_end = min(win_end, prev_end)
        midpoint = (ov_start + ov_end) / 2.0 if ov_end > ov_start else win_start

        speaker_map = _match_overlap_speakers(stitched, shifted, ov_start, ov_end, seen_globals)
        remapped = [
            s.model_copy(update={"speaker": speaker_map.get(s.speaker, s.speaker)})
            for s in shifted
        ]
        for s in remapped:
            seen_globals.add(s.speaker)

        # Keep pre-midpoint segments from previous stitched track; keep post-midpoint (by midpoint of segment) from new window.
        stitched = [s for s in stitched if ((s.start + s.end) / 2.0) <= midpoint]
        for s in remapped:
            if ((s.start + s.end) / 2.0) > midpoint:
                stitched.append(s)

    stitched.sort(key=lambda s: (s.start, s.end, s.speaker))
    return stitched
