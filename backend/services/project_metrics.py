"""Project quality dashboard metrics: segmentation, duration fit, audio health, references."""
from __future__ import annotations

import statistics
import time
from pathlib import Path

from backend import config
from backend.agent.tools import inspect_project_quality, load_project_script
from backend.schemas import ProjectMetricsResponse


def _percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)
    def at(q: float) -> float:
        return round(ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1)))], 3)
    return {"p10": at(0.1), "p50": at(0.5), "p90": at(0.9), "max": round(ordered[-1], 3)}


def compute_project_metrics(project_id: str) -> ProjectMetricsResponse:
    script = load_project_script(project_id)
    segments = sorted(script.segments, key=lambda seg: (seg.start, seg.id))
    durations = [seg.end - seg.start for seg in segments]
    from workers.moss_segmentation import (
        CHAINED_TIMESTAMP_TOLERANCE,
        MAX_MOSS_SEGMENT_SECONDS,
        MID_SENTENCE_MERGE_MAX_GAP_SECONDS,
        SEGMENT_QUALITY_THRESHOLDS,
        SHORT_SEGMENT_SECONDS,
        TINY_DURATION_SECONDS,
        is_mid_sentence_break,
    )

    chained = sum(
        1 for left, right in zip(segments, segments[1:])
        if abs(left.end - right.start) <= CHAINED_TIMESTAMP_TOLERANCE
    )
    mid_sentence_breaks = sum(
        1
        for left, right in zip(segments, segments[1:])
        if left.speaker == right.speaker
        and left.speaker not in {"", "UNKNOWN"}
        and (right.start - left.end) <= MID_SENTENCE_MERGE_MAX_GAP_SECONDS
        and is_mid_sentence_break(left.orig_text)
    )

    segmentation = {
        "count": len(segments),
        "overlong_count": sum(1 for d in durations if d > MAX_MOSS_SEGMENT_SECONDS),
        "short_count": sum(1 for d in durations if d < SHORT_SEGMENT_SECONDS),
        "tiny_count": sum(1 for d in durations if d < TINY_DURATION_SECONDS),
        "mid_sentence_break_count": mid_sentence_breaks,
        "duration_seconds": _percentiles(durations),
        "chained_boundary_ratio": round(chained / max(1, len(segments) - 1), 3),
        "speakers": len(script.characters),
        "thresholds": dict(SEGMENT_QUALITY_THRESHOLDS),
        "needs_review": {
            "speaker": sum(1 for seg in segments if seg.speaker_needs_review),
            "timing": sum(1 for seg in segments if seg.segment_timing_needs_review),
            "alignment": sum(1 for seg in segments if seg.alignment_needs_review),
        },
    }

    fills: list[float] = []
    speeds: list[float] = []
    overflow = underflow = 0
    for seg in segments:
        if seg.keep_original or seg.actual_duration is None:
            continue
        slot = max(0.05, seg.end - seg.start)
        fill = seg.actual_duration / slot
        fills.append(fill)
        if fill > config.DURATION_OVERFLOW_RATIO:
            overflow += 1
        elif slot >= 1.0 and fill < config.DURATION_UNDERFLOW_RATIO and slot - seg.actual_duration >= 1.15:
            underflow += 1
        if seg.applied_speed_factor:
            speeds.append(seg.applied_speed_factor)
    duration_fit = {
        "synthesized": len(fills),
        "fill_ratio": _percentiles(fills),
        "overflow_count": overflow,
        "underflow_count": underflow,
        "speed_factor": _percentiles(speeds),
        "slowed_count": sum(1 for v in speeds if v < 0.97),
        "sped_count": sum(1 for v in speeds if v > 1.03),
    }

    from backend.services.tts_client import wav_edge_activity_metrics

    leads, tails, internals, actives = [], [], [], []
    anomalies = 0
    vocals = None
    if script.media.vocals_wav:
        try:
            candidate = config.resolve_media_path(script.media.vocals_wav)
            if candidate.is_file():
                vocals = candidate
        except ValueError:
            vocals = None
    for seg in segments:
        if not seg.tts_wav or seg.status != "ready" or seg.keep_original:
            continue
        try:
            wav = config.resolve_media_path(seg.tts_wav)
        except ValueError:
            continue
        metrics = wav_edge_activity_metrics(wav)
        if metrics is None:
            continue
        lead, tail, active, internal = metrics
        leads.append(lead); tails.append(tail); internals.append(internal); actives.append(active)
        if lead > 0.42 or tail > 0.50 or internal > config.SYNTH_INTERNAL_SILENCE_MAX_SECONDS or (
            (seg.actual_duration or 0) >= 1.3 and active < 0.35
        ):
            anomalies += 1
    audio_health = {
        "measured": len(leads),
        "lead_silence": _percentiles(leads),
        "tail_silence": _percentiles(tails),
        "internal_silence": _percentiles(internals),
        "active_ratio": _percentiles(actives),
        "anomaly_count": anomalies,
    }

    # 观感指标：区分「真实提前说完」（源音频本槽还在说而配音已结束）与
    # 「自然留白」（源音频此处本来安静 / 跨槽间隔），后者不是缺陷。
    source_gaps = {
        "big_gap_count": 0,
        "true_early_finish_count": 0,
        "natural_gap_count": 0,
        "early_finish_seconds": {},
    }
    if vocals is not None:
        from workers.moss_segmentation import _read_mono_envelope, _speech_threshold

        envelope, hop, _ = _read_mono_envelope(vocals)
        thresh = _speech_threshold(envelope)
        if envelope and thresh is not None:
            def _active_sec(a: float, b: float) -> float:
                lo = max(0, int(a / hop))
                hi = min(len(envelope), int(b / hop))
                return sum(1 for v in envelope[lo:hi] if v >= thresh) * hop

            big = early = 0
            deficits: list[float] = []
            for index, seg in enumerate(segments):
                if seg.keep_original or seg.actual_duration is None:
                    continue
                nxt = segments[index + 1].start if index + 1 < len(segments) else script.media.duration
                gap = nxt - (seg.start + seg.actual_duration)
                if gap <= 2.5:
                    continue
                big += 1
                gap_active = _active_sec(seg.start + seg.actual_duration, nxt)
                deficit = _active_sec(seg.start, seg.end) - seg.actual_duration
                if gap_active >= 0.5 and deficit > 0.8:
                    early += 1
                    deficits.append(round(deficit, 3))
            source_gaps = {
                "big_gap_count": big,
                "true_early_finish_count": early,
                "natural_gap_count": big - early,
                "early_finish_seconds": _percentiles(deficits),
            }

    references = {}
    for spk, character in script.characters.items():
        refs = character.emotion_refs or {}
        references[spk] = {
            "display_name": character.display_name,
            "segments": sum(1 for seg in segments if seg.speaker == spk),
            "configured_emotions": sorted(
                emo for emo, ref in refs.items() if ref and ref.wav and ref.text.strip()
            ),
            "finetuned": bool(character.gpt_weights or character.sovits_weights),
        }

    report = inspect_project_quality(project_id)
    issues = {
        "issue_count": report["issue_count"],
        "code_counts": report["code_counts"],
        "high_severity": sum(1 for item in report["issues"] if item["severity"] == "high"),
    }
    return ProjectMetricsResponse(
        project_id=project_id,
        generated_at=time.time(),
        segment_count=len(segments),
        duration=script.media.duration,
        segmentation=segmentation,
        duration_fit=duration_fit,
        audio_health=audio_health,
        source_gaps=source_gaps,
        references=references,
        issues=issues,
    )
