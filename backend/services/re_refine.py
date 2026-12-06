"""Re-run the current acoustic segmentation on an existing project without re-parsing media.

Source text and immutable evidence are preserved; translations are carried over to
children by character offsets. Segments whose time range changed enough to matter
for audio are invalidated; tiny boundary nudges keep their existing WAV.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

from backend import config
from backend.agent.tools import load_project_script, project_task_guard, save_project_script
from backend.schemas import ProjectScript, Segment
from workers.moss_segmentation import _join_text, refine_moss_segments

# Boundary nudges below this keep the existing WAV (tail slack absorbs them).
_AUDIO_INVALIDATE_DELTA_SECONDS = 0.5


@dataclass
class ReRefineResult:
    script: ProjectScript
    before_count: int = 0
    after_count: int = 0
    changed_ids: list[int] = field(default_factory=list)
    new_ids: list[int] = field(default_factory=list)
    invalidated_ids: list[int] = field(default_factory=list)
    chained_timestamps: bool = False
    notes: list[str] = field(default_factory=list)


def _compact(text: str) -> str:
    return "".join((text or "").split())


def _join_target_texts(texts: list[str]) -> str:
    """Concatenate carried translations across merged segments with language-appropriate spacing."""
    joined = ""
    for item in texts:
        piece = (item or "").strip()
        if not piece:
            continue
        joined = _join_text(joined, piece) if joined else piece
    return joined


def _carry_translation(old: Segment, child_text: str, offset: int) -> tuple[str, bool]:
    """Slice the old target text for a child segment.

    Clause-aligned when both texts split into the same number of clauses;
    otherwise proportional with a never-empty fallback. Returns (text, exact).
    """
    old_compact = _compact(old.orig_text)
    child_compact = _compact(child_text)
    if not old_compact or not child_compact:
        return child_text, False
    if child_compact == old_compact:
        return old.target_text, True
    target = old.target_text or ""
    if not target:
        return "", False

    import re as _re
    clause_re = _re.compile(r"[^。！？；.!?;]+[。！？；.!?;]*")
    old_clauses = [m.group(0) for m in clause_re.finditer(old.orig_text) if _compact(m.group(0))]
    tgt_clauses = [m.group(0) for m in clause_re.finditer(target) if _compact(m.group(0))]
    child_norm = _compact(child_text)
    # Exact clause carry when the child matches a unique old clause and the
    # clause counts line up (translation preserved every clause).
    if len(old_clauses) == len(tgt_clauses):
        matches = [i for i, c in enumerate(old_clauses) if _compact(c) == child_norm]
        if len(matches) == 1:
            piece = tgt_clauses[matches[0]].strip()
            if piece:
                return piece, False
    # Multi-clause child: contiguous span match.
    child_clauses = [_compact(m.group(0)) for m in clause_re.finditer(child_text) if _compact(m.group(0))]
    if len(old_clauses) == len(tgt_clauses) and len(child_clauses) > 1:
        old_norm = [_compact(c) for c in old_clauses]
        for start in range(len(old_norm) - len(child_clauses) + 1):
            if old_norm[start:start + len(child_clauses)] == child_clauses:
                piece = "".join(tgt_clauses[start:start + len(child_clauses)]).strip()
                if piece:
                    return piece, False

    total = len(old_compact)
    left = offset / total
    right = (offset + len(child_compact)) / total
    a = round(len(target) * left)
    b = round(len(target) * right)
    piece = target[a:max(a + 1, b)].strip()
    if not piece:
        piece = target.strip()
    return piece, False


def re_refine_project(project_id: str, *, dry_run: bool = False) -> ReRefineResult:
    """Rebuild segments from immutable evidence with the latest segmentation algorithm."""
    with project_task_guard(project_id):
        script = load_project_script(project_id)
        if script.parse_backend == "whisperx_diarizen":
            raise ValueError("此项目使用 WhisperX + SaT 切分，请从该解析路线重跑以保留时间锚和角色证据。")
        result = ReRefineResult(script=script, before_count=len(script.segments))
        if not script.segments:
            result.notes.append("项目没有片段，无需重切。")
            return result
        vocals_path: Path | None = None
        if script.media.vocals_wav:
            try:
                candidate = config.resolve_media_path(script.media.vocals_wav)
                if candidate.is_file():
                    vocals_path = candidate
            except ValueError:
                vocals_path = None
        if vocals_path is None:
            raise ValueError("项目缺少可用人声轨，无法按声学重切。请先完成解析。")

        # Rebuild raw candidates from immutable source utterances when available,
        # so previously merged/split edits do not compound; fall back to segments.
        utterances = script.evidence.source_utterances if script.evidence else []
        old_segments = sorted(script.segments, key=lambda seg: (seg.start, seg.id))
        raw: list[dict] = []
        provenance: list[Segment | None] = []
        if utterances:
            for utt in utterances:
                if utt.start is None or utt.end is None or utt.end <= utt.start or not utt.text.strip():
                    continue
                # Recover the speaker from the segment overlapping this utterance.
                owner = next(
                    (seg for seg in old_segments
                     if seg.start < utt.end and seg.end > utt.start and _compact(seg.orig_text)
                     and (_compact(utt.text) in _compact(seg.orig_text) or _compact(seg.orig_text) in _compact(utt.text))),
                    None,
                )
                if owner is None:
                    owner = max(
                        (seg for seg in old_segments if seg.start < utt.end and seg.end > utt.start),
                        key=lambda seg: min(seg.end, utt.end) - max(seg.start, utt.start),
                        default=None,
                    )
                speaker = owner.speaker if owner else "UNKNOWN"
                raw.append({
                    "start": utt.start, "end": utt.end, "orig_text": utt.text,
                    "speaker": speaker, "words": [],
                    "alignment_granularity": "segment", "timing_source": "moss_joint_generated",
                    "alignment_needs_review": True, "segment_timing_needs_review": True,
                    "speaker_needs_review": owner.speaker_needs_review if owner else True,
                    "speaker_fallback_reason": owner.speaker_fallback_reason if owner else None,
                })
                provenance.append(owner)
        else:
            for seg in old_segments:
                raw.append({
                    "start": seg.start, "end": seg.end, "orig_text": seg.orig_text,
                    "speaker": seg.speaker, "words": [],
                    "alignment_granularity": seg.alignment_granularity,
                    "timing_source": seg.timing_source,
                    "alignment_needs_review": seg.alignment_needs_review,
                    "segment_timing_needs_review": seg.segment_timing_needs_review,
                    "speaker_needs_review": seg.speaker_needs_review,
                    "speaker_fallback_reason": seg.speaker_fallback_reason,
                })
                provenance.append(seg)
        if not raw:
            result.notes.append("没有可用的源句段证据，保持现状。")
            return result

        refined = refine_moss_segments(raw, vocals_path, duration=script.media.duration)
        result.chained_timestamps = any(
            "moss_chained_timestamps_acoustic_refit" in (row.get("boundary_review_reasons") or [])
            for row in refined
        )

        # Map each refined row back to source segments for translation carry-over.
        def find_owners(row: dict) -> tuple[list[Segment], int]:
            row_text = _compact(row["orig_text"])
            best: Segment | None = None
            best_offset = 0
            for seg in old_segments:
                if seg.speaker != row["speaker"]:
                    continue
                compact = _compact(seg.orig_text)
                idx = compact.find(row_text)
                if idx >= 0 and (best is None or len(compact) < len(_compact(best.orig_text))):
                    best, best_offset = seg, idx
            if best is not None:
                return [best], best_offset
            # Many-to-one merge: collect all overlapping same-speaker segments in order.
            contributors = [
                seg for seg in old_segments
                if seg.speaker == row["speaker"]
                and seg.start < row["end"] - 0.05
                and seg.end > row["start"] + 0.05
            ]
            contributors.sort(key=lambda seg: (seg.start, seg.id))
            if contributors:
                return contributors, 0
            fallback = max(
                (seg for seg in old_segments if seg.start < row["end"] and seg.end > row["start"]),
                key=lambda seg: min(seg.end, row["end"]) - max(seg.start, row["start"]),
                default=None,
            )
            return ([fallback], 0) if fallback is not None else ([], 0)

        max_id = max((seg.id for seg in old_segments), default=-1)
        new_segments: list[Segment] = []
        used_old: set[int] = set()
        for row in refined:
            contributors, offset = find_owners(row)
            if len(contributors) > 1:
                owner = contributors[0]
                target = _join_target_texts([c.target_text for c in contributors])
                exact = False
            elif len(contributors) == 1:
                owner = contributors[0]
                target, exact = _carry_translation(owner, row["orig_text"], offset)
            else:
                owner = None
                target, exact = "", False
            reuse_id = owner is not None and owner.id not in used_old and exact
            if reuse_id:
                seg_id = owner.id
                used_old.add(seg_id)
            else:
                max_id += 1
                seg_id = max_id
                result.new_ids.append(seg_id)
            base = owner if owner is not None else None
            seg = Segment(
                id=seg_id,
                start=round(float(row["start"]), 3),
                end=round(float(row["end"]), 3),
                speaker=row["speaker"],
                orig_text=row["orig_text"],
                target_text=target or (base.target_text if base and exact else ""),
                target_lang=base.target_lang if base else "zh",
                emotion=base.emotion if base else "neutral",
                action=base.action if base else "idle",
                keep_original=base.keep_original if base else False,
                speed_factor=base.speed_factor if base else 1.0,
                alignment_granularity=row.get("alignment_granularity", "segment"),
                timing_source=row.get("timing_source", "unknown"),
                segment_timing_needs_review=True,
                alignment_needs_review=True,
                speaker_needs_review=(base.speaker_needs_review if base else True) or row["speaker"] == "UNKNOWN",
                speaker_fallback_reason=row.get("speaker_fallback_reason"),
                boundary_review_reasons=list(row.get("boundary_review_reasons") or []),
            )
            # Carry audio only when the slot barely moved and text is unchanged.
            if (
                base is not None and exact and base.status == "ready" and base.tts_wav
                and abs(seg.start - base.start) <= _AUDIO_INVALIDATE_DELTA_SECONDS
                and abs(seg.end - base.end) <= _AUDIO_INVALIDATE_DELTA_SECONDS
                and seg.target_text == base.target_text
            ):
                seg.tts_wav = base.tts_wav
                seg.actual_duration = base.actual_duration
                seg.applied_speed_factor = base.applied_speed_factor
                seg.status = "ready"
            else:
                seg.invalidate_audio()
                if not seg.keep_original:
                    result.invalidated_ids.append(seg.id)
            if base is None or not exact or abs(seg.start - base.start) > 0.02 or abs(seg.end - base.end) > 0.02:
                result.changed_ids.append(seg.id)
            new_segments.append(seg)

        new_segments.sort(key=lambda seg: (seg.start, seg.id))
        _relink_evidence(script, new_segments, old_segments)
        result.after_count = len(new_segments)
        if dry_run:
            result.notes.append("dry-run：未写盘。")
            preview = script.model_copy(deep=True)
            preview.segments = new_segments
            result.script = preview
            return result
        script.segments = new_segments
        save_project_script(script)
        result.script = load_project_script(project_id)
        if result.chained_timestamps:
            result.notes.append("检测到 MOSS 链式时间戳（end≈下一句 start），已按声学包络重锚定并裁剪尾部静音。")
        return result


def _relink_evidence(
    script: ProjectScript, new_segments: list[Segment], old_segments: list[Segment]
) -> None:
    """Rebuild editable-unit links after re-segmentation; immutable source stays untouched."""
    script.segments = new_segments
    if script.evidence is None:
        return
    from backend.schemas import PerformanceUnit, TranslationUnit

    evidence = script.evidence
    tokens = evidence.source_tokens
    turns = evidence.source_turns
    units: list[TranslationUnit] = []
    performances: list[PerformanceUnit] = []
    for seg in new_segments:
        token_ids = [
            tok.id for tok in tokens
            if tok.start is not None and tok.end is not None
            and tok.start < seg.end and tok.end > seg.start
        ]
        if not token_ids:
            # Segment-level MOSS evidence: link utterances whose text matches within window.
            compact = _compact(seg.orig_text)
            for utt in evidence.source_utterances:
                in_window = (
                    utt.start is None
                    or utt.end is None
                    or (utt.start < seg.end + 0.25 and utt.end > seg.start - 0.25)
                )
                utt_compact = _compact(utt.text)
                if in_window and compact and utt_compact and (
                    utt_compact == compact or compact in utt_compact or utt_compact in compact
                ):
                    token_ids.extend(t for t in utt.source_token_ids if t not in token_ids)
        turn_ids = [t.id for t in turns if t.start < seg.end and t.end > seg.start]
        unit_id = f"translation_re_refine_{seg.id}"
        perf_id = f"performance_re_refine_{seg.id}"
        units.append(TranslationUnit(
            id=unit_id, source_turn_ids=turn_ids, source_token_ids=token_ids,
            segment_ids=[seg.id], source_text=seg.orig_text,
        ))
        performances.append(PerformanceUnit(
            id=perf_id, translation_unit_ids=[unit_id], source_turn_ids=turn_ids,
            segment_ids=[seg.id],
        ))
        seg.source_token_ids = token_ids
        seg.source_turn_ids = turn_ids
        seg.translation_unit_ids = [unit_id]
        seg.performance_unit_ids = [perf_id]
    evidence.translation_units = units
    evidence.performance_units = performances


def effective_speech_window(seg: Segment, vocals_path: Path | None) -> tuple[float, float]:
    """Return (speech_start_offset, speech_end) inside the slot from the energy envelope.

    Used to align duration QA with the real speech window instead of a slot
    inflated by leading/trailing silence. Falls back to the full slot.
    """
    slot_start, slot_end = seg.start, seg.end
    if vocals_path is None or not vocals_path.is_file():
        return slot_start, slot_end
    from workers.moss_segmentation import _read_mono_envelope, _speech_threshold

    envelope, hop, wav_dur = _read_mono_envelope(vocals_path)
    thresh = _speech_threshold(envelope)
    if not envelope or thresh is None:
        return slot_start, slot_end
    lo = max(0, int(slot_start / hop))
    hi = min(len(envelope), int(slot_end / hop))
    active = [idx for idx in range(lo, hi) if envelope[idx] >= thresh]
    if not active:
        return slot_start, slot_end
    speech_start = max(slot_start, active[0] * hop - 0.06)
    speech_end = min(slot_end, (active[-1] + 1) * hop + 0.12)
    if speech_end - speech_start < 0.4:
        return slot_start, slot_end
    return round(speech_start, 3), round(speech_end, 3)
