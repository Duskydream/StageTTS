"""配音时长质检、双向改写重配与最终试听 WAV 调速。"""

from __future__ import annotations

import tempfile
from pathlib import Path

from openai import OpenAI, OpenAIError

from backend import config
from backend.agent.prompts import DURATION_REFLECTION_PROMPT
from backend.schemas import ProjectScript, Segment, SegmentDurationCheck
from backend.services.media_mixer import apply_gentle_tempo
from backend.services.translation import (
    DialogueContext,
    LLMNotConfiguredError,
    complete_dialogue,
    create_director_client,
    create_openai_client,
)
from backend.services.speech_loudness import match_wav_to_source_rms
from backend.services.tts_client import measure_wav_duration, synthesize_segments_grouped


def compute_tail_slack_map(
    ordered: list[Segment], timeline_duration: float | None = None
) -> dict[int, float]:
    """为句尾留有充足空白槽的片段计算安全的尾音宽限时长（不侵入下一句或全片边界）。

    极短句（TTS 有最小发音时长）保底 0.25s 宽限，避免 0.6s 槽位宽限几乎为 0。
    """
    slacks: dict[int, float] = {}
    guard = 0.12
    for idx, seg in enumerate(ordered):
        slot = max(0.05, seg.end - seg.start)
        next_seg = ordered[idx + 1] if idx + 1 < len(ordered) else None
        raw_gap = next_seg.start - seg.end if next_seg is not None else 999.0
        if timeline_duration is not None and timeline_duration > 0:
            raw_gap = min(raw_gap, timeline_duration - seg.end)
        usable_gap = max(0.0, raw_gap - guard)
        allowance = min(config.DUB_TAIL_ALLOWANCE_SECONDS, max(config.DUB_TAIL_MIN_ALLOWANCE_SECONDS, slot * 0.22))
        slacks[seg.id] = round(min(allowance, usable_gap), 3)
    return slacks


def _check_duration(
    seg: Segment, *, tail_slack: float = 0.0, speech_window: tuple[float, float, float] | None = None
) -> SegmentDurationCheck | None:
    """判断片段是否显著偏离原时间槽。

    - too_long：actual > max(slot * 1.15, slot + tail_slack)
    - too_short：以源音频真实发声时长（active_seconds）为基准——配音明显短于
      原声还在说的时段才补词/减速；源音频本来就安静的尾部留白不算偏短。
    """
    if seg.speech_cue is not None:
        slot = max(0.05, seg.dub_end - seg.dub_start)
        speech_duration = seg.speech_cue.speech_end - seg.dub_start
        actual = seg.actual_duration
        if actual is None:
            return None
        fill = round(actual / slot, 3)
        overflow = actual > seg.dub_end - seg.dub_start + 1e-6
        if overflow:
            state = "too_long"
        elif (actual < speech_duration * 0.80
              and speech_duration >= config.MIN_DURATION_REFLECTION_SECONDS):
            state = "too_short"
            slot = speech_duration
            fill = round(actual / slot, 3)
        else:
            return None
        return SegmentDurationCheck(
            segment_id=seg.id,
            slot_duration=round(slot, 3),
            actual_duration=actual,
            fill_ratio=fill,
            duration_state=state,
            overflow_ratio=fill,
            overflow_seconds=round(actual - slot, 3),
            needs_reflection=True,
        )

    slot = max(0.05, seg.end - seg.start)
    actual = seg.actual_duration
    if actual is None:
        return None
    # 极短槽位：TTS 存在最小发音时长，文本改写无法解决，交给尾音宽限与导出贴合。
    if slot < config.SHORT_SLOT_NO_REFLECT_SECONDS:
        if tail_slack > 0 and actual <= slot + tail_slack:
            return None
        if actual > slot * config.DURATION_OVERFLOW_RATIO:
            return SegmentDurationCheck(
                segment_id=seg.id,
                slot_duration=round(slot, 3),
                actual_duration=actual,
                fill_ratio=round(actual / slot, 3),
                duration_state="too_long",
                overflow_ratio=round(actual / slot, 3),
                overflow_seconds=round(actual - slot, 3),
                needs_reflection=False,
            )
        return None
    # 欠长基准：源音频真实发声时长（含合理气口余量），而非被静音撑大的整槽。
    if speech_window is not None:
        active_sec = speech_window[2]
        target = min(slot, max(0.4, active_sec * 1.08))
    else:
        target = slot
    fill = round(actual / slot, 3)
    target_fill = actual / target
    gap = target - actual
    if fill > config.DURATION_OVERFLOW_RATIO:
        if tail_slack > 0 and actual <= slot + tail_slack:
            return None
        state = "too_long"
    elif target >= config.MIN_DURATION_REFLECTION_SECONDS and (
        target_fill < 0.58 or (target_fill < config.DURATION_UNDERFLOW_RATIO and gap >= config.MIN_UNDERFLOW_GAP_SECONDS)
    ):
        state = "too_short"
    else:
        return None
    return SegmentDurationCheck(
        segment_id=seg.id,
        slot_duration=round(slot, 3),
        actual_duration=actual,
        fill_ratio=fill,
        duration_state=state,
        overflow_ratio=fill,
        overflow_seconds=round(actual - slot, 3),
        needs_reflection=True,
    )


def _speech_window_map(script: ProjectScript) -> dict[int, tuple[float, float, float]]:
    """Cache one envelope read; per segment return (speech_start, speech_end, active_seconds).

    active_seconds is the真实发声时长（剔除句内停顿），用于判断配音是否填满了
    源音频还在说话的时段，而不是被静音撑大的整槽。
    """
    vocals = None
    if script.media.vocals_wav:
        try:
            candidate = config.resolve_media_path(script.media.vocals_wav)
            if candidate.is_file():
                vocals = candidate
        except ValueError:
            vocals = None
    if vocals is None:
        return {}
    from workers.moss_segmentation import _read_mono_envelope, _speech_threshold

    envelope, hop, _ = _read_mono_envelope(vocals)
    thresh = _speech_threshold(envelope)
    if not envelope or thresh is None:
        return {}
    windows: dict[int, tuple[float, float, float]] = {}
    for seg in script.segments:
        lo = max(0, int(seg.start / hop))
        hi = min(len(envelope), int(seg.end / hop))
        active = [idx for idx in range(lo, hi) if envelope[idx] >= thresh]
        if not active:
            continue
        start = max(seg.start, active[0] * hop - 0.06)
        end = min(seg.end, (active[-1] + 1) * hop + 0.12)
        active_sec = len(active) * hop
        if end - start >= 0.4:
            windows[seg.id] = (round(start, 3), round(end, 3), round(active_sec, 3))
    return windows


def _resolve_reflection_client() -> OpenAI:
    primary = create_openai_client()
    # Keep unit tests that patch `synthesis.create_openai_client` with mocks isolated.
    if isinstance(primary, OpenAI):
        return create_director_client(primary)
    return primary


def _rewrite_overflow(
    client: OpenAI, script: ProjectScript, segments: dict[int, Segment], checks: list[SegmentDurationCheck]
) -> dict[int, str]:
    """让 LLM 按实际偏差改写：太长则精简，太短则自然补足衔接。"""
    if script.parse_backend == "whisperx_diarizen":
        from backend.services.final_duration_rewrite import rewrite_overflow

        return rewrite_overflow(client, script, segments, checks)
    context = DialogueContext(
        script.model_copy(update={"segments": list(segments.values())}),
        show_bible=script.show_bible,
    )
    payload = []
    for check in checks:
        seg = segments[check.segment_id]
        payload.append({
            **context.entry(seg, actual_duration=check.actual_duration),
            "target_text": seg.target_text,
            "duration_state": check.duration_state,
            "fill_ratio": check.fill_ratio,
            "actual_duration_sec": check.actual_duration,
            "overflow_seconds": check.overflow_seconds,
            "constraints": {
                "preserve": "实体、数字、否定、指代、术语必须保留；min_units/max_units 是软约束",
                "too_long": "只删冗余口气词/重复衔接，不删核心信息",
                "too_short": "只自然补足语气和衔接，不编造新事实",
                "glossary": context.script.glossary,
            },
        })
    entries = complete_dialogue(client, DURATION_REFLECTION_PROMPT, context.payload(payload))
    requested = {check.segment_id for check in checks}
    rewrites = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        seg_id, text = entry.get("id"), entry.get("target_text")
        if type(seg_id) is int and seg_id in requested and isinstance(text, str):
            text = text.strip()
            if text and text != segments[seg_id].target_text:
                rewrites[seg_id] = text
    return rewrites


def _apply_extra_tempo(seg: Segment, extra_speed: float, *, longer: bool) -> bool:
    """对成品追加一次不变调变速，复测确认朝目标方向变化后才覆盖写入。"""
    wav_path = config.resolve_media_path(seg.tts_wav)
    before = seg.actual_duration
    with tempfile.TemporaryDirectory(dir=wav_path.parent) as tmp_dir:
        adjusted = apply_gentle_tempo(wav_path, extra_speed, Path(tmp_dir))
        duration = measure_wav_duration(adjusted)
        improved = duration > before if longer else duration < before
        if not improved:
            return False
        source_rms = seg.speech_cue.rms_dbfs if seg.speech_cue else None
        if source_rms is not None:
            match_wav_to_source_rms(adjusted, source_rms)
        adjusted.replace(wav_path)
        seg.tts_source_rms_dbfs = source_rms
        seg.actual_duration = duration
        seg.applied_speed_factor = round((seg.applied_speed_factor or 1.0) * extra_speed, 3)
        return True


def _fit_wav(seg: Segment, check: SegmentDurationCheck) -> None:
    """在不改变用户显式 speed_factor 的前提下，对仍偏离的音频做温和兜底。"""
    if not seg.tts_wav or seg.speed_factor != 1.0:
        return
    speed = seg.applied_speed_factor or 1.0
    if check.duration_state == "too_long":
        extra_speed = round(min(check.fill_ratio, config.MAX_GENTLE_SPEED / speed), 3)
        if extra_speed <= 1.01:
            return
    else:
        minimum_speed = 0.85 if seg.speech_cue is not None else config.MIN_GENTLE_SPEED
        extra_speed = round(max(check.fill_ratio, minimum_speed / speed), 3)
        if extra_speed >= 0.99:
            return
    _apply_extra_tempo(seg, extra_speed, longer=check.duration_state != "too_long")


def _fill_speech_span(seg: Segment, window: tuple[float, float, float] | None, slot: float) -> None:
    """把明显短于源说话区间的配音温和减速，避免整句挤在前半段、尾部大片留白。

    基准是「源还在说的整段区间」（含句内气口），不是剔除停顿后的发声秒数：
    原声节奏本来就包含这些停顿，连续发音的配音应当铺满同一区间。
    """
    if not seg.tts_wav or seg.keep_original or seg.speed_factor != 1.0 or window is None:
        return
    actual = seg.actual_duration
    if actual is None:
        return
    span = min(slot, window[1] - window[0])
    if span < config.FILL_SPAN_MIN_SECONDS or window[2] / span < config.FILL_SPAN_MIN_ACTIVE_RATIO:
        return
    target = span * config.FILL_SPAN_TARGET_RATIO
    speed = seg.applied_speed_factor or 1.0
    extra_speed = round(max(actual / target, config.MIN_GENTLE_SPEED / speed), 3)
    if extra_speed >= 0.985:
        return
    _apply_extra_tempo(seg, extra_speed, longer=True)


def _retry_rewrites(
    script: ProjectScript,
    segments: dict[int, Segment],
    rewrites: dict[int, str],
    state: str,
    errors: list[str],
) -> bool:
    if not rewrites:
        return False
    candidates = {
        seg_id: segments[seg_id].model_copy(update={"target_text": text})
        for seg_id, text in rewrites.items()
    }
    trial = script.model_copy(update={
        "segments": [candidates.get(seg.id, seg) for seg in segments.values()],
    })
    kwargs = {"require_shorter": state == "too_long", "require_longer": state == "too_short"}
    try:
        updated, retry_errors = synthesize_segments_grouped(trial, list(rewrites), **kwargs)
    except RuntimeError as exc:
        ids = ", ".join(f"#{seg_id}" for seg_id in rewrites)
        errors.append(f"片段 {ids} 重配失败，保留上一版配音：{exc}")
        return False
    errors.extend(retry_errors)
    if not updated:
        return False
    segments.update((seg_id, candidates[seg_id]) for seg_id in updated)
    return True


def synthesize_with_duration_check(
    script: ProjectScript, segment_ids: list[int] | None, *, auto_reflect: bool = True
) -> tuple[list[int], list[SegmentDurationCheck], list[str]]:
    synthesized_ids, errors = synthesize_segments_grouped(script, segment_ids)
    segments = {seg.id: seg for seg in script.segments}
    ordered = sorted(script.segments, key=lambda seg: (seg.start, seg.id))
    tail_slacks = compute_tail_slack_map(ordered, script.media.duration)
    # Align the underflow target with the real speech window: a slot inflated by
    # trailing silence must not force needless padding or slowdowns.
    speech_windows = _speech_window_map(script)
    client = None
    if auto_reflect:
        for _ in range(config.MAX_REFLECTION_ROUNDS):
            pending = [
                check for seg_id in synthesized_ids
                if (check := _check_duration(
                    segments[seg_id],
                    tail_slack=tail_slacks.get(seg_id, 0.0),
                    speech_window=speech_windows.get(seg_id),
                )) is not None
                and check.needs_reflection
            ]
            if not pending:
                break
            ids = ", ".join(f"#{check.segment_id}" for check in pending)
            try:
                if client is None:
                    client = (create_openai_client() if script.parse_backend == "whisperx_diarizen"
                              else _resolve_reflection_client())
                rewrites = _rewrite_overflow(client, script, segments, pending)
            except LLMNotConfiguredError:
                errors.append(f"片段 {ids} 未自动改写：未配置 LLM。")
                break
            except (OpenAIError, ValueError, IndexError):
                errors.append(f"片段 {ids} 自动改写失败，保留上一版配音。")
                break
            if not rewrites:
                errors.append(f"片段 {ids} 未取得可用改写，保留上一版配音。")
                break

            grouped: dict[str, dict[int, str]] = {"too_long": {}, "too_short": {}}
            for check in pending:
                text = rewrites.get(check.segment_id)
                if text:
                    grouped[check.duration_state][check.segment_id] = text
            progressed = False
            for state, group in grouped.items():
                progressed |= _retry_rewrites(script, segments, group, state, errors)
            if not progressed:
                break

    script.segments = [segments[seg.id] for seg in script.segments]
    remaining: list[SegmentDurationCheck] = []
    for seg_id in synthesized_ids:
        seg = segments[seg_id]
        slack = tail_slacks.get(seg_id, 0.0)
        window = speech_windows.get(seg_id)
        check = _check_duration(seg, tail_slack=slack, speech_window=window)
        if check is not None:
            try:
                _fit_wav(seg, check)
            except (OSError, RuntimeError, ValueError) as exc:
                errors.append(f"片段 #{seg_id} 自动调速失败：{exc}")
        try:
            _fill_speech_span(seg, window, max(0.05, seg.end - seg.start))
        except (OSError, RuntimeError, ValueError) as exc:
            errors.append(f"片段 #{seg_id} 贴合源说话区间失败：{exc}")
        if final_check := _check_duration(seg, tail_slack=slack, speech_window=window):
            if final_check.needs_reflection:
                remaining.append(final_check)
    return synthesized_ids, remaining, errors
