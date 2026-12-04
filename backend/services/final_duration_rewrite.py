"""Final dialogue-bound duration rewrite policy."""

from openai import OpenAI

from backend.agent.final_prompts import DURATION_REFLECTION_PROMPT
from backend.schemas import ProjectScript, Segment, SegmentDurationCheck
from backend.services.final_translation import DialogueContext, complete_dialogue


def rewrite_overflow(
    client: OpenAI, script: ProjectScript, segments: dict[int, Segment], checks: list[SegmentDurationCheck]
) -> dict[int, str]:
    """让 LLM 按实际偏差改写：太长则精简，太短则自然补足衔接。"""
    context = DialogueContext(script.model_copy(update={"segments": list(segments.values())}))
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
