"""Virtual-stage action catalog and cue compiler.

A ``Segment.action`` is a free-form string in the script, which makes it useless
for driving an avatar. This module gives it three things:

* a **whitelist** of canonical action ids (with Chinese aliases so the LLM or a
  human can write "点头" and still land on ``nod``),
* a **parameter mapping** per renderer (Live2D Cubism parameters / VRM
  expressions), expressed as normalised keyframes ``[t, value]`` with ``t`` in
  ``0..1`` over the action's duration,
* a **cue compiler** that turns the script into a timeline the frontend can play
  without knowing anything about Live2D internals.

The module deliberately does not import ``backend.schemas`` so the schema layer
can import it without a cycle.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence


@dataclass(frozen=True)
class ActionSpec:
    id: str
    label: str
    aliases: tuple[str, ...] = ()
    duration: float = 1.0
    curve: str = "ease_in_out"
    live2d: Mapping[str, Sequence[Sequence[float]]] = field(default_factory=dict)
    vrm_expression: str = "neutral"
    vrm_bone: Mapping[str, Sequence[Sequence[float]]] = field(default_factory=dict)
    intensity: float = 1.0


#: Canonical actions. Parameters names follow Cubism 4 standard ids where
#: possible so a stock model works without a custom mapping.
ACTIONS: dict[str, ActionSpec] = {
    "idle": ActionSpec(
        id="idle",
        label="待机",
        aliases=("待机", "静止", "idle", "stand", "rest"),
        duration=1.0,
        live2d={
            "ParamAngleX": [[0.0, 0.0], [0.5, 0.03], [1.0, 0.0]],
            "ParamAngleY": [[0.0, 0.0], [0.5, -0.03], [1.0, 0.0]],
            "ParamBodyAngleX": [[0.0, 0.0], [0.5, 0.02], [1.0, 0.0]],
        },
        vrm_expression="neutral",
    ),
    "nod": ActionSpec(
        id="nod",
        label="点头",
        aliases=("点头", "点头示意", "nod", "agree"),
        duration=0.85,
        live2d={
            "ParamAngleY": [[0.0, 0.0], [0.25, -0.28], [0.5, 0.06], [0.75, -0.18], [1.0, 0.0]],
        },
        vrm_expression="neutral",
        vrm_bone={"head": [[0.0, 0.0], [0.25, -0.12], [0.5, 0.03], [0.75, -0.08], [1.0, 0.0]]},
    ),
    "shake_head": ActionSpec(
        id="shake_head",
        label="摇头",
        aliases=("摇头", "否定", "shake", "deny"),
        duration=0.9,
        live2d={
            "ParamAngleX": [[0.0, 0.0], [0.25, 0.22], [0.5, -0.22], [0.75, 0.14], [1.0, 0.0]],
        },
        vrm_expression="neutral",
    ),
    "wave": ActionSpec(
        id="wave",
        label="挥手",
        aliases=("挥手", "打招呼", "招手", "wave", "hello"),
        duration=1.4,
        live2d={
            # 头部与躯干
            "ParamAngleZ": [[0.0, 0.2], [0.3, 0.6], [0.5, 0.35], [0.7, 0.6], [1.0, 0.0]],
            "ParamBodyAngleZ": [[0.0, 0.0], [0.3, 0.2], [0.7, 0.2], [1.0, 0.0]],
            # 手臂（全身模型生效；半身模型会自动忽略）
            "ParamArmLA": [[0.0, 0.0], [0.25, 0.9], [0.5, 0.6], [0.75, 0.9], [1.0, 0.0]],
            "ParamArmRA": [[0.0, 0.0], [0.25, 0.5], [0.75, 0.5], [1.0, 0.0]],
            "ParamHandL": [[0.0, 0.0], [0.3, 0.6], [0.6, -0.2], [0.85, 0.6], [1.0, 0.0]],
            # 表情
            "ParamEyeLOpen": [[0.0, 1.0], [0.15, 0.55], [0.4, 1.0]],
            "ParamEyeROpen": [[0.0, 1.0], [0.15, 0.55], [0.4, 1.0]],
        },
        vrm_expression="happy",
        vrm_bone={"arms": [[0.0, 0.0], [0.3, 0.9], [0.7, 0.9], [1.0, 0.0]]},
    ),
    "point": ActionSpec(
        id="point",
        label="指向",
        aliases=("指向", "指", "point", "gesture"),
        duration=1.0,
        live2d={
            "ParamArmRA": [[0.0, 0.0], [0.3, 0.95], [0.8, 0.95], [1.0, 0.0]],
            "ParamHandR": [[0.0, 0.0], [0.4, 0.5], [1.0, 0.0]],
            "ParamBodyAngleX": [[0.0, 0.0], [0.35, -0.15], [1.0, 0.0]],
            "ParamAngleZ": [[0.0, 0.0], [0.35, -0.4], [1.0, 0.0]],
        },
        vrm_expression="neutral",
    ),
    "laugh": ActionSpec(
        id="laugh",
        label="笑",
        aliases=("笑", "大笑", "笑出声", "laugh", "giggle"),
        duration=1.2,
        live2d={
            "ParamMouthForm": [[0.0, 0.0], [0.25, 0.8], [0.75, 0.7], [1.0, 0.0]],
            "ParamEyeLOpen": [[0.0, 1.0], [0.3, 0.35], [0.7, 0.4], [1.0, 1.0]],
            "ParamEyeROpen": [[0.0, 1.0], [0.3, 0.35], [0.7, 0.4], [1.0, 1.0]],
            "ParamAngleY": [[0.0, 0.0], [0.3, 0.12], [0.6, -0.06], [1.0, 0.0]],
        },
        vrm_expression="happy",
    ),
    "cry": ActionSpec(
        id="cry",
        label="哭",
        aliases=("哭", "哭泣", "流泪", "cry", "sob"),
        duration=1.5,
        live2d={
            "ParamMouthForm": [[0.0, 0.0], [0.3, -0.7], [0.8, -0.6], [1.0, 0.0]],
            "ParamBrowLY": [[0.0, 0.0], [0.3, -0.5], [1.0, 0.0]],
            "ParamBrowRY": [[0.0, 0.0], [0.3, -0.5], [1.0, 0.0]],
            "ParamEyeLOpen": [[0.0, 1.0], [0.4, 0.45], [1.0, 1.0]],
            "ParamEyeROpen": [[0.0, 1.0], [0.4, 0.45], [1.0, 1.0]],
        },
        vrm_expression="sad",
    ),
    "angry": ActionSpec(
        id="angry",
        label="生气",
        aliases=("生气", "愤怒", "发火", "angry", "rage"),
        duration=1.1,
        live2d={
            "ParamBrowLY": [[0.0, 0.0], [0.2, 0.55], [1.0, 0.0]],
            "ParamBrowRY": [[0.0, 0.0], [0.2, 0.55], [1.0, 0.0]],
            "ParamMouthForm": [[0.0, 0.0], [0.2, -0.6], [1.0, 0.0]],
            "ParamAngleZ": [[0.0, 0.0], [0.2, 0.08], [0.5, -0.08], [1.0, 0.0]],
        },
        vrm_expression="angry",
    ),
    "sigh": ActionSpec(
        id="sigh",
        label="叹气",
        aliases=("叹气", "无奈", "sigh", "helpless"),
        duration=1.3,
        live2d={
            "ParamAngleY": [[0.0, 0.0], [0.4, 0.18], [0.8, 0.12], [1.0, 0.0]],
            "ParamEyeLOpen": [[0.0, 1.0], [0.5, 0.55], [1.0, 1.0]],
            "ParamEyeROpen": [[0.0, 1.0], [0.5, 0.55], [1.0, 1.0]],
            "ParamMouthForm": [[0.0, 0.0], [0.5, -0.35], [1.0, 0.0]],
        },
        vrm_expression="relaxed",
    ),
    "turn_left": ActionSpec(
        id="turn_left",
        label="向左转",
        aliases=("向左转", "左转", "turn_left", "look_left"),
        duration=0.8,
        live2d={"ParamAngleX": [[0.0, 0.0], [0.5, -0.35], [1.0, -0.3]]},
        vrm_expression="neutral",
    ),
    "turn_right": ActionSpec(
        id="turn_right",
        label="向右转",
        aliases=("向右转", "右转", "turn_right", "look_right"),
        duration=0.8,
        live2d={"ParamAngleX": [[0.0, 0.0], [0.5, 0.35], [1.0, 0.3]]},
        vrm_expression="neutral",
    ),
    "step_back": ActionSpec(
        id="step_back",
        label="后退",
        aliases=("后退", "退后", "step_back", "surprise"),
        duration=0.9,
        live2d={
            "ParamBodyAngleX": [[0.0, 0.0], [0.3, -0.18], [0.8, -0.14], [1.0, 0.0]],
            "ParamEyeLOpen": [[0.0, 1.0], [0.2, 1.4], [1.0, 1.2]],
            "ParamEyeROpen": [[0.0, 1.0], [0.2, 1.4], [1.0, 1.2]],
        },
        vrm_expression="surprised",
    ),
    "bow": ActionSpec(
        id="bow",
        label="鞠躬",
        aliases=("鞠躬", "行礼", "bow"),
        duration=1.2,
        live2d={
            "ParamAngleY": [[0.0, 0.0], [0.35, 0.55], [0.7, 0.5], [1.0, 0.0]],
            "ParamBodyAngleX": [[0.0, 0.0], [0.35, -0.25], [0.7, -0.2], [1.0, 0.0]],
            "ParamEyeLOpen": [[0.0, 1.0], [0.35, 0.4], [0.8, 0.9], [1.0, 1.0]],
            "ParamEyeROpen": [[0.0, 1.0], [0.35, 0.4], [0.8, 0.9], [1.0, 1.0]],
        },
        vrm_expression="neutral",
    ),
    "tilt_left": ActionSpec(
        id="tilt_left",
        label="歪头（左）",
        aliases=("歪头", "偏头", "tilt", "tilt_left"),
        duration=1.0,
        live2d={
            "ParamAngleZ": [[0.0, 0.0], [0.4, 0.55], [0.8, 0.5], [1.0, 0.0]],
            "ParamEyeBallX": [[0.0, 0.0], [0.4, -0.3], [1.0, 0.0]],
        },
        vrm_expression="neutral",
    ),
    "tilt_right": ActionSpec(
        id="tilt_right",
        label="歪头（右）",
        aliases=("tilt_right", "偏头右"),
        duration=1.0,
        live2d={
            "ParamAngleZ": [[0.0, 0.0], [0.4, -0.55], [0.8, -0.5], [1.0, 0.0]],
            "ParamEyeBallX": [[0.0, 0.0], [0.4, 0.3], [1.0, 0.0]],
        },
        vrm_expression="neutral",
    ),
    "look_left": ActionSpec(
        id="look_left",
        label="看向左边",
        aliases=("看左", "向左看", "look_left"),
        duration=0.9,
        live2d={
            "ParamEyeBallX": [[0.0, 0.0], [0.35, -0.7], [0.8, -0.6], [1.0, 0.0]],
            "ParamAngleX": [[0.0, 0.0], [0.35, -0.5], [0.8, -0.4], [1.0, 0.0]],
        },
        vrm_expression="neutral",
    ),
    "look_right": ActionSpec(
        id="look_right",
        label="看向右边",
        aliases=("看右", "向右看", "look_right"),
        duration=0.9,
        live2d={
            "ParamEyeBallX": [[0.0, 0.0], [0.35, 0.7], [0.8, 0.6], [1.0, 0.0]],
            "ParamAngleX": [[0.0, 0.0], [0.35, 0.5], [0.8, 0.4], [1.0, 0.0]],
        },
        vrm_expression="neutral",
    ),
    "surprised": ActionSpec(
        id="surprised",
        label="惊讶",
        aliases=("惊讶", "吃惊", "surprise", "surprised"),
        duration=1.0,
        live2d={
            "ParamEyeLOpen": [[0.0, 1.0], [0.2, 1.6], [0.7, 1.4], [1.0, 1.0]],
            "ParamEyeROpen": [[0.0, 1.0], [0.2, 1.6], [0.7, 1.4], [1.0, 1.0]],
            "ParamBrowLY": [[0.0, 0.0], [0.2, 0.5], [0.8, 0.4], [1.0, 0.0]],
            "ParamBrowRY": [[0.0, 0.0], [0.2, 0.5], [0.8, 0.4], [1.0, 0.0]],
            "ParamMouthOpenY": [[0.0, 0.0], [0.2, 0.7], [0.8, 0.5], [1.0, 0.0]],
            "ParamBodyAngleX": [[0.0, 0.0], [0.25, -0.3], [0.8, -0.2], [1.0, 0.0]],
        },
        vrm_expression="surprised",
    ),
    "think": ActionSpec(
        id="think",
        label="思考",
        aliases=("思考", "想", "think", "ponder"),
        duration=1.6,
        live2d={
            "ParamAngleZ": [[0.0, 0.0], [0.3, -0.4], [0.9, -0.35], [1.0, 0.0]],
            "ParamEyeBallX": [[0.0, 0.0], [0.3, 0.5], [0.8, 0.4], [1.0, 0.0]],
            "ParamEyeBallY": [[0.0, 0.0], [0.3, 0.6], [0.8, 0.5], [1.0, 0.0]],
            "ParamBrowLY": [[0.0, 0.0], [0.3, 0.3], [1.0, 0.0]],
            "ParamBrowRY": [[0.0, 0.0], [0.3, 0.35], [1.0, 0.0]],
            "ParamMouthForm": [[0.0, 0.0], [0.3, -0.25], [1.0, 0.0]],
        },
        vrm_expression="neutral",
    ),
    "clap": ActionSpec(
        id="clap",
        label="鼓掌",
        aliases=("鼓掌", "拍手", "clap"),
        duration=1.4,
        live2d={
            "ParamArmLA": [[0.0, 0.0], [0.2, 0.75], [0.35, 0.5], [0.5, 0.75], [0.65, 0.5], [0.8, 0.75], [1.0, 0.0]],
            "ParamArmRA": [[0.0, 0.0], [0.2, 0.75], [0.35, 0.5], [0.5, 0.75], [0.65, 0.5], [0.8, 0.75], [1.0, 0.0]],
            "ParamMouthForm": [[0.0, 0.0], [0.3, 0.5], [0.9, 0.4], [1.0, 0.0]],
        },
        vrm_expression="happy",
    ),
    "stretch": ActionSpec(
        id="stretch",
        label="伸懒腰",
        aliases=("伸懒腰", "伸展", "stretch"),
        duration=1.8,
        live2d={
            "ParamArmLA": [[0.0, 0.0], [0.35, 0.85], [0.75, 0.85], [1.0, 0.0]],
            "ParamArmRA": [[0.0, 0.0], [0.35, 0.85], [0.75, 0.85], [1.0, 0.0]],
            "ParamBodyAngleX": [[0.0, 0.0], [0.4, 0.2], [0.8, 0.15], [1.0, 0.0]],
            "ParamBreath": [[0.0, 0.0], [0.4, 1.0], [0.7, 0.8], [1.0, 0.0]],
            "ParamEyeLOpen": [[0.0, 1.0], [0.4, 0.3], [0.9, 1.0]],
            "ParamEyeROpen": [[0.0, 1.0], [0.4, 0.3], [0.9, 1.0]],
        },
        vrm_expression="relaxed",
    ),
    "breath": ActionSpec(
        id="breath",
        label="呼吸",
        aliases=("呼吸", "breath", "idle_breath"),
        duration=2.4,
        live2d={
            "ParamBreath": [[0.0, 0.0], [0.5, 1.0], [1.0, 0.0]],
            "ParamAngleY": [[0.0, 0.0], [0.5, -0.05], [1.0, 0.0]],
        },
        vrm_expression="neutral",
    ),
}

#: Static expression offsets per emotion, applied under any action.
EMOTION_PARAMS: dict[str, dict[str, float]] = {
    "neutral": {"ParamBrowLY": 0.0, "ParamBrowRY": 0.0, "ParamMouthForm": 0.0, "ParamEyeLOpen": 1.0, "ParamEyeROpen": 1.0},
    "happy": {"ParamBrowLY": 0.25, "ParamBrowRY": 0.25, "ParamMouthForm": 0.7, "ParamEyeLOpen": 0.85, "ParamEyeROpen": 0.85},
    "angry": {"ParamBrowLY": 0.55, "ParamBrowRY": 0.55, "ParamMouthForm": -0.6, "ParamEyeLOpen": 0.8, "ParamEyeROpen": 0.8},
    "sad": {"ParamBrowLY": -0.45, "ParamBrowRY": -0.45, "ParamMouthForm": -0.5, "ParamEyeLOpen": 0.6, "ParamEyeROpen": 0.6},
    "whisper": {"ParamBrowLY": -0.1, "ParamBrowRY": -0.1, "ParamMouthForm": -0.15, "ParamEyeLOpen": 0.75, "ParamEyeROpen": 0.75},
}

VRM_EMOTIONS = {"neutral": "neutral", "happy": "happy", "angry": "angry", "sad": "sad", "whisper": "relaxed"}

_ALIAS_INDEX: dict[str, str] = {}
for _spec in ACTIONS.values():
    _ALIAS_INDEX[_spec.id.casefold()] = _spec.id
    _ALIAS_INDEX[_spec.label.casefold()] = _spec.id
    for _alias in _spec.aliases:
        _ALIAS_INDEX[_alias.casefold()] = _spec.id


def action_ids() -> list[str]:
    return list(ACTIONS)


def normalise_action(raw: str | None, emotion: str | None = None) -> str | None:
    """Map a free-form action label to a canonical id.

    Returns ``None`` when the label is not in the whitelist, so callers can warn
    instead of silently holding an unusable value. An emotion with no explicit
    action maps to a sensible default so the stage still animates.
    """
    if raw is not None:
        text = str(raw).strip()
        if text:
            key = text.casefold()
            if key in _ALIAS_INDEX:
                return _ALIAS_INDEX[key]
            # 允许 "动作：点头" / "nod(轻)" 这类写法
            for token in _split_tokens(text):
                hit = _ALIAS_INDEX.get(token.casefold())
                if hit:
                    return hit
    return _default_action_for(emotion)


def _split_tokens(text: str) -> list[str]:
    cleaned = text.replace("：", " ").replace(":", " ").replace("（", " ").replace("(", " ")
    cleaned = cleaned.replace("）", " ").replace(")", " ").replace("/", " ").replace("、", " ")
    return [token for token in cleaned.split() if token]


def _default_action_for(emotion: str | None) -> str | None:
    return {
        "neutral": "idle",
        "happy": "laugh",
        "angry": "angry",
        "sad": "cry",
        "whisper": "idle",
    }.get((emotion or "").casefold())


def catalog() -> dict[str, Any]:
    return {
        "actions": [
            {
                "id": spec.id,
                "label": spec.label,
                "aliases": list(spec.aliases),
                "duration": spec.duration,
                "curve": spec.curve,
                "vrm_expression": spec.vrm_expression,
                "params": {name: [list(pair) for pair in track] for name, track in spec.live2d.items()},
            }
            for spec in ACTIONS.values()
        ],
        "emotions": {name: dict(values) for name, values in EMOTION_PARAMS.items()},
        "vrm_emotions": dict(VRM_EMOTIONS),
    }


def mouth_envelope_from_wav(path, fps: int = 25, ceiling: float = 0.92) -> list[float] | None:
    """RMS envelope (0..1) of a dubbed clip, sampled at `fps` for lip sync."""
    try:
        import numpy as np
        import soundfile as sf
    except ImportError:
        return None
    try:
        audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    except (OSError, RuntimeError, ValueError):
        return None
    if audio.size == 0:
        return None
    mono = audio.mean(axis=1)
    step = max(1, int(rate / max(1, fps)))
    frames = len(mono) // step
    if frames < 2:
        return None
    trimmed = mono[: frames * step].reshape(frames, step)
    rms = np.sqrt((trimmed ** 2).mean(axis=1))
    reference = float(np.percentile(rms, 95)) or float(rms.max()) or 1e-9
    values = np.clip(rms / reference, 0.0, 1.0) ** 0.7
    values[values < 0.04] = 0.0
    return [round(float(value) * ceiling, 3) for value in values]


def compile_cues(
    *,
    segments: Iterable[Any],
    mouth_fps: int = 25,
    mouth_provider=None,
) -> list[dict[str, Any]]:
    """Build per-segment stage cues with an optional mouth envelope.

    ``mouth_provider(segment) -> Sequence[float] | None`` returns a 0..1 envelope
    sampled at ``mouth_fps``; when absent the engine keeps the mouth closed.
    """
    cues: list[dict[str, Any]] = []
    for seg in segments:
        start = float(getattr(seg, "start", 0.0) or 0.0)
        end = float(getattr(seg, "end", start) or start)
        emotion = str(getattr(seg, "emotion", "neutral") or "neutral").casefold()
        if emotion not in EMOTION_PARAMS:
            emotion = "neutral"
        action = normalise_action(getattr(seg, "action", None), emotion)
        spec = ACTIONS.get(action or "")
        mouth = None
        if mouth_provider is not None and not getattr(seg, "keep_original", False):
            try:
                mouth = list(mouth_provider(seg) or [])
            except Exception:
                mouth = None
        cues.append(
            {
                "segment_id": getattr(seg, "id", None),
                "speaker": getattr(seg, "speaker", ""),
                "start": round(start, 3),
                "end": round(end, 3),
                "emotion": emotion,
                "action": action,
                "action_duration": spec.duration if spec else 0.0,
                "curve": spec.curve if spec else "linear",
                "intensity": spec.intensity if spec else 1.0,
                "params": dict(EMOTION_PARAMS[emotion]),
                "action_params": (
                    {name: [list(pair) for pair in track] for name, track in spec.live2d.items()}
                    if spec
                    else {}
                ),
                "vrm_expression": (spec.vrm_expression if spec else VRM_EMOTIONS.get(emotion, "neutral")),
                "mouth_fps": mouth_fps if mouth else 0,
                "mouth": mouth,
            }
        )
    return cues
