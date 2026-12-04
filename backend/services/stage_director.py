"""AI 舞台导演一键自动排演服务（动作 + 克制切镜 + 大屏切图 + 氛围灯光）。"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

from backend.agent.tools import choreograph_stage, load_project_script, project_task_guard
from backend.schemas import (
    MediaScreenLayer,
    ProjectScript,
    StageAutoDirectRequest,
    StageAutoDirectResponse,
    StageConfig,
)
from backend.services import avatar_actions, stage_assets
from backend.services.translation import (
    LLMNotConfiguredError,
    LLMServiceError,
    client_model,
    create_director_client,
    create_openai_client,
)

STAGE_DIRECTOR_PROMPT: str = """你是 StageTTS 的 2.5D 虚拟舞台总导演（Stage Director）。
请根据提供的 show_bible、全片台词 segments、当前舞台角色/机位 cameras、演播大屏素材列表 media_screens 以及可用动作白名单 allowed_actions，生成克制、有节奏感的全片舞台排演方案。

编排原则：
1. 角色动作（segment_actions）：
   - 仅从 allowed_actions 白名单中选择动作 ID，重点覆盖开场、情绪转折、提问、强调、赞叹与收尾句，平淡过渡句可用 idle 或 nod，避免机械重复。
2. 机位运镜（cues 中 kind="camera"）：
   - 严守克制节奏：相邻两次切镜间隔必须 >= min_camera_hold_sec 秒，避免频繁切镜令人眩晕。
   - 仅引用 cameras 中真实存在的 camera_id；多角色播客在全景 (wide) 与重点发言人特写间平滑切换，科普讲解在重点图示段落推进至大屏特写 (focus_screen)，开场/总结拉回全景或主播。
3. 演播大屏切图（cues 中 kind="media_switch"）：
   - 若 media_screens 存在图片/短视频项，结合每项的 label 与 notes 匹配最贴切的台词起始时间点切页；仅引用真实存在的 layer_id 与 media_item_id。
4. 灯光氛围（cues 中 kind="lighting_mood"）：
   - 仅在明显气氛转折处点缀（neutral / warm / cool / dramatic / dim），全片 0~4 次即可。

仅返回合法 JSON 对象：
{
  "segment_actions": [{"id": int, "action": str}],
  "cues": [
    {"time": float, "kind": "camera", "camera_id": str, "transition_sec": 0.45},
    {"time": float, "kind": "media_switch", "layer_id": str, "media_item_id": str, "transition_sec": 0.45},
    {"time": float, "kind": "lighting_mood", "mood": "warm"}
  ],
  "summary": "简短中文排演思路"
}
"""

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    cleaned = (raw_text or "").strip()
    if not cleaned:
        raise ValueError("AI 导演返回内容为空")
    match = _JSON_BLOCK_RE.search(cleaned)
    if match:
        cleaned = match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("AI 导演未返回 JSON 对象")
    return parsed


def _build_director_context(
    script: ProjectScript,
    stage: StageConfig,
    req: StageAutoDirectRequest,
) -> Dict[str, Any]:
    media_screens: List[Dict[str, Any]] = []
    for layer in stage.layers:
        if isinstance(layer, MediaScreenLayer):
            media_screens.append(
                {
                    "layer_id": layer.id,
                    "name": layer.name,
                    "source_mode": layer.source_mode,
                    "items": [
                        {
                            "id": item.id,
                            "label": item.label,
                            "kind": item.kind,
                            "notes": item.notes,
                        }
                        for item in layer.items
                    ],
                }
            )

    segments_payload = [
        {
            "id": seg.id,
            "start": round(float(seg.start), 2),
            "end": round(float(seg.end), 2),
            "speaker": seg.speaker,
            "speaker_name": (
                script.characters[seg.speaker].display_name
                if seg.speaker in script.characters
                else seg.speaker
            ),
            "text": (seg.target_text or seg.orig_text or "")[:120],
            "emotion": seg.emotion,
        }
        for seg in script.segments[:180]
    ]

    return {
        "project_id": script.project_id,
        "duration": round(float(script.media.duration or 0.0), 2),
        "show_bible": script.show_bible,
        "template_id": stage.template_id,
        "cameras": [
            {"id": cam.id, "label": cam.label, "zoom": cam.zoom} for cam in stage.cameras
        ],
        "media_screens": media_screens,
        "segments": segments_payload,
        "allowed_actions": avatar_actions.action_ids(),
        "min_camera_hold_sec": req.min_camera_hold_sec,
        "style_hint": req.style_hint.strip(),
    }


def _pick_heuristic_action(index: int, total: int, text: str, emotion: str, has_screen: bool) -> str:
    lowered = text.lower()
    if index == 0 and any(kw in lowered for kw in ("你好", "大家", "欢迎", "hello", "welcome", "晚上好")):
        return "wave"
    if index == total - 1 and any(kw in lowered for kw in ("谢谢", "感谢", "再见", "下期", "thanks", "bye")):
        return "bow"
    if any(kw in lowered for kw in ("看图", "屏幕", "如图", "数据", "图表", "这里", "展示", "slide", "chart")):
        return "point"
    if any(kw in lowered for kw in ("为什么", "怎么", "难道", "思考", "问题", "?", "？")):
        return "think"
    if any(kw in lowered for kw in ("竟然", "居然", "哇", "震惊", "没想到", "wow", "!")):
        return "surprised"
    if any(kw in lowered for kw in ("不是", "不对", "千万别", "不要", "否认")):
        return "shake_head"
    if emotion == "happy":
        return "laugh"
    if emotion == "angry":
        return "angry"
    if emotion == "sad":
        return "sigh"
    if has_screen and index % 4 == 1:
        return "point"
    return "nod" if index % 2 == 0 else "idle"


def _build_rule_based_plan(
    script: ProjectScript,
    stage: StageConfig,
    req: StageAutoDirectRequest,
) -> Dict[str, Any]:
    """当未配置 LLM 时使用的确定性启发式舞台导演排演，保证开箱即可用。"""
    segments = sorted(script.segments, key=lambda s: (s.start, s.id))
    camera_ids = {cam.id for cam in stage.cameras}
    screens = [layer for layer in stage.layers if isinstance(layer, MediaScreenLayer)]
    primary_screen = next((s for s in screens if s.items), None)
    has_screen = primary_screen is not None or bool(screens)

    segment_actions: List[Dict[str, Any]] = []
    cues: List[Dict[str, Any]] = []
    last_cam_time = -999.0
    last_cam_id: Optional[str] = None

    def _add_camera(t: float, cam_id: str) -> None:
        nonlocal last_cam_time, last_cam_id
        if cam_id not in camera_ids or cam_id == last_cam_id:
            return
        if last_cam_id is not None and (t - last_cam_time) < req.min_camera_hold_sec:
            return
        cues.append(
            {
                "id": f"dir_cam_{len(cues) + 1}",
                "time": round(max(0.0, t), 2),
                "kind": "camera",
                "camera_id": cam_id,
                "transition_sec": stage.default_transition_sec or 0.45,
            }
        )
        last_cam_time = t
        last_cam_id = cam_id

    if "wide" in camera_ids:
        _add_camera(0.0, "wide")

    total = len(segments)
    for idx, seg in enumerate(segments):
        text = seg.target_text or seg.orig_text or ""
        if req.update_actions:
            action = _pick_heuristic_action(idx, total, text, seg.emotion, has_screen)
            segment_actions.append({"id": seg.id, "action": action})

        # 克制切镜策略
        speaker_cam = f"focus_{seg.speaker}"
        if idx == total - 1 and "wide" in camera_ids:
            _add_camera(seg.start, "wide")
        elif "focus_screen" in camera_ids and any(
            kw in text for kw in ("图", "屏幕", "数据", "演示", "架构", "原理", "来看")
        ):
            _add_camera(seg.start, "focus_screen")
        elif speaker_cam in camera_ids and (seg.end - seg.start) >= 1.8:
            _add_camera(seg.start, speaker_cam)
        elif "focus_host" in camera_ids and idx == 0:
            _add_camera(seg.start, "focus_host")
        elif "wide" in camera_ids and idx > 0 and idx % 3 == 0:
            _add_camera(seg.start, "wide")

    # 演播大屏素材切页：优先匹配 notes/label 关键词，其余按时间均匀切页
    if primary_screen is not None and primary_screen.items and segments:
        items = primary_screen.items
        used_item_ids: set[str] = set()
        for item in items:
            tokens = [tok for tok in re.split(r"[\s,，。、；;/|]+", f"{item.label} {item.notes}") if len(tok) >= 2]
            matched_seg = next(
                (
                    seg
                    for seg in segments
                    if any(tok.lower() in (seg.target_text or seg.orig_text or "").lower() for tok in tokens)
                ),
                None,
            )
            if matched_seg is not None and item.id not in used_item_ids:
                used_item_ids.add(item.id)
                cues.append(
                    {
                        "id": f"dir_media_{len(cues) + 1}",
                        "time": round(max(0.0, float(matched_seg.start)), 2),
                        "kind": "media_switch",
                        "layer_id": primary_screen.id,
                        "media_item_id": item.id,
                        "transition_sec": 0.45,
                    }
                )
        remaining = [it for it in items if it.id not in used_item_ids]
        if remaining:
            step = max(1, len(segments) // max(1, len(remaining)))
            for offset, item in enumerate(remaining):
                seg = segments[min(len(segments) - 1, offset * step)]
                cues.append(
                    {
                        "id": f"dir_media_{len(cues) + 1}",
                        "time": round(max(0.0, float(seg.start)), 2),
                        "kind": "media_switch",
                        "layer_id": primary_screen.id,
                        "media_item_id": item.id,
                        "transition_sec": 0.45,
                    }
                )

    # 情绪显著转折处点缀克制灯光氛围
    dramatic_seg = next((s for s in segments if s.emotion in {"angry", "sad"}), None)
    if dramatic_seg is not None:
        cues.append(
            {
                "id": f"dir_mood_{len(cues) + 1}",
                "time": round(max(0.0, float(dramatic_seg.start)), 2),
                "kind": "lighting_mood",
                "mood": "dramatic" if dramatic_seg.emotion == "angry" else "cool",
            }
        )

    return {
        "segment_actions": segment_actions,
        "cues": cues,
        "summary": "已按启发式导演规则完成全片动作、克制切镜与大屏排演",
    }


def _enforce_camera_hold(
    raw_cues: List[Dict[str, Any]],
    min_hold_sec: float,
) -> Tuple[List[Dict[str, Any]], int, int, int]:
    """对切镜 Cue 施加最小保持时长约束，避免频繁跳镜。"""
    sorted_cues = sorted(
        [c for c in raw_cues if isinstance(c, dict)],
        key=lambda item: float(item.get("time", 0.0) or 0.0),
    )
    filtered: List[Dict[str, Any]] = []
    last_cam_time = -999.0
    last_cam_id: Optional[str] = None
    cam_count = 0
    media_count = 0
    lighting_count = 0

    for item in sorted_cues:
        kind = str(item.get("kind") or "")
        t = float(item.get("time", 0.0) or 0.0)
        if kind == "camera":
            cam_id = str(item.get("camera_id") or "")
            if last_cam_id is not None and (cam_id == last_cam_id or (t - last_cam_time) < min_hold_sec):
                continue
            last_cam_time = t
            last_cam_id = cam_id
            cam_count += 1
        elif kind == "media_switch":
            media_count += 1
        elif kind == "lighting_mood":
            lighting_count += 1
        filtered.append(item)
    return filtered, cam_count, media_count, lighting_count


def auto_direct_stage(
    project_id: str,
    req: StageAutoDirectRequest,
    *,
    client: Optional[OpenAI] = None,
) -> StageAutoDirectResponse:
    """触发 Director LLM（或离线启发式兜底）一键自动编排虚拟舞台，写盘留存历史快照且不失效音频。"""
    with project_task_guard(project_id):
        script = load_project_script(project_id)
        stage = stage_assets.ensure_default_stage_for_script(script)
        context_payload = _build_director_context(script, stage, req)

        used_llm = False
        plan: Dict[str, Any]

        active_client = client
        if active_client is None:
            try:
                primary = create_openai_client()
                active_client = create_director_client(primary) if isinstance(primary, OpenAI) else primary
            except LLMNotConfiguredError:
                active_client = None

        if active_client is not None:
            used_llm = True
            try:
                completion = active_client.chat.completions.create(
                    model=client_model(active_client),
                    messages=[
                        {"role": "system", "content": STAGE_DIRECTOR_PROMPT},
                        {"role": "user", "content": json.dumps(context_payload, ensure_ascii=False)},
                    ],
                    temperature=0.3,
                )
                content = completion.choices[0].message.content or ""
                plan = _extract_json_object(content)
            except Exception as exc:
                raise LLMServiceError(f"AI 舞台导演调用失败: {exc}") from exc
        else:
            plan = _build_rule_based_plan(script, stage, req)

        raw_cues = plan.get("cues") if isinstance(plan.get("cues"), list) else []
        restrained_cues, _, _, _ = _enforce_camera_hold(raw_cues, req.min_camera_hold_sec)

        raw_actions = (
            plan.get("segment_actions")
            if req.update_actions and isinstance(plan.get("segment_actions"), list)
            else []
        )

        # 通过确定性 choreograph_stage 校验并原子落盘（含历史快照，且绝不失效已合成音频）
        res = choreograph_stage(
            project_id=project_id,
            cues=restrained_cues,
            segment_actions=raw_actions,
            replace_cues=req.replace_cues,
        )
        updated_script = load_project_script(project_id)
        final_cues = updated_script.stage.cues if updated_script.stage else []
        cam_cues = sum(1 for c in final_cues if c.kind == "camera")
        media_cues = sum(1 for c in final_cues if c.kind == "media_switch")
        lighting_cues = sum(1 for c in final_cues if c.kind == "lighting_mood")
        updated_actions = int(res.get("updated_segment_actions", 0))

        mode_prefix = "AI 导演" if used_llm else "规则导演（未配置 LLM 兜底）"
        summary = (
            f"{mode_prefix}已排演 {updated_actions} 句动作、{cam_cues} 次切镜、"
            f"{media_cues} 次大屏切图、{lighting_cues} 次氛围灯光"
        )
        return StageAutoDirectResponse(
            project_id=project_id,
            used_llm=used_llm,
            updated_actions=updated_actions,
            camera_cues=cam_cues,
            media_cues=media_cues,
            lighting_cues=lighting_cues,
            summary=summary,
            script=updated_script,
        )
