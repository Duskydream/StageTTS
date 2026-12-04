"""Tests for virtual-stage Agent atomic tools and AI Stage Director auto-direct endpoint."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from backend import config
from backend.agent import orchestrator
from backend.agent.tools import load_project_script, save_project_script
from backend.main import app
from backend.schemas import (
    BackdropLayer,
    CharacterConfig,
    MediaInfo,
    MediaScreenLayer,
    ProjectScript,
    ScreenMediaItem,
    Segment,
    StageCameraPreset,
    StageConfig,
)
from backend.services import history, stage_director
from backend.services.translation import LLMNotConfiguredError


def _tool_call(call_id: str, name: str, args: dict) -> SimpleNamespace:
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(args, ensure_ascii=False)),
    )


def _completion_with_tools(*calls: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=list(calls)))]
    )


def _completion_text(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=[]))]
    )


class StageAgentAndDirectorTests(unittest.TestCase):
    def test_agent_stage_tools_flow_preserves_tts_audio_and_snapshots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "workspace"
            assets = root / "assets"

            with (
                patch.object(config, "WORKSPACE_DIR", ws),
                patch.object(config, "ASSETS_DIR", assets),
            ):
                script = ProjectScript(
                    project_id="agent_stage_proj",
                    mode="virtual_stage",
                    media=MediaInfo(duration=12.0),
                    characters={
                        "S01": CharacterConfig(display_name="主持甲"),
                        "S02": CharacterConfig(display_name="嘉宾乙"),
                    },
                    segments=[
                        Segment(
                            id=0,
                            start=0.0,
                            end=3.5,
                            speaker="S01",
                            target_text="欢迎来到双人播客",
                            emotion="happy",
                            tts_wav="/workspace/agent_stage_proj/tts/seg_0000.wav",
                            actual_duration=3.2,
                            status="ready",
                        ),
                        Segment(
                            id=1,
                            start=4.0,
                            end=8.0,
                            speaker="S02",
                            target_text="今天我们聊一聊 2.5D 舞台",
                            emotion="neutral",
                            tts_wav="/workspace/agent_stage_proj/tts/seg_0001.wav",
                            actual_duration=3.6,
                            status="ready",
                        ),
                    ],
                )
                save_project_script(script)
                initial_snapshots = len(history.list_snapshots("agent_stage_proj"))

                mock_client = MagicMock()
                mock_client.chat.completions.create.side_effect = [
                    _completion_with_tools(
                        _tool_call("c1", "inspect_stage", {"project_id": "agent_stage_proj"}),
                        _tool_call(
                            "c2",
                            "apply_stage_template",
                            {"project_id": "agent_stage_proj", "template_id": "podcast_duo"},
                        ),
                    ),
                    _completion_with_tools(
                        _tool_call(
                            "c3",
                            "update_stage_layers",
                            {
                                "project_id": "agent_stage_proj",
                                "ops": [
                                    {
                                        "op": "update",
                                        "layer_id": "actor_S01",
                                        "patch": {"transform": {"x": 0.25, "scale": 1.05}},
                                    },
                                    {
                                        "op": "update",
                                        "layer_id": "hud_main",
                                        "patch": {
                                            "subtitle": {"font_size": 46},
                                            "visualizer": {"enabled": True},
                                        },
                                    },
                                    {
                                        "op": "stage_settings",
                                        "patch": {"auto_focus_speaker": True},
                                    },
                                ],
                            },
                        ),
                        _tool_call(
                            "c4",
                            "choreograph_stage",
                            {
                                "project_id": "agent_stage_proj",
                                "replace_cues": True,
                                "cues": [
                                    {"time": 0.0, "kind": "camera", "camera_id": "wide"},
                                    {"time": 4.0, "kind": "camera", "camera_id": "focus_S02"},
                                    {"time": 6.0, "kind": "camera", "camera_id": "nonexistent_cam"},
                                    {"time": 5.0, "kind": "lighting_mood", "mood": "warm"},
                                ],
                                "segment_actions": [
                                    {"id": 0, "action": "挥手"},
                                    {"id": 1, "action": "点头"},
                                ],
                            },
                        ),
                    ),
                    _completion_text("已套用双人播客模板、调整主持人缩放与字幕字号，并排演切镜与动作。"),
                ]

                with (
                    patch.object(orchestrator, "create_openai_client", return_value=mock_client),
                    patch.object(orchestrator, "client_model", return_value="mock-model"),
                ):
                    res = orchestrator.run_agent_chat(
                        "agent_stage_proj",
                        "切到双人播客模板，把角色A放大放到左边，字幕调大到46并打开频谱，再排演机位和动作",
                        auto_synthesize=True,
                    )

                self.assertEqual(res.synthesized_ids, [])
                self.assertEqual(
                    [log.tool_name for log in res.tool_logs],
                    ["inspect_stage", "apply_stage_template", "update_stage_layers", "choreograph_stage"],
                )

                reloaded = load_project_script("agent_stage_proj")
                self.assertIsNotNone(reloaded.stage)
                assert reloaded.stage is not None
                self.assertEqual(reloaded.stage.template_id, "podcast_duo")
                actor_s01 = next(layer for layer in reloaded.stage.layers if layer.id == "actor_S01")
                self.assertAlmostEqual(actor_s01.transform.x, 0.25)
                self.assertAlmostEqual(actor_s01.transform.scale, 1.05)
                hud = next(layer for layer in reloaded.stage.layers if layer.id == "hud_main")
                self.assertEqual(hud.subtitle.font_size, 46)
                self.assertTrue(hud.visualizer.enabled)

                # 无效机位 nonexistent_cam 应被安全过滤，只保留 3 条合法 Cue
                self.assertEqual(len(reloaded.stage.cues), 3)
                self.assertEqual([seg.action for seg in reloaded.segments], ["wave", "nod"])

                # 铁律校验：已合成 TTS 音频绝不可失效，且已留存历史快照
                for seg in reloaded.segments:
                    self.assertEqual(seg.status, "ready")
                    self.assertIsNotNone(seg.tts_wav)
                    self.assertIsNotNone(seg.actual_duration)
                self.assertGreater(len(history.list_snapshots("agent_stage_proj")), initial_snapshots)

    def test_auto_direct_stage_llm_restraint_and_heuristic_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "workspace"
            assets = root / "assets"

            with (
                patch.object(config, "WORKSPACE_DIR", ws),
                patch.object(config, "ASSETS_DIR", assets),
            ):
                stage = StageConfig(
                    template_id="explainer_screen",
                    cameras=[
                        StageCameraPreset(id="wide", label="全景", x=0.5, y=0.5, zoom=1.0),
                        StageCameraPreset(id="focus_screen", label="大屏特写", x=0.36, y=0.45, zoom=1.4),
                        StageCameraPreset(id="focus_host", label="主播特写", x=0.82, y=0.54, zoom=1.4),
                    ],
                    layers=[
                        BackdropLayer(id="bg_1", name="背景"),
                        MediaScreenLayer(
                            id="screen_1",
                            name="大屏",
                            source_mode="media_list",
                            items=[
                                ScreenMediaItem(
                                    id="slide_arch",
                                    label="系统架构图",
                                    asset_url="/workspace/dir_proj/stage_assets/arch.png",
                                    notes="架构与核心模块讲解",
                                ),
                                ScreenMediaItem(
                                    id="slide_perf",
                                    label="性能对比柱状图",
                                    asset_url="/workspace/dir_proj/stage_assets/perf.png",
                                    notes="数据对比结论",
                                ),
                            ],
                        ),
                    ],
                )
                script = ProjectScript(
                    project_id="dir_proj",
                    mode="virtual_stage",
                    media=MediaInfo(duration=15.0),
                    characters={"S01": CharacterConfig(display_name="科普主播")},
                    segments=[
                        Segment(
                            id=0,
                            start=0.0,
                            end=4.0,
                            speaker="S01",
                            target_text="大家好，欢迎收看本期科普",
                            emotion="happy",
                            tts_wav="/workspace/dir_proj/tts/seg_0000.wav",
                            status="ready",
                        ),
                        Segment(
                            id=1,
                            start=4.5,
                            end=9.0,
                            speaker="S01",
                            target_text="请看屏幕上的系统架构图",
                            emotion="neutral",
                            tts_wav="/workspace/dir_proj/tts/seg_0001.wav",
                            status="ready",
                        ),
                        Segment(
                            id=2,
                            start=9.5,
                            end=14.0,
                            speaker="S01",
                            target_text="最后通过性能对比数据总结，谢谢大家",
                            emotion="neutral",
                            tts_wav="/workspace/dir_proj/tts/seg_0002.wav",
                            status="ready",
                        ),
                    ],
                    stage=stage,
                )
                save_project_script(script)

                # 1. Mock Director LLM：含过密切镜（0.0 -> 1.2 间隔 < 3s）与合法大屏切图
                llm_plan = {
                    "segment_actions": [
                        {"id": 0, "action": "wave"},
                        {"id": 1, "action": "point"},
                        {"id": 2, "action": "bow"},
                    ],
                    "cues": [
                        {"time": 0.0, "kind": "camera", "camera_id": "wide"},
                        {"time": 1.2, "kind": "camera", "camera_id": "focus_host"},  # 过密应被抑制
                        {"time": 4.5, "kind": "camera", "camera_id": "focus_screen"},
                        {"time": 4.5, "kind": "media_switch", "layer_id": "screen_1", "media_item_id": "slide_arch"},
                        {"time": 9.5, "kind": "media_switch", "layer_id": "screen_1", "media_item_id": "slide_perf"},
                        {"time": 9.5, "kind": "lighting_mood", "mood": "warm"},
                    ],
                }
                mock_client = MagicMock()
                mock_client.chat.completions.create.return_value = _completion_text(
                    json.dumps(llm_plan, ensure_ascii=False)
                )

                with (
                    patch.object(stage_director, "create_openai_client", return_value=mock_client),
                    patch.object(stage_director, "client_model", return_value="director-mock"),
                    TestClient(app) as client,
                ):
                    resp = client.post(
                        "/api/projects/dir_proj/stage/auto-direct",
                        json={"replace_cues": True, "update_actions": True, "min_camera_hold_sec": 3.0},
                    )
                    self.assertEqual(resp.status_code, 200, resp.text)
                    data = resp.json()
                    self.assertTrue(data["used_llm"])
                    self.assertEqual(data["updated_actions"], 3)
                    # 1.2s 的过密切镜被抑制，仅保留 0.0s wide 与 4.5s focus_screen
                    self.assertEqual(data["camera_cues"], 2)
                    self.assertEqual(data["media_cues"], 2)
                    self.assertEqual(data["lighting_cues"], 1)
                    # 确认音频未失效
                    self.assertTrue(all(seg["status"] == "ready" for seg in data["script"]["segments"]))

                # 2. 未配置 LLM 时走确定性规则导演兜底
                with (
                    patch.object(
                        stage_director,
                        "create_openai_client",
                        side_effect=LLMNotConfiguredError("no key"),
                    ),
                    TestClient(app) as client,
                ):
                    fallback_resp = client.post("/api/projects/dir_proj/stage/auto-direct", json={})
                    self.assertEqual(fallback_resp.status_code, 200, fallback_resp.text)
                    fb = fallback_resp.json()
                    self.assertFalse(fb["used_llm"])
                    self.assertEqual(fb["updated_actions"], 3)
                    self.assertGreaterEqual(fb["camera_cues"], 1)
                    self.assertEqual(fb["media_cues"], 2)


if __name__ == "__main__":
    unittest.main()
