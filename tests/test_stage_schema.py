"""M1 tests: StageConfig / AvatarConfig schema compatibility and validation."""

from __future__ import annotations

import unittest

from pydantic import ValidationError

from backend.schemas import (
    ActorLayer,
    AvatarConfig,
    BackdropLayer,
    CharacterConfig,
    HudLayer,
    LayerTransform,
    LightingLayer,
    MediaInfo,
    MediaScreenLayer,
    ProjectScript,
    PropLayer,
    ScreenMediaItem,
    Segment,
    SpriteEmotionFrames,
    SpritePackConfig,
    StageCameraPreset,
    StageConfig,
    StageCue,
)


class StageSchemaTests(unittest.TestCase):
    def test_legacy_project_without_stage_loads_cleanly(self) -> None:
        raw = {
            "project_id": "legacy_proj",
            "mode": "virtual_stage",
            "media": {"duration": 12.5},
            "characters": {
                "S01": {
                    "display_name": "老角色",
                    "avatar": {"type": "live2d", "model_url": "/assets/models/mao/Mao.model3.json"},
                }
            },
            "segments": [
                {
                    "id": 0,
                    "start": 0.0,
                    "end": 2.0,
                    "speaker": "S01",
                    "target_text": "你好",
                }
            ],
        }
        script = ProjectScript.model_validate(raw)
        self.assertIsNone(script.stage)
        self.assertIsNotNone(script.characters["S01"].avatar)
        self.assertEqual(script.characters["S01"].avatar.type, "live2d")
        self.assertEqual(script.characters["S01"].avatar.expression_overrides, {})
        self.assertEqual(script.characters["S01"].avatar.motion_overrides, {})

    def test_full_six_layer_stage_and_sprite_pack_round_trip(self) -> None:
        sprite_avatar = AvatarConfig(
            type="sprite_2d",
            sprite_pack=SpritePackConfig(
                pack_id="host_png",
                emotions={
                    "neutral": SpriteEmotionFrames(
                        idle_closed="/assets/stage_assets/sprites/host_png/neutral_idle_closed.png",
                        idle_open="/assets/stage_assets/sprites/host_png/neutral_idle_open.png",
                    ),
                    "happy": SpriteEmotionFrames(
                        idle_closed="/assets/stage_assets/sprites/host_png/happy_idle_closed.png",
                    ),
                },
                talk_bounce=0.02,
                mouth_threshold=0.14,
            ),
        )

        stage = StageConfig(
            template_id="explainer_screen",
            aspect_ratio="16:9",
            width=1920,
            height=1080,
            auto_focus_speaker=True,
            cameras=[
                StageCameraPreset(id="wide", label="全景", x=0.5, y=0.5, zoom=1.0),
                StageCameraPreset(id="focus_screen", label="大屏", x=0.35, y=0.45, zoom=1.4),
            ],
            layers=[
                BackdropLayer(id="bg_1", name="背景", kind="gradient", color="#141414", gradient_end="#0a0a0a"),
                MediaScreenLayer(
                    id="screen_1",
                    name="大屏",
                    source_mode="media_list",
                    items=[
                        ScreenMediaItem(
                            id="slide_1",
                            label="第一页",
                            asset_url="/workspace/demo/stage_assets/slide1.png",
                            kind="image",
                            notes="开场介绍",
                        )
                    ],
                    active_item_id="slide_1",
                ),
                LightingLayer(id="light_1", name="灯光", particles="dust"),
                ActorLayer(
                    id="actor_1",
                    name="主播",
                    speaker="S01",
                    transform=LayerTransform(x=0.8, y=0.58, scale=0.85, parallax=0.2),
                ),
                PropLayer(
                    id="prop_1",
                    name="讲台",
                    asset_url="/assets/stage_assets/builtin/explainer_podium.svg",
                    kind="builtin_svg",
                ),
                HudLayer(id="hud_1", name="HUD"),
            ],
            cues=[
                StageCue(id="cue_1", time=1.5, kind="camera", camera_id="focus_screen", transition_sec=0.5),
                StageCue(
                    id="cue_2",
                    time=3.0,
                    kind="media_switch",
                    layer_id="screen_1",
                    media_item_id="slide_1",
                ),
                StageCue(id="cue_3", time=4.5, kind="lighting_mood", mood="warm"),
            ],
        )

        script = ProjectScript(
            project_id="stage_full_demo",
            mode="virtual_stage",
            media=MediaInfo(duration=10.0),
            characters={"S01": CharacterConfig(display_name="主播", avatar=sprite_avatar)},
            segments=[Segment(id=0, start=0.0, end=2.0, speaker="S01", target_text="大家好")],
            stage=stage,
        )

        dumped = script.model_dump(mode="json")
        restored = ProjectScript.model_validate(dumped)
        self.assertIsNotNone(restored.stage)
        assert restored.stage is not None
        self.assertEqual([layer.type for layer in restored.stage.layers], [
            "backdrop",
            "media_screen",
            "lighting",
            "actor",
            "prop",
            "hud",
        ])
        self.assertEqual(len(restored.stage.cues), 3)
        self.assertEqual(restored.characters["S01"].avatar.type, "sprite_2d")
        self.assertEqual(
            restored.characters["S01"].avatar.sprite_pack.emotions["neutral"].idle_open,
            "/assets/stage_assets/sprites/host_png/neutral_idle_open.png",
        )

    def test_duplicate_stage_ids_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            StageConfig(
                layers=[
                    BackdropLayer(id="dup", name="A"),
                    HudLayer(id="dup", name="B"),
                ]
            )

        with self.assertRaises(ValidationError):
            StageConfig(
                cameras=[
                    StageCameraPreset(id="cam1", label="A"),
                    StageCameraPreset(id="cam1", label="B"),
                ]
            )

        with self.assertRaises(ValidationError):
            StageConfig(
                cues=[
                    StageCue(id="c1", time=0.5, kind="lighting_mood", mood="warm"),
                    StageCue(id="c1", time=1.5, kind="lighting_mood", mood="cool"),
                ]
            )


if __name__ == "__main__":
    unittest.main()
