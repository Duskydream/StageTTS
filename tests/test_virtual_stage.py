"""Tests for virtual stage action catalog, schema normalization, and API routes."""

from __future__ import annotations

import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import config
from backend.agent.tools import save_project_script
from backend.main import app
from backend.schemas import CharacterConfig, MediaInfo, ProjectScript, Segment
from backend.services import avatar_actions


def _write_tone_wav(path: Path, seconds: float = 0.8, rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nframes = int(round(seconds * rate))
    buf = [int(0.3 * 32767 * math.sin(2.0 * math.pi * 440.0 * i / rate)) for i in range(nframes)]
    with wave.open(str(path), "wb") as wf:
        wf.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wf.writeframes(struct.pack(f"<{nframes}h", *buf))


class VirtualStageTests(unittest.TestCase):
    def test_normalise_action_compile_cues_and_mouth_envelope(self) -> None:
        self.assertEqual(avatar_actions.normalise_action("点头"), "nod")
        self.assertEqual(avatar_actions.normalise_action("挥手"), "wave")
        self.assertIsNone(avatar_actions.normalise_action("UNKNOWN_TAG", None))
        self.assertIsNotNone(avatar_actions.normalise_action(None, "happy"))

        seg = Segment(id=0, start=0.0, end=1.2, speaker="S01", target_text="你好呀", emotion="happy", action="点头")
        self.assertEqual(seg.action, "nod")

        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "line.wav"
            _write_tone_wav(wav, seconds=0.6)
            env = avatar_actions.mouth_envelope_from_wav(wav, fps=25)
            self.assertGreaterEqual(len(env), 10)
            self.assertTrue(any(v > 0.2 for v in env))

            cues = avatar_actions.compile_cues(
                segments=[seg],
                mouth_fps=25,
                mouth_provider=lambda _s: env,
            )
            self.assertEqual(len(cues), 1)
            self.assertEqual(cues[0]["action"], "nod")
            self.assertEqual(cues[0]["emotion"], "happy")
            self.assertEqual(cues[0]["mouth"], env)

    def test_avatar_api_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "workspace"
            assets = root / "assets"
            model_dir = assets / "models" / "mao"
            model_dir.mkdir(parents=True, exist_ok=True)
            (model_dir / "Mao.model3.json").write_text("{}", encoding="utf-8")

            wav = ws / "stage_demo" / "tts" / "seg_0000.wav"
            _write_tone_wav(wav, seconds=0.8)

            with (
                patch.object(config, "WORKSPACE_DIR", ws),
                patch.object(config, "ASSETS_DIR", assets),
            ):
                script = ProjectScript(
                    project_id="stage_demo",
                    mode="virtual_stage",
                    media=MediaInfo(duration=2.0),
                    characters={"S01": CharacterConfig(display_name="角色甲")},
                    segments=[
                        Segment(
                            id=0,
                            start=0.2,
                            end=1.4,
                            speaker="S01",
                            target_text="晚上好",
                            emotion="neutral",
                            action="打招呼",
                            tts_wav="/workspace/stage_demo/tts/seg_0000.wav",
                            status="ready",
                        )
                    ],
                )
                save_project_script(script)

                with TestClient(app) as client:
                    cat = client.get("/api/avatar/catalog")
                    self.assertEqual(cat.status_code, 200)
                    self.assertIn("actions", cat.json())

                    models = client.get("/api/avatar/models")
                    self.assertEqual(models.status_code, 200)
                    model_items = models.json()["models"]
                    self.assertEqual(len(model_items), 1)
                    self.assertEqual(model_items[0]["url"], "/assets/models/mao/Mao.model3.json")

                    cues = client.get("/api/projects/stage_demo/avatar/cues")
                    self.assertEqual(cues.status_code, 200)
                    body = cues.json()
                    self.assertEqual(body["project_id"], "stage_demo")
                    self.assertEqual(len(body["cues"]), 1)
                    self.assertEqual(body["cues"][0]["action"], "wave")
                    self.assertIsInstance(body["cues"][0]["mouth"], list)


if __name__ == "__main__":
    unittest.main()
