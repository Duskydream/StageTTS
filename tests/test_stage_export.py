"""Tests for deterministic virtual-stage WebSocket MP4 export, audio mixing reuse, and cleanup."""

from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import config
from backend.agent.tools import load_project_script, save_project_script
from backend.main import app
from backend.schemas import CharacterConfig, MediaInfo, ProjectScript, Segment
from backend.services.media_mixer import build_mixed_audio_track


def _write_tone_wav(path: Path, seconds: float = 1.2, rate: int = 16000, freq: float = 440.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nframes = int(round(seconds * rate))
    buf = [int(0.28 * 32767 * math.sin(2.0 * math.pi * freq * i / rate)) for i in range(nframes)]
    with wave.open(str(path), "wb") as wf:
        wf.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wf.writeframes(struct.pack(f"<{nframes}h", *buf))


def _make_jpeg_frame(width: int = 640, height: int = 360, color: str = "0x1a1a1d") -> bytes:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s={width}x{height}:d=0.04",
            "-frames:v",
            "1",
            "-f",
            "mjpeg",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
        timeout=15,
    )
    return proc.stdout


def _probe_streams(mp4_path: Path) -> list[dict]:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-of",
            "json",
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    data = json.loads(proc.stdout)
    return list(data.get("streams") or [])


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg & ffprobe")
class StageExportTests(unittest.TestCase):
    def test_audio_only_virtual_stage_exports_mp4_with_audio_and_sidecar(self) -> None:
        jpeg_frame = _make_jpeg_frame(640, 360, "0x1f2229")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "workspace"
            assets = root / "assets"
            export_dir = root / "desktop_out"
            export_dir.mkdir()

            tts_wav = ws / "podcast_stage" / "tts" / "seg_0000.wav"
            bgm_wav = ws / "podcast_stage" / "bgm.wav"
            _write_tone_wav(tts_wav, seconds=1.0, freq=440.0)
            _write_tone_wav(bgm_wav, seconds=1.2, freq=220.0)

            with (
                patch.object(config, "WORKSPACE_DIR", ws),
                patch.object(config, "ASSETS_DIR", assets),
            ):
                script = ProjectScript(
                    project_id="podcast_stage",
                    mode="virtual_stage",
                    media=MediaInfo(
                        source_video=None,
                        bgm_wav="/workspace/podcast_stage/bgm.wav",
                        duration=1.2,
                        bgm_volume=0.5,
                        auto_ducking=True,
                    ),
                    characters={"S01": CharacterConfig(display_name="主持人")},
                    segments=[
                        Segment(
                            id=0,
                            start=0.1,
                            end=1.1,
                            speaker="S01",
                            orig_text="Hello stage",
                            target_text="大家好，欢迎来到播客演播室",
                            tts_wav="/workspace/podcast_stage/tts/seg_0000.wav",
                            status="ready",
                        )
                    ],
                )
                save_project_script(script)

                # 先验证公共 build_mixed_audio_track 可独立输出混音 WAV
                mixed_check = root / "check_mixed.wav"
                _, eff_s, eff_e, dur = build_mixed_audio_track(script, mixed_check)
                self.assertEqual(eff_s, 0.0)
                self.assertAlmostEqual(eff_e, 1.2, places=2)
                self.assertGreater(dur, 1.0)
                self.assertTrue(mixed_check.is_file())

                with TestClient(app) as client:
                    with client.websocket_connect("/api/ws/projects/podcast_stage/stage/render") as ws_conn:
                        ws_conn.send_json(
                            {
                                "width": 640,
                                "height": 360,
                                "fps": 25,
                                "output_filename": "podcast_ep1.mp4",
                                "output_dir": str(export_dir),
                                "export_ass_sidecar": "bilingual",
                                "include_hud": True,
                            }
                        )
                        ready = ws_conn.receive_json()
                        self.assertEqual(ready["type"], "ready")
                        self.assertEqual(ready["width"], 640)
                        self.assertEqual(ready["height"], 360)
                        self.assertEqual(ready["fps"], 25)
                        total_frames = ready["total_frames"]
                        ack_every = ready["ack_every"]
                        self.assertEqual(total_frames, 30)
                        self.assertEqual(ack_every, 8)

                        acks: list[int] = []
                        for idx in range(total_frames):
                            ws_conn.send_bytes(jpeg_frame)
                            if (idx + 1) % ack_every == 0:
                                ack = ws_conn.receive_json()
                                self.assertEqual(ack["type"], "ack")
                                acks.append(ack["received"])
                        self.assertEqual(acks, [8, 16, 24])

                        ws_conn.send_json({"type": "finish"})
                        enc = ws_conn.receive_json()
                        self.assertEqual(enc["type"], "encoding")
                        complete = ws_conn.receive_json()
                        self.assertEqual(complete["type"], "complete")

                        result = complete["result"]
                        self.assertEqual(result["output_video"], "/workspace/podcast_stage/podcast_ep1.mp4")
                        self.assertTrue((ws / "podcast_stage" / "podcast_ep1.mp4").is_file())
                        self.assertTrue((export_dir / "podcast_ep1.mp4").is_file())
                        self.assertTrue((export_dir / "podcast_ep1.ass").is_file())
                        self.assertGreater(result["duration"], 0.9)

                        # 验证产物包含 H.264 视频轨和 AAC 音频轨
                        streams = _probe_streams(ws / "podcast_stage" / "podcast_ep1.mp4")
                        codecs = {s["codec_type"]: s for s in streams}
                        self.assertIn("video", codecs)
                        self.assertIn("audio", codecs)
                        self.assertEqual(codecs["video"]["width"], 640)
                        self.assertEqual(codecs["video"]["height"], 360)

                        # 验证 script.json 已回写 output_video 且无残留临时目录
                        reloaded = load_project_script("podcast_stage")
                        self.assertEqual(reloaded.media.output_video, "/workspace/podcast_stage/podcast_ep1.mp4")
                        leftovers = list((ws / "podcast_stage").glob(".stagetts_stage_export_*"))
                        self.assertEqual(leftovers, [])

    def test_ranged_stage_export_and_cancel_cleanup(self) -> None:
        jpeg_frame = _make_jpeg_frame(320, 180, "0x141414")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "workspace"
            assets = root / "assets"
            tts_wav = ws / "range_stage" / "tts" / "seg_0000.wav"
            _write_tone_wav(tts_wav, seconds=1.8, freq=330.0)

            with (
                patch.object(config, "WORKSPACE_DIR", ws),
                patch.object(config, "ASSETS_DIR", assets),
            ):
                script = ProjectScript(
                    project_id="range_stage",
                    mode="virtual_stage",
                    media=MediaInfo(duration=2.0),
                    characters={"S01": CharacterConfig(display_name="主播")},
                    segments=[
                        Segment(
                            id=0,
                            start=0.1,
                            end=1.9,
                            speaker="S01",
                            target_text="选区与取消导出测试",
                            tts_wav="/workspace/range_stage/tts/seg_0000.wav",
                            status="ready",
                        )
                    ],
                )
                save_project_script(script)

                with TestClient(app) as client:
                    # 1. 中途取消：应立即回收 FFmpeg、清理临时目录、释放项目锁
                    with client.websocket_connect("/api/ws/projects/range_stage/stage/render") as ws_conn:
                        ws_conn.send_json({"width": 320, "height": 180, "fps": 20})
                        ready = ws_conn.receive_json()
                        self.assertEqual(ready["type"], "ready")
                        for _ in range(3):
                            ws_conn.send_bytes(jpeg_frame)
                        ws_conn.send_json({"type": "cancel"})
                        cancelled = ws_conn.receive_json()
                        self.assertEqual(cancelled["type"], "cancelled")

                    self.assertEqual(list((ws / "range_stage").glob(".stagetts_stage_export_*")), [])
                    # 锁已释放，立即再次保存剧本应成功
                    save_project_script(script)

                    # 2. 选区导出 [0.4s, 1.0s] -> 0.6s @ 20fps = 12 帧
                    with client.websocket_connect("/api/ws/projects/range_stage/stage/render") as ws_conn:
                        ws_conn.send_json(
                            {
                                "width": 320,
                                "height": 180,
                                "fps": 20,
                                "range_start": 0.4,
                                "range_end": 1.0,
                            }
                        )
                        ready = ws_conn.receive_json()
                        self.assertEqual(ready["type"], "ready")
                        self.assertEqual(ready["total_frames"], 12)
                        self.assertAlmostEqual(ready["duration"], 0.6, places=2)
                        for idx in range(ready["total_frames"]):
                            ws_conn.send_bytes(jpeg_frame)
                            if (idx + 1) % ready["ack_every"] == 0:
                                self.assertEqual(ws_conn.receive_json()["type"], "ack")
                        ws_conn.send_json({"type": "finish"})
                        self.assertEqual(ws_conn.receive_json()["type"], "encoding")
                        complete = ws_conn.receive_json()
                        self.assertEqual(complete["type"], "complete")
                        self.assertLessEqual(complete["result"]["duration"], 0.85)


if __name__ == "__main__":
    unittest.main()
