"""M1 tests: stage asset upload/delete, Zip-Slip defense, presets CRUD, and deterministic spectrum."""

from __future__ import annotations

import io
import json
import math
import struct
import tempfile
import unittest
import wave
import zipfile
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import config
from backend.agent.tools import save_project_script
from backend.main import app
from backend.schemas import (
    ActorLayer,
    BackdropLayer,
    CharacterConfig,
    MediaInfo,
    ProjectScript,
    Segment,
    StageConfig,
)
from backend.services import avatar_actions

# 最小合法 1x1 PNG 像素字节
MINIMAL_PNG = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89"
    b"\x00\x00\x00\rIDATx\x9cc\xf8\xff\xff?\x00\x05\xfe\x02\xfeA\xe2\x1b\x85"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _make_zip_bytes(entries: dict[str, bytes | str], symlink_name: str | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries.items():
            raw = content.encode("utf-8") if isinstance(content, str) else content
            zf.writestr(name, raw)
        if symlink_name:
            info = zipfile.ZipInfo(symlink_name)
            info.external_attr = (0o120777 << 16)
            zf.writestr(info, b"/etc/passwd")
    return buf.getvalue()


def _write_chord_wav(path: Path, seconds: float = 0.8, rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nframes = int(round(seconds * rate))
    buf = []
    for i in range(nframes):
        t = i / rate
        sample = 0.25 * math.sin(2.0 * math.pi * 220.0 * t) + 0.2 * math.sin(2.0 * math.pi * 880.0 * t)
        buf.append(int(sample * 32767))
    with wave.open(str(path), "wb") as wf:
        wf.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wf.writeframes(struct.pack(f"<{nframes}h", *buf))


class StageAssetsAndSpectrumTests(unittest.TestCase):
    def test_live2d_zip_upload_and_zip_slip_defense(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "workspace"
            assets = root / "assets"
            with (
                patch.object(config, "WORKSPACE_DIR", ws),
                patch.object(config, "ASSETS_DIR", assets),
                TestClient(app) as client,
            ):
                # 1. Zip-Slip 拦截
                evil_zip = _make_zip_bytes(
                    {
                        "../escaped.txt": "pwn",
                        "Hero/Hero.model3.json": "{}",
                    }
                )
                bad_res = client.post(
                    "/api/stage/assets/live2d",
                    files={"file": ("evil.zip", evil_zip, "application/zip")},
                )
                self.assertEqual(bad_res.status_code, 400)
                self.assertFalse((assets / "escaped.txt").exists())

                # 2. 符号链接拦截
                symlink_zip = _make_zip_bytes(
                    {"Hero/Hero.model3.json": "{}"},
                    symlink_name="Hero/link",
                )
                sym_res = client.post(
                    "/api/stage/assets/live2d",
                    files={"file": ("sym.zip", symlink_zip, "application/zip")},
                )
                self.assertEqual(sym_res.status_code, 400)

                # 3. 缺少 .model3.json 拦截
                no_model_zip = _make_zip_bytes({"readme.txt": "hello"})
                no_model_res = client.post(
                    "/api/stage/assets/live2d",
                    files={"file": ("empty.zip", no_model_zip, "application/zip")},
                )
                self.assertEqual(no_model_res.status_code, 400)

                # 4. 合法嵌套 Live2D 压缩包安全导入、元数据解析与删除
                model_json = json.dumps(
                    {
                        "Version": 3,
                        "FileReferences": {
                            "Moc": "Hero.moc3",
                            "Textures": ["textures/t0.png"],
                            "Expressions": [{"Name": "Smile", "File": "exp/smile.exp3.json"}],
                            "Motions": {"Idle": [{"File": "mtn/idle.motion3.json"}], "Tap": []},
                        },
                    }
                )
                good_zip = _make_zip_bytes(
                    {
                        "Wrapper/runtime/Hero.model3.json": model_json,
                        "Wrapper/runtime/Hero.moc3": b"MOC3",
                        "Wrapper/runtime/textures/t0.png": MINIMAL_PNG,
                    }
                )
                ok_res = client.post(
                    "/api/stage/assets/live2d",
                    data={"label": "测试主播"},
                    files={"file": ("hero.zip", good_zip, "application/zip")},
                )
                self.assertEqual(ok_res.status_code, 200, ok_res.text)
                body = ok_res.json()
                self.assertEqual(body["label"], "测试主播")
                self.assertEqual(body["format"], "cubism4")
                self.assertEqual(body["expressions"], ["Smile"])
                self.assertEqual(sorted(body["motion_groups"]), ["Idle", "Tap"])
                self.assertTrue(body["url"].endswith("/Hero.model3.json"))

                # 确认嵌套相对路径 textures/t0.png 完好落地在模型根目录
                model_id = body["id"]
                self.assertTrue((assets / "models" / model_id / "textures" / "t0.png").is_file())

                listed = client.get("/api/stage/assets").json()
                self.assertEqual(len(listed["live2d"]), 1)
                self.assertGreaterEqual(len(listed["builtin_props"]), 4)

                # 删除上传模型
                del_res = client.delete(f"/api/stage/assets/live2d/{model_id}")
                self.assertEqual(del_res.status_code, 200)
                self.assertFalse((assets / "models" / model_id).exists())

    def test_sprite_pack_media_upload_and_builtin_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "workspace"
            assets = root / "assets"
            with (
                patch.object(config, "WORKSPACE_DIR", ws),
                patch.object(config, "ASSETS_DIR", assets),
            ):
                script = ProjectScript(
                    project_id="media_proj",
                    mode="virtual_stage",
                    media=MediaInfo(duration=5.0),
                    characters={"S01": CharacterConfig(display_name="主播")},
                    segments=[],
                )
                save_project_script(script)

                with TestClient(app) as client:
                    # 单图零门槛 2D 立绘上传
                    sp_single = client.post(
                        "/api/stage/assets/sprite-pack",
                        data={"label": "极简立绘"},
                        files=[("files", ("char.png", MINIMAL_PNG, "image/png"))],
                    )
                    self.assertEqual(sp_single.status_code, 200, sp_single.text)
                    sp_body = sp_single.json()
                    self.assertIn("neutral", sp_body["sprite_pack"]["emotions"])
                    self.assertTrue(sp_body["preview_url"].endswith(".png"))

                    # 多状态 2D 立绘上传
                    sp_multi = client.post(
                        "/api/stage/assets/sprite-pack",
                        data={
                            "label": "多状态立绘",
                            "slots": ["neutral:idle_closed", "neutral:idle_open", "happy:idle_closed"],
                        },
                        files=[
                            ("files", ("c.png", MINIMAL_PNG, "image/png")),
                            ("files", ("o.png", MINIMAL_PNG, "image/png")),
                            ("files", ("h.png", MINIMAL_PNG, "image/png")),
                        ],
                    )
                    self.assertEqual(sp_multi.status_code, 200, sp_multi.text)
                    multi_emotions = sp_multi.json()["sprite_pack"]["emotions"]
                    self.assertIsNotNone(multi_emotions["neutral"]["idle_open"])
                    self.assertIn("happy", multi_emotions)

                    # 伪造非图片字节应拦截
                    bad_img = client.post(
                        "/api/stage/assets/sprite-pack",
                        data={"label": "坏图"},
                        files=[("files", ("fake.png", b"NOT_A_PNG", "image/png"))],
                    )
                    self.assertEqual(bad_img.status_code, 400)

                    # 项目级大屏素材上传 + 全局道具上传
                    proj_media = client.post(
                        "/api/stage/assets/media",
                        data={"scope": "project", "category": "screen", "project_id": "media_proj", "label": "架构图"},
                        files={"file": ("arch.png", MINIMAL_PNG, "image/png")},
                    )
                    self.assertEqual(proj_media.status_code, 200, proj_media.text)
                    self.assertTrue(proj_media.json()["url"].startswith("/workspace/media_proj/stage_assets/"))

                    global_media = client.post(
                        "/api/stage/assets/media",
                        data={"scope": "global", "category": "prop", "label": "自定义桌牌"},
                        files={"file": ("sign.png", MINIMAL_PNG, "image/png")},
                    )
                    self.assertEqual(global_media.status_code, 200)
                    self.assertTrue(global_media.json()["url"].startswith("/assets/stage_assets/media/"))

                    # 资产总览应同时包含 2 个立绘包与 2 个媒体
                    all_assets = client.get("/api/stage/assets?project_id=media_proj").json()
                    self.assertEqual(len(all_assets["sprites"]), 2)
                    self.assertEqual(len(all_assets["media"]), 2)

                    # 禁止删除内置道具
                    del_builtin = client.delete("/api/stage/assets/builtin/builtin_podcast_desk")
                    self.assertEqual(del_builtin.status_code, 400)

                    # 正常删除用户上传立绘与项目媒体
                    self.assertEqual(
                        client.delete(f"/api/stage/assets/sprite/{sp_body['id']}").status_code,
                        200,
                    )
                    self.assertEqual(
                        client.delete(
                            f"/api/stage/assets/media/{proj_media.json()['id']}?project_id=media_proj"
                        ).status_code,
                        200,
                    )

    def test_stage_presets_crud_and_speaker_detachment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets = root / "assets"
            with patch.object(config, "ASSETS_DIR", assets), TestClient(app) as client:
                initial = client.get("/api/stage/presets")
                self.assertEqual(initial.status_code, 200)
                preset_ids = [p["preset_id"] for p in initial.json()["presets"]]
                self.assertEqual(
                    preset_ids,
                    ["podcast_duo", "podcast_roundtable", "explainer_screen", "chroma_studio"],
                )

                # 禁止删除内置模板
                self.assertEqual(client.delete("/api/stage/presets/podcast_duo").status_code, 400)

                # 保存自定义模板并自动抽离 speaker 为通用槽位 SLOT_1/SLOT_2
                custom_stage = StageConfig(
                    layers=[
                        BackdropLayer(id="bg", name="背景"),
                        ActorLayer(id="a1", name="主持人", speaker="S01"),
                        ActorLayer(id="a2", name="嘉宾", speaker="S02"),
                    ]
                )
                created = client.post(
                    "/api/stage/presets",
                    json={
                        "name": "我的科技播客",
                        "description": "自定义模板测试",
                        "stage": custom_stage.model_dump(mode="json"),
                        "detach_speakers": True,
                    },
                )
                self.assertEqual(created.status_code, 200, created.text)
                preset = created.json()
                self.assertFalse(preset["builtin"])
                actor_speakers = [
                    layer["speaker"]
                    for layer in preset["stage"]["layers"]
                    if layer["type"] == "actor"
                ]
                self.assertEqual(actor_speakers, ["SLOT_1", "SLOT_2"])

                # 列表可见且可删除
                after = client.get("/api/stage/presets").json()["presets"]
                self.assertEqual(len(after), 5)
                self.assertEqual(client.delete(f"/api/stage/presets/{preset['preset_id']}").status_code, 200)
                self.assertEqual(len(client.get("/api/stage/presets").json()["presets"]), 4)

    def test_deterministic_16_band_spectrum_and_cues_endpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "workspace"
            assets = root / "assets"
            wav_path = ws / "spec_proj" / "tts" / "seg_0000.wav"
            _write_chord_wav(wav_path, seconds=0.8)

            spec_a = avatar_actions.spectrum_envelope_from_wav(wav_path, fps=25, bands=16, use_cache=False)
            spec_b = avatar_actions.spectrum_envelope_from_wav(wav_path, fps=25, bands=16, use_cache=True)
            spec_c = avatar_actions.spectrum_envelope_from_wav(wav_path, fps=25, bands=16, use_cache=True)
            self.assertIsNotNone(spec_a)
            assert spec_a is not None
            self.assertEqual(spec_a, spec_b)
            self.assertEqual(spec_b, spec_c)
            self.assertGreaterEqual(len(spec_a), 15)
            self.assertTrue(all(len(frame) == 16 for frame in spec_a))
            self.assertTrue(all(0.0 <= v <= 1.0 for frame in spec_a for v in frame))
            self.assertTrue(any(v > 0.3 for frame in spec_a for v in frame))

            with (
                patch.object(config, "WORKSPACE_DIR", ws),
                patch.object(config, "ASSETS_DIR", assets),
            ):
                script = ProjectScript(
                    project_id="spec_proj",
                    mode="virtual_stage",
                    media=MediaInfo(duration=2.0),
                    characters={"S01": CharacterConfig(display_name="角色甲")},
                    segments=[
                        Segment(
                            id=0,
                            start=0.1,
                            end=1.1,
                            speaker="S01",
                            target_text="确定性频谱测试",
                            tts_wav="/workspace/spec_proj/tts/seg_0000.wav",
                            status="ready",
                        )
                    ],
                )
                save_project_script(script)

                with TestClient(app) as client:
                    # 默认向后兼容：不开启 include_spectrum 时返回 spectrum=None
                    legacy = client.get("/api/projects/spec_proj/avatar/cues").json()
                    self.assertEqual(legacy["spectrum_bands"], 0)
                    self.assertIsNone(legacy["cues"][0]["spectrum"])

                    # 开启 include_spectrum=true 输出 16 频段确定性频谱
                    with_spec = client.get(
                        "/api/projects/spec_proj/avatar/cues?include_spectrum=true&fps=25"
                    ).json()
                    self.assertEqual(with_spec["spectrum_bands"], 16)
                    self.assertEqual(with_spec["fps"], 25)
                    self.assertEqual(with_spec["cues"][0]["spectrum"], spec_a)


if __name__ == "__main__":
    unittest.main()
