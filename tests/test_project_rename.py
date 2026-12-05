from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import config
from backend.agent.tools import save_project_script
from backend.main import app
from backend.schemas import CharacterConfig, MediaInfo, ProjectScript, Segment
from backend.services.activity_log import get_activity, log_activity


def _sample_script(project_id: str) -> ProjectScript:
    return ProjectScript(
        project_id=project_id,
        media=MediaInfo(duration=4.0, vocals_wav=f"/workspace/{project_id}/vocals.wav"),
        characters={"SPEAKER_00": CharacterConfig(display_name="角色A")},
        segments=[
            Segment(
                id=0,
                start=0.0,
                end=2.0,
                speaker="SPEAKER_00",
                orig_text="Hello.",
                target_text="你好。",
                target_lang="zh",
                tts_wav=f"/workspace/{project_id}/tts/seg_0000.wav",
                status="ready",
            )
        ],
    )


class RenameProjectTests(unittest.TestCase):
    def test_rename_updates_folder_script_history_and_activity(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp) / "workspace"
            with patch.object(config, "WORKSPACE_DIR", workspace):
                save_project_script(_sample_script("proj_rename_src"))
                log_activity("proj_rename_src", "parse", "解析完成")

                with TestClient(app) as client:
                    res = client.put(
                        "/api/projects/proj_rename_src/rename",
                        json={"new_project_id": "proj_renamed"},
                    )
                    self.assertEqual(res.status_code, 200, res.text)
                    self.assertEqual(res.json()["new_project_id"], "proj_renamed")
                    self.assertFalse((workspace / "proj_rename_src").exists())

                    renamed_dir = workspace / "proj_renamed"
                    self.assertTrue((renamed_dir / "script.json").is_file())
                    self.assertEqual(client.get("/api/projects").json()["projects"], ["proj_renamed"])

                    updated = client.get("/api/projects/proj_renamed/script")
                    self.assertEqual(updated.status_code, 200, updated.text)
                    body = updated.json()
                    self.assertEqual(body["project_id"], "proj_renamed")
                    self.assertIn("/workspace/proj_renamed/", body["media"]["vocals_wav"])
                    self.assertIn("/workspace/proj_renamed/", body["segments"][0]["tts_wav"])

                    for history_file in (renamed_dir / ".history").glob("*.json"):
                        self.assertNotIn("proj_rename_src", history_file.read_text(encoding="utf-8"))

                    self.assertEqual(client.get("/api/projects/proj_rename_src/script").status_code, 404)
                    self.assertEqual(get_activity("proj_rename_src")["entries"], [])
                    self.assertEqual(get_activity("proj_renamed")["entries"][0]["message"], "解析完成")

    def test_rename_rejects_invalid_duplicate_and_unknown(self) -> None:
        with TemporaryDirectory() as tmp, patch.object(config, "WORKSPACE_DIR", Path(tmp)):
            save_project_script(_sample_script("proj_a"))
            save_project_script(_sample_script("proj_b"))

            with TestClient(app) as client:
                self.assertEqual(
                    client.put("/api/projects/proj_a/rename", json={"new_project_id": "bad name!"}).status_code,
                    400,
                )
                self.assertEqual(
                    client.put("/api/projects/proj_a/rename", json={"new_project_id": "proj_a"}).status_code,
                    400,
                )
                self.assertEqual(
                    client.put("/api/projects/proj_a/rename", json={"new_project_id": "proj_b"}).status_code,
                    409,
                )
                self.assertEqual(
                    client.put("/api/projects/proj_missing/rename", json={"new_project_id": "proj_c"}).status_code,
                    404,
                )
                self.assertEqual(client.get("/api/projects").json()["projects"], ["proj_a", "proj_b"])


if __name__ == "__main__":
    unittest.main()
