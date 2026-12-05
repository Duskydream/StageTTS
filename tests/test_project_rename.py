from __future__ import annotations

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import config
from backend.agent.tools import save_project_script
from backend.main import app
from backend.schemas import CharacterConfig, MediaInfo, ProjectScript, Segment
from backend.services import project_rename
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

    @unittest.skipUnless(os.name == "nt", "Windows 独占句柄才会阻塞目录改名")
    def test_rename_reports_conflict_while_a_project_file_is_held_open(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp) / "workspace"
            with patch.object(config, "WORKSPACE_DIR", workspace), patch.object(
                project_rename, "_RENAME_RETRY_DELAY", 0.0
            ):
                save_project_script(_sample_script("proj_busy"))
                wav = workspace / "proj_busy" / "tts" / "seg_0000.wav"
                wav.parent.mkdir(parents=True, exist_ok=True)
                wav.write_bytes(b"RIFF")

                with open(wav, "rb"), TestClient(app) as client:
                    res = client.put(
                        "/api/projects/proj_busy/rename", json={"new_project_id": "proj_busy_new"}
                    )
                self.assertEqual(res.status_code, 409, res.text)
                self.assertIn("占用", res.json()["detail"])
                self.assertTrue((workspace / "proj_busy" / "script.json").is_file())
                self.assertFalse((workspace / "proj_busy_new").exists())

    def test_rename_retries_a_transient_lock(self) -> None:
        original_rename = Path.rename
        attempts = []

        def flaky_rename(self: Path, target: Path) -> None:
            attempts.append(target)
            if len(attempts) == 1:
                raise PermissionError(5, "拒绝访问")
            original_rename(self, target)

        with TemporaryDirectory() as tmp:
            workspace = Path(tmp) / "workspace"
            with patch.object(config, "WORKSPACE_DIR", workspace), patch.object(
                project_rename, "_RENAME_RETRY_DELAY", 0.0
            ), patch.object(Path, "rename", flaky_rename):
                save_project_script(_sample_script("proj_flaky"))
                result = project_rename.rename_project_files("proj_flaky", "proj_flaky_new")
                self.assertEqual(result["new_project_id"], "proj_flaky_new")
                self.assertGreaterEqual(len(attempts), 2)
                self.assertTrue((workspace / "proj_flaky_new" / "script.json").is_file())

    def test_failed_rewrite_restores_json_contents_and_folder_name(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp) / "workspace"
            with patch.object(config, "WORKSPACE_DIR", workspace):
                save_project_script(_sample_script("proj_half"))
                project_dir = workspace / "proj_half"
                original = {
                    path: path.read_text(encoding="utf-8") for path in project_dir.rglob("*.json")
                }
                self.assertGreaterEqual(len(original), 2)

                real_write = project_rename._atomic_write_text
                calls = []

                def fail_second_write(path: Path, text: str) -> None:
                    calls.append(path)
                    if len(calls) == 2:
                        raise PermissionError(5, "拒绝访问")
                    real_write(path, text)

                with patch.object(project_rename, "_atomic_write_text", fail_second_write):
                    with self.assertRaises(PermissionError):
                        project_rename.rename_project_files("proj_half", "proj_half_new")

                self.assertTrue(project_dir.is_dir())
                self.assertFalse((workspace / "proj_half_new").exists())
                for path, text in original.items():
                    self.assertEqual(path.read_text(encoding="utf-8"), text)
                self.assertEqual(sorted(p.name for p in project_dir.rglob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
