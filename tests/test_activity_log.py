"""Tests for the unified per-project activity log and its HTTP endpoints.

痛点回归：关闭前端/退出项目后，流程进度必须能从后端恢复。
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import config
from backend.main import app
from backend.schemas import MediaInfo, ProjectScript
from backend.services import activity_log


class ActivityLogCoreTest(unittest.TestCase):
    def setUp(self):
        activity_log.clear_activity("p1")
        activity_log.clear_activity("p2")

    def test_log_and_incremental_read(self):
        activity_log.begin_stage("p1", "synthesize", "开始合成")
        activity_log.log_activity("p1", "synthesize", "第 1 句完成")
        activity_log.log_activity("p1", "synthesize", "第 2 句完成")

        full = activity_log.get_activity("p1")
        self.assertEqual(full["running_stage"], "synthesize")
        # begin_stage 带消息也算一条，共 3 条
        self.assertEqual(len(full["entries"]), 3)
        self.assertEqual(full["last_seq"], 3)

        # 增量：只要 seq>1 的条目
        inc = activity_log.get_activity("p1", since_seq=1)
        self.assertEqual([e["seq"] for e in inc["entries"]], [2, 3])

        # 再追加一条后，从 3 之后增量
        activity_log.log_activity("p1", "synthesize", "第 3 句完成")
        inc2 = activity_log.get_activity("p1", since_seq=3)
        self.assertEqual([e["message"] for e in inc2["entries"]], ["第 3 句完成"])

    def test_end_stage_clears_running(self):
        activity_log.begin_stage("p1", "translate", "翻译中")
        self.assertEqual(activity_log.get_activity("p1")["running_stage"], "translate")
        activity_log.end_stage("p1", "translate", "翻译完成")
        self.assertIsNone(activity_log.get_activity("p1")["running_stage"])
        self.assertEqual(activity_log.get_activity("p1")["entries"][-1]["level"], "success")

    def test_projects_are_isolated(self):
        activity_log.log_activity("p1", "parse", "项目一日志")
        activity_log.log_activity("p2", "parse", "项目二日志")
        p1 = activity_log.get_activity("p1")
        p2 = activity_log.get_activity("p2")
        self.assertEqual([e["message"] for e in p1["entries"]], ["项目一日志"])
        self.assertEqual([e["message"] for e in p2["entries"]], ["项目二日志"])

    def test_unknown_project_returns_empty(self):
        data = activity_log.get_activity("nonexistent")
        self.assertEqual(data["entries"], [])
        self.assertIsNone(data["running_stage"])
        self.assertEqual(data["last_seq"], 0)

    def test_level_validation_falls_back_to_info(self):
        activity_log.log_activity("p1", "parse", "消息", "bogus_level")
        self.assertEqual(activity_log.get_activity("p1")["entries"][-1]["level"], "info")

    def test_ring_buffer_caps_entries(self):
        for i in range(activity_log.MAX_ENTRIES_PER_PROJECT + 50):
            activity_log.log_activity("p1", "parse", f"行 {i}")
        entries = activity_log.get_activity("p1")["entries"]
        self.assertEqual(len(entries), activity_log.MAX_ENTRIES_PER_PROJECT)
        # 保留的是最新的条目
        self.assertTrue(entries[-1]["message"].endswith(str(activity_log.MAX_ENTRIES_PER_PROJECT + 49)))


class ActivityEndpointTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        patcher = patch.object(config, "WORKSPACE_DIR", root)
        patcher.start()
        self.addCleanup(patcher.stop)
        project = root / "act"
        project.mkdir()
        script = ProjectScript(
            project_id="act", media=MediaInfo(duration=10.0), segments=[],
        )
        (project / "script.json").write_text(script.model_dump_json(), encoding="utf-8")
        activity_log.clear_activity("act")
        self.client = TestClient(app)

    def test_activity_endpoint_roundtrip(self):
        activity_log.begin_stage("act", "synthesize", "合成启动")
        activity_log.log_activity("act", "synthesize", "[1/2] #0 完成")
        res = self.client.get("/api/projects/act/activity")
        self.assertEqual(res.status_code, 200, res.text)
        data = res.json()
        self.assertEqual(data["project_id"], "act")
        self.assertEqual(data["running_stage"], "synthesize")
        self.assertGreaterEqual(data["last_seq"], 2)
        messages = [e["message"] for e in data["entries"]]
        self.assertIn("合成启动", messages)
        self.assertIn("[1/2] #0 完成", messages)

    def test_activity_since_seq_query(self):
        activity_log.log_activity("act", "parse", "一")
        activity_log.log_activity("act", "parse", "二")
        first = self.client.get("/api/projects/act/activity").json()["last_seq"]
        activity_log.log_activity("act", "parse", "三")
        res = self.client.get(f"/api/projects/act/activity?since_seq={first}")
        self.assertEqual(res.status_code, 200)
        self.assertEqual([e["message"] for e in res.json()["entries"]], ["三"])

    def test_activity_rejects_bad_project(self):
        res = self.client.get("/api/projects/../etc/activity")
        self.assertIn(res.status_code, (400, 404, 422))


if __name__ == "__main__":
    unittest.main()