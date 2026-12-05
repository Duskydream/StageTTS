"""Unified per-project pipeline activity log (backend-authoritative, in-memory).

痛点：流程日志此前只存在于前端 Zustand 内存（仅 40 条），关闭前端或退出项目后
无法知道解析/翻译/合成/微调跑到哪了。本模块在后端按项目维护一条统一时间线：
所有阶段（parse / translate / synthesize / finetune / qa / export…）都写入这里，
前端打开项目时通过 GET /activity 恢复历史、通过 SSE /activity/stream 实时续传。

设计约束：
- 仅进程内存（用户明确选择轻量方案），重启后端即清空；不落盘、无 IO。
- 零依赖：不 import 任何 backend.services 模块，可被任意层安全引用（无循环导入）。
- 线程安全：每项目一把锁；环形缓冲防止长流程撑爆内存。
"""
from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional

MAX_ENTRIES_PER_PROJECT = 400
MAX_PROJECTS_KEPT = 16  # 防止长期运行累积过多项目条目

_lock = threading.Lock()
_activities: Dict[str, Dict[str, Any]] = {}


def _state(project_id: str) -> Dict[str, Any]:
    """Caller must hold _lock."""
    state = _activities.get(project_id)
    if state is None:
        while len(_activities) >= MAX_PROJECTS_KEPT:
            oldest = min(_activities, key=lambda pid: _activities[pid]["updated_at"])
            del _activities[oldest]
        state = _activities[project_id] = {
            "project_id": project_id,
            "entries": [],  # [{seq, ts, stage, level, message}]
            "next_seq": 1,
            "running_stage": None,
            "updated_at": time.time(),
        }
    return state


def log_activity(
    project_id: str,
    stage: str,
    message: str,
    level: str = "info",
) -> None:
    """追加一条日志。stage 如 parse/translate/synthesize/finetune/qa/export。"""
    cleaned = (message or "").strip()
    if not project_id or not cleaned:
        return
    with _lock:
        state = _state(project_id)
        state["entries"].append({
            "seq": state["next_seq"],
            "ts": round(time.time(), 3),
            "stage": stage,
            "level": level if level in ("info", "success", "warn", "error") else "info",
            "message": cleaned[:400],
        })
        state["next_seq"] += 1
        del state["entries"][:-MAX_ENTRIES_PER_PROJECT]
        state["updated_at"] = time.time()


def begin_stage(project_id: str, stage: str, message: str = "") -> None:
    """标记某阶段开始（用于前端展示「正在跑什么」）。"""
    with _lock:
        state = _state(project_id)
        state["running_stage"] = stage
        state["updated_at"] = time.time()
    if message:
        log_activity(project_id, stage, message)


def end_stage(project_id: str, stage: str, message: str = "", level: str = "success") -> None:
    with _lock:
        state = _state(project_id)
        if state["running_stage"] == stage:
            state["running_stage"] = None
        state["updated_at"] = time.time()
    if message:
        log_activity(project_id, stage, message, level)


def get_activity(
    project_id: str,
    since_seq: int = 0,
    *,
    limit: int = MAX_ENTRIES_PER_PROJECT,
) -> Dict[str, Any]:
    """返回 since_seq 之后的增量条目与当前运行状态（供轮询/SSE/前端恢复）。"""
    with _lock:
        state = _activities.get(project_id)
        if state is None:
            return {
                "project_id": project_id,
                "running_stage": None,
                "last_seq": max(0, since_seq),
                "entries": [],
                "updated_at": time.time(),
            }
        entries: List[Dict[str, Any]] = [e for e in state["entries"] if e["seq"] > since_seq]
        if len(entries) > limit:
            entries = entries[-limit:]
        return {
            "project_id": project_id,
            "running_stage": state["running_stage"],
            "last_seq": state["next_seq"] - 1,
            "entries": entries,
            "updated_at": state["updated_at"],
        }


def clear_activity(project_id: str) -> None:
    with _lock:
        _activities.pop(project_id, None)

def rename_project_activity(project_id: str, new_project_id: str) -> None:
    """项目改名后把内存中的活动时间线迁移到新 project_id。"""
    with _lock:
        state = _activities.pop(project_id, None)
        if state is None:
            return
        state["project_id"] = new_project_id
        state["updated_at"] = time.time()
        _activities[new_project_id] = state


def running_stage(project_id: str) -> Optional[str]:
    with _lock:
        state = _activities.get(project_id)
        return state["running_stage"] if state else None
