"""项目重命名：文件夹改名并同步 script.json / 历史快照里的内嵌路径。

项目没有独立的显示名：workspace/{project_id} 的文件夹名、script.json 的
project_id 字段以及媒体引用路径共用同一个标识。重命名必须三处一起改，
否则改名后媒体路径、历史快照和前端打开的剧本都会指向旧目录。
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Dict, Union

from backend import config
from backend.services.activity_log import rename_project_activity

_RENAME_ATTEMPTS = 6
_RENAME_RETRY_DELAY = 0.25


def _safe_project_dir(project_id: str) -> Path:
    workspace_root = config.WORKSPACE_DIR.resolve()
    directory = (workspace_root / project_id).resolve()
    if directory.parent != workspace_root:
        raise ValueError(f"非法项目路径: {project_id}")
    return directory


def _rename_with_retry(source: Path, target: Path) -> None:
    """Windows 上目录内只要有文件被占用（播放器/导出/杀毒），改名就是 WinError 5。

    这类占用大多是瞬时的，短暂重试即可；一直占用则把 PermissionError 交给
    调用方映射成「文件被占用」而不是裸 500。
    """
    for attempt in range(_RENAME_ATTEMPTS):
        try:
            source.rename(target)
            return
        except PermissionError:
            if attempt == _RENAME_ATTEMPTS - 1:
                raise
            time.sleep(_RENAME_RETRY_DELAY)


def _atomic_write_text(file_path: Path, text: str) -> None:
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=file_path.parent, delete=False, suffix=".tmp"
    ) as temp_file:
        temp_file.write(text)
        temp_path = temp_file.name
    try:
        os.replace(temp_path, file_path)
    except OSError:
        Path(temp_path).unlink(missing_ok=True)
        raise


def _rewrite_json_references(root: Path, old_id: str, new_id: str) -> int:
    """改写项目目录内所有 JSON 的路径前缀与 project_id 字段。

    先把全部改写结果算出来再落盘：中途失败时逐个还原已写文件，避免留下
    一半指向新名字、一半指向旧名字的悬空引用。
    """
    path_pattern = re.compile(r"workspace/" + re.escape(old_id) + r"(?=[/\"\\]|$)")
    id_pattern = re.compile(r'("project_id"\s*:\s*)"' + re.escape(old_id) + r'"')
    pending = []
    for file_path in root.rglob("*.json"):
        if not file_path.is_file():
            continue
        original = file_path.read_text(encoding="utf-8")
        updated = path_pattern.sub(f"workspace/{new_id}", original)
        updated = id_pattern.sub(lambda match: f'{match.group(1)}"{new_id}"', updated)
        if updated == original:
            continue
        json.loads(updated)
        pending.append((file_path, original, updated))

    written = []
    try:
        for file_path, original, updated in pending:
            _atomic_write_text(file_path, updated)
            written.append((file_path, original))
    except OSError:
        for file_path, original in reversed(written):
            try:
                _atomic_write_text(file_path, original)
            except OSError:
                pass
        raise
    return len(pending)


def rename_project_files(project_id: str, new_project_id: str) -> Dict[str, Union[str, int]]:
    """校验调用方已验证的两个 ID，移动目录并更新所有持久化引用。"""
    source = _safe_project_dir(project_id)
    target = _safe_project_dir(new_project_id)
    if not (source / "script.json").is_file():
        raise FileNotFoundError(f"未找到项目剧本: {project_id}")
    if target.exists():
        raise ValueError(f"目标项目已存在: {new_project_id}")

    _rename_with_retry(source, target)
    try:
        rewritten = _rewrite_json_references(target, project_id, new_project_id)
    except Exception:
        try:
            _rename_with_retry(target, source)
        except OSError:
            raise RuntimeError(
                f"项目目录已改名为 {new_project_id}，但引用改写失败且目录名无法回滚，"
                f"请手动把目录改回 {project_id}"
            ) from None
        raise
    rename_project_activity(project_id, new_project_id)
    return {
        "status": "renamed",
        "project_id": project_id,
        "new_project_id": new_project_id,
        "rewritten_files": rewritten,
    }
