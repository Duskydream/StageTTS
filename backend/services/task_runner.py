"""重算力任务调度与 8GB 显存防 OOM 单任务队列锁。"""

from __future__ import annotations

import atexit
import ipaddress
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional
from urllib.parse import urlparse

import httpx
import psutil

from backend import config


class GpuBusyError(RuntimeError):
    """当已有 GPU 重任务在运行时，拒绝并发请求以防止 8GB 显存 OOM。"""


class ParseWorkerError(RuntimeError):
    """解析子进程无法完成任务。"""


class GpuTaskLock:
    """支持同线程重入、跨线程立即拒绝的单任务互斥锁。

    - 同线程内调用（如 agent_chat -> synthesize_segments -> 反思重合成）可安全重入；
    - 跨线程并发调用立即抛出 GpuBusyError，避免在 RTX 5060 8GB 上同时触发多路显存峰值。
    """

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._owner_thread_id: Optional[int] = None
        self._depth: int = 0

    def is_locked(self) -> bool:
        with self._guard:
            return self._depth > 0

    def acquire(self) -> None:
        tid = threading.get_ident()
        with self._guard:
            if self._depth > 0 and self._owner_thread_id != tid:
                raise GpuBusyError("GPU 单任务队列忙：已有解析或语音合成任务正在执行，请稍后再试。")
            self._owner_thread_id = tid
            self._depth += 1

    def release(self) -> None:
        tid = threading.get_ident()
        with self._guard:
            if self._depth == 0 or self._owner_thread_id != tid:
                return
            self._depth -= 1
            if self._depth == 0:
                self._owner_thread_id = None


_gpu_task_lock = GpuTaskLock()

# ---------------------------------------------------------------------------
# RTX 5060 8GB 按需启停管理器：
#   - 平时不常驻 GPT-SoVITS（0 显存占用）
#   - 轮到解析 (env_parse) 前自动关闭 GPT-SoVITS，交出 100% 显存
#   - 轮到语音合成 (env_tts) 时自动按需拉起 GPT-SoVITS，连贯精修期间保持热驻留
# ---------------------------------------------------------------------------
_tts_proc_lock = threading.Lock()
_tts_proc: Optional[subprocess.Popen[Any]] = None
_active_tts_engine: Optional[str] = None
_tts_log_fp: Optional[Any] = None
_tts_config_dir: tempfile.TemporaryDirectory | None = None


def _active_tts_engine_id() -> str:
    from backend.services.tts_settings import read_tts_engine

    return read_tts_engine()


def _tts_url_for_engine(engine: str) -> str:
    return config.tts_api_url(engine)


def _probe_tts_ready(timeout: float = 1.0, api_url: str | None = None) -> bool:
    target = (api_url or _tts_url_for_engine(_active_tts_engine_id())).rstrip("/")
    try:
        resp = httpx.get(f"{target}/", timeout=timeout)
        return resp.status_code < 500
    except httpx.HTTPError:
        return False


def _terminate_process_tree(proc: subprocess.Popen[Any], grace_sec: float = 5.0) -> None:
    """跨平台优雅终止子进程及其派生子进程，超时后强制清理进程树。"""
    if proc.poll() is not None:
        return
    pid = getattr(proc, "pid", None)
    real_pid = pid if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 else None

    if os.name == "nt":
        if real_pid is not None:
            try:
                subprocess.run(
                    ["taskkill", "/T", "/F", "/PID", str(real_pid)],
                    capture_output=True,
                    timeout=5,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=grace_sec)
                return
            except subprocess.TimeoutExpired:
                pass
        if proc.poll() is None:
            proc.kill()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pass
        return

    if real_pid is not None:
        try:
            os.killpg(real_pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            proc.terminate()
    else:
        proc.terminate()

    try:
        proc.wait(timeout=grace_sec)
        return
    except subprocess.TimeoutExpired:
        pass

    if real_pid is not None:
        try:
            os.killpg(real_pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            proc.kill()
    else:
        proc.kill()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass


def ensure_tts_stopped() -> bool:
    """停止后端持有的 TTS 推理进程，等它退出后才释放句柄。"""
    global _tts_proc, _active_tts_engine, _tts_log_fp, _tts_config_dir
    stopped = False
    with _tts_proc_lock:
        if _tts_proc is not None:
            if _tts_proc.poll() is None:
                _terminate_process_tree(_tts_proc, grace_sec=6.0)
                stopped = True
            _tts_proc = None
        _active_tts_engine = None
        if _tts_log_fp is not None:
            try:
                _tts_log_fp.close()
            except Exception:
                pass
            _tts_log_fp = None
        if _tts_config_dir is not None:
            _tts_config_dir.cleanup()
            _tts_config_dir = None

    if stopped:
        # 清理权重切换缓存，确保下次重启后按需重新加载角色权重
        try:
            from backend.services.tts_client import reset_active_weights_cache

            reset_active_weights_cache()
        except Exception:
            pass
        # 给 Windows WDDM 驱动 1 秒时间回收显存
        time.sleep(1.0)
    return stopped


def _loopback_endpoint_port(api_url: str) -> tuple[str, int] | None:
    endpoint = urlparse(api_url)
    host = endpoint.hostname or "localhost"
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if address and address.is_unspecified:
        host = "127.0.0.1" if address.version == 4 else "::1"
        address = ipaddress.ip_address(host)
    if host == "localhost" or (address and address.is_loopback):
        port = endpoint.port or (443 if endpoint.scheme == "https" else 80)
        return host, port
    return None


def _is_listening(endpoint: tuple[str, int]) -> bool:
    try:
        with socket.create_connection(endpoint, timeout=0.5):
            return True
    except OSError:
        return False


def _stop_verified_tts_listeners(port: int, expected_script: Path) -> bool:
    expected_script = expected_script.resolve()
    try:
        listeners = psutil.net_connections(kind="tcp")
        owner = psutil.Process().username()
    except (OSError, psutil.Error):
        return False

    stopped = False
    checked_pids = {os.getpid()}
    for listener in listeners:
        if (listener.status != psutil.CONN_LISTEN or listener.pid is None
                or listener.pid in checked_pids or listener.laddr.port != port):
            continue
        address = ipaddress.ip_address(listener.laddr.ip)
        if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
            address = address.ipv4_mapped
        if not (address.is_loopback or address.is_unspecified):
            continue
        checked_pids.add(listener.pid)
        try:
            process = psutil.Process(listener.pid)
            if process.username() != owner:
                continue
            command = process.cmdline()
            if not command or not re.fullmatch(
                r"pythonw?(?:\d+(?:\.\d+)*)?(?:\.exe)?", Path(command[0]).name, re.IGNORECASE,
            ):
                continue
            script_arg = next((arg for arg in command[1:] if arg not in {"-u", "-B", "-O", "-OO"}), "")
            if not script_arg or script_arg.startswith("-"):
                continue
            script = Path(script_arg)
            if not script.is_absolute():
                script = Path(process.cwd()) / script
            if script.resolve() != expected_script:
                continue
            if not any(
                conn.status == psutil.CONN_LISTEN and conn.laddr == listener.laddr
                for conn in process.net_connections(kind="tcp")
            ):
                continue
            process.terminate()
            process.wait(timeout=5)
            stopped = True
        except (OSError, psutil.Error):
            continue
    return stopped


def stop_local_tts_listeners() -> str:
    """Release only verified, same-user listeners for configured local runtimes."""
    targets = []
    for engine in ("gpt_sovits", "gpt_sovits_v5"):
        root, _, _ = config.gpt_sovits_runtime(engine)
        url = _tts_url_for_engine(engine)
        if root and url:
            targets.append((url, root / "api_v2.py"))
    if config.COSYVOICE3_ROOT and config.COSYVOICE3_MODEL_DIR:
        targets.append((config.COSYVOICE3_API_URL, config.WORKERS_DIR / "cosyvoice3_server.py"))
    with gpu_task_guard():
        stopped = ensure_tts_stopped()
        for url, entry in targets:
            endpoint = _loopback_endpoint_port(url)
            if endpoint and _is_listening(endpoint):
                stopped = _stop_verified_tts_listeners(endpoint[1], entry) or stopped
                if _is_listening(endpoint):
                    raise GpuBusyError(f"端口 {endpoint[1]} 仍在监听，无法核验并停止该进程")
        if stopped:
            from backend.services.tts_client import reset_active_weights_cache

            reset_active_weights_cache()
        return "已停止本机配音监听" if stopped else "没有可停止的本机配音监听"


def _prepare_gpu_for_parse() -> None:
    try:
        stopped = config.TTS_AUTO_MANAGE and ensure_tts_stopped()
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GpuBusyError("无法确认受管 TTS 服务已退出，请停止该服务后重试解析。") from exc

    checked: set[tuple[str, int]] = set()
    urls = [config.TTS_API_URL]
    if config.GPT_SOVITS_V5_ROOT or config.GPT_SOVITS_V5_API_URL:
        urls.append(_tts_url_for_engine("gpt_sovits_v5"))
    if config.COSYVOICE3_ROOT is not None and config.COSYVOICE3_MODEL_DIR is not None:
        urls.append(config.COSYVOICE3_API_URL)
    for api_url in urls:
        local = _loopback_endpoint_port(api_url)
        if local is None or local in checked:
            continue
        checked.add(local)
        host, port = local
        try:
            with socket.create_connection((host, port), timeout=0.5):
                pass
        except OSError:
            pass
        else:
            raise GpuBusyError(
                f"本机 TTS 端口 {port} 仍在监听，可能占用同一张显卡。"
                "请停止手动启动的服务后重试，或将对应 API URL 指向另一台机器。"
            )
    if stopped:
        _record_parse_line("[parse_worker][Init] 已确认受管 TTS 服务退出")


def _build_tts_launch_spec(
    engine: str, host: str, port: int,
) -> tuple[list[str], Path, tempfile.TemporaryDirectory | None] | None:
    if engine == "cosyvoice3":
        server_script = config.WORKERS_DIR / "cosyvoice3_server.py"
        cv_root = config.COSYVOICE3_ROOT
        model_dir = config.COSYVOICE3_MODEL_DIR
        python_cmd = config.COSYVOICE3_PYTHON.strip()
        python_valid = bool(
            python_cmd and (Path(python_cmd).is_file() or shutil.which(python_cmd) is not None)
        )
        if (
            not server_script.is_file()
            or cv_root is None
            or not (cv_root / "cosyvoice" / "cli" / "cosyvoice.py").is_file()
            or model_dir is None
            or not (model_dir / "cosyvoice3.yaml").is_file()
            or not python_valid
        ):
            return None
        cmd = [
            python_cmd,
            "-u",
            str(server_script),
            "-a",
            host,
            "-p",
            str(port),
            "--model-dir",
            str(model_dir),
            "--cosyvoice-root",
            str(cv_root),
        ]
        return cmd, config.ROOT_DIR, None

    if engine == "gpt_sovits_v5":
        from backend.services.tts_settings import _missing_engine_files

        if missing := _missing_engine_files("gpt_sovits_v5"):
            raise RuntimeError(f"GPT-SoVITS V5 尚未就绪，缺少：{', '.join(missing)}")
    root, python_cmd, config_path = config.gpt_sovits_runtime(engine)
    if root is None:
        return None
    api_script = root / "api_v2.py"
    python_cmd = python_cmd.strip()
    python_valid = bool(
        python_cmd and (Path(python_cmd).is_file() or shutil.which(python_cmd) is not None)
    )
    if not api_script.is_file() or not python_valid:
        return None
    cmd = [python_cmd, "-u", str(api_script), "-a", host, "-p", str(port)]
    cfg_dir: tempfile.TemporaryDirectory | None = None
    if config_path and Path(config_path).is_file():
        # GPT-SoVITS writes the active weights back to its config on each switch.
        cfg_dir = tempfile.TemporaryDirectory(prefix="stagetts_tts_")
        runtime_config = Path(cfg_dir.name) / "tts.yaml"
        shutil.copyfile(config_path, runtime_config)
        cmd.extend(["-c", str(runtime_config)])
    return cmd, root, cfg_dir


def ensure_tts_running(engine: str | None = None) -> None:
    """按需启动当前所选 TTS 推理服务并等待就绪；若已在线则直接复用。"""
    global _tts_proc, _active_tts_engine, _tts_log_fp, _tts_config_dir

    selected = engine or _active_tts_engine_id()
    target_url = _tts_url_for_engine(selected)
    if selected == "gpt_sovits_v5" and (
        not target_url or target_url in {config.TTS_API_URL, config.COSYVOICE3_API_URL}
    ):
        raise RuntimeError("GPT-SoVITS V5 需要独立的 GPT_SOVITS_V5_API_URL")

    with _tts_proc_lock:
        switching_managed = (
            _tts_proc is not None
            and _tts_proc.poll() is None
            and _active_tts_engine is not None
            and _active_tts_engine != selected
        )
    if switching_managed:
        ensure_tts_stopped()

    if _probe_tts_ready(timeout=1.2, api_url=target_url):
        return

    if not config.TTS_AUTO_MANAGE:
        return

    parsed = urlparse(target_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or {"cosyvoice3": 9881, "gpt_sovits_v5": 9882}.get(selected, 9880)
    spec = _build_tts_launch_spec(selected, host, port)
    if spec is None:
        return
    cmd, cwd_path, cfg_dir = spec
    label = {"cosyvoice3": "CosyVoice 3", "gpt_sovits_v5": "GPT-SoVITS V5"}.get(selected, "GPT-SoVITS")

    with _tts_proc_lock:
        if _probe_tts_ready(timeout=1.0, api_url=target_url):
            if cfg_dir is not None:
                cfg_dir.cleanup()
            return
        if _tts_proc is not None and _tts_proc.poll() is not None:
            _tts_proc = None
            _active_tts_engine = None
        if _tts_proc is None:
            from backend.services.tts_client import reset_active_weights_cache

            reset_active_weights_cache()
            if _tts_config_dir is not None:
                _tts_config_dir.cleanup()
                _tts_config_dir = None
            if _tts_log_fp is not None:
                _tts_log_fp.close()
                _tts_log_fp = None
            _tts_config_dir = cfg_dir
            config.WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
            log_path = config.WORKSPACE_DIR / "_tts_server.log"
            _tts_log_fp = log_path.open("w", encoding="utf-8", errors="replace")
            tts_env = os.environ.copy()
            tts_env.setdefault("ORT_DISABLE_MEM_PATTERN", "1")
            tts_env.setdefault("PYTHONUTF8", "1")
            _tts_proc = subprocess.Popen(
                cmd,
                cwd=str(cwd_path),
                env=tts_env,
                stdout=_tts_log_fp,
                stderr=subprocess.STDOUT,
                start_new_session=os.name != "nt",
            )
            _active_tts_engine = selected
        elif cfg_dir is not None:
            cfg_dir.cleanup()

    deadline = time.time() + config.TTS_STARTUP_TIMEOUT_SEC
    while time.time() < deadline:
        if _probe_tts_ready(timeout=1.0, api_url=target_url):
            return
        with _tts_proc_lock:
            if _tts_proc is not None and _tts_proc.poll() is not None:
                code = _tts_proc.returncode
                raise RuntimeError(
                    f"按需启动 {label} 失败 (exit={code})，请查看 workspace/_tts_server.log"
                )
        time.sleep(0.8)

    raise RuntimeError(
        f"按需启动 {label} 超时（>{int(config.TTS_STARTUP_TIMEOUT_SEC)}s），请查看 workspace/_tts_server.log"
    )


atexit.register(ensure_tts_stopped)

_parse_progress_lock = threading.Lock()
_parse_progress: Dict[str, Any] = {
    "active": False,
    "project_id": None,
    "stage": "idle",
    "logs": [],
    "log_count": 0,
    "error": None,
    "updated_at": 0.0,
}
_STAGE_TAG_RE = re.compile(r"^\[parse_worker\]\[([^\]]+)\]\s*(.*)$")


def _reset_parse_progress(project_id: str) -> None:
    from backend.services.activity_log import begin_stage

    begin_stage(project_id, "parse", "媒体解析已启动（人声分离/识别/说话人聚类/LLM 标注）")
    with _parse_progress_lock:
        _parse_progress.update(
            {
                "active": True,
                "project_id": project_id,
                "stage": "Init",
                "logs": [],
                "log_count": 0,
                "error": None,
                "updated_at": time.time(),
            }
        )


def _record_parse_line(line: str) -> None:
    cleaned = line.strip()
    if not cleaned:
        return
    match = _STAGE_TAG_RE.match(cleaned)
    with _parse_progress_lock:
        if match:
            _parse_progress["stage"] = match.group(1)
            entry = f"[{match.group(1)}] {match.group(2)}"
        elif any(
            kw in cleaned
            for kw in ("Detected language", "Loading diarization", "Downloading:", "ERROR", "Traceback")
        ):
            entry = cleaned[:220]
        else:
            return
        _parse_progress["logs"] = (_parse_progress["logs"] + [entry])[-60:]
        _parse_progress["log_count"] += 1
        _parse_progress["updated_at"] = time.time()
        project_id = _parse_progress["project_id"]
    if project_id:
        from backend.services.activity_log import log_activity

        log_activity(
            project_id, "parse", entry,
            "error" if ("ERROR" in entry or "Traceback" in entry) else "info",
        )


def _finish_parse_progress(error: Optional[str] = None) -> None:
    with _parse_progress_lock:
        _parse_progress["active"] = False
        if error:
            _parse_progress["stage"] = "Error"
            _parse_progress["error"] = error
        else:
            _parse_progress["stage"] = "Done"
        _parse_progress["updated_at"] = time.time()
        project_id = _parse_progress["project_id"]
    if project_id:
        from backend.services.activity_log import end_stage

        if error:
            end_stage(project_id, "parse", f"媒体解析失败：{error[:300]}", "error")
        else:
            end_stage(project_id, "parse", "媒体解析完成")


def get_parse_progress(project_id: Optional[str] = None) -> Dict[str, Any]:
    """返回当前或最近一次 parse_worker 实时阶段与日志（供前端轮询驱动节点状态）。"""
    with _parse_progress_lock:
        if project_id and _parse_progress["project_id"] not in (None, project_id):
            return {
                "active": False,
                "project_id": project_id,
                "stage": "idle",
                "logs": [],
                "log_count": 0,
                "error": None,
                "updated_at": time.time(),
            }
        return {
            "active": bool(_parse_progress["active"]),
            "project_id": _parse_progress["project_id"],
            "stage": _parse_progress["stage"],
            "logs": list(_parse_progress["logs"]),
            "log_count": _parse_progress["log_count"],
            "error": _parse_progress["error"],
            "updated_at": _parse_progress["updated_at"],
        }


def is_gpu_busy() -> bool:
    """检查当前是否有 GPU 重任务正在执行。"""
    return _gpu_task_lock.is_locked()


def read_gpu_memory() -> List[Dict[str, Any]]:
    """读取本机 NVIDIA GPU 的整卡显存占用，单位为 MiB。"""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return []
    try:
        result = subprocess.run(
            [nvidia_smi, "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return []

    devices = []
    for line in result.stdout.splitlines():
        try:
            name, used, total = line.rsplit(",", 2)
            used_mib, total_mib = int(used), int(total)
        except ValueError:
            continue
        if name.strip() and total_mib > 0 and used_mib >= 0:
            devices.append({"name": name.strip(), "used_mib": used_mib, "total_mib": total_mib})
    return devices


@contextmanager
def gpu_task_guard() -> Iterator[None]:
    """保护 GPU 重算力任务的上下文管理器（并发冲突时抛出 GpuBusyError）。"""
    _gpu_task_lock.acquire()
    try:
        yield
    finally:
        _gpu_task_lock.release()


def probe_media_duration(media_path: Path) -> float:
    """通过 ffprobe 提取音视频文件精确时长（秒），失败时返回 0.0。"""
    if not media_path.is_file() or shutil.which("ffprobe") is None:
        return 0.0
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(media_path),
    ]
    try:
        res = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        payload = json.loads(res.stdout or "{}")
        duration_raw = payload.get("format", {}).get("duration")
        return max(0.0, round(float(duration_raw), 3)) if duration_raw else 0.0
    except Exception:
        return 0.0


def run_parse_worker(
    project_id: str,
    input_path: Path,
    target_lang: str = "zh",
    mode: str = "video_dubbing",
    source_lang: str | None = None,
    natural_polish: bool = True,
    web_search: bool = False,
    parse_backend: str = "moss",
    compute_type: str | None = None,
    device: str | None = None,
    skip_llm: bool = False,
    whisper_model: str | None = None,
    diarizen_ahc_threshold: float | None = None,
    diarizen_fa: float | None = None,
    diarizen_fb: float | None = None,
    reuse_stems: bool = False,
) -> Path:
    """启动所选解析 worker，各自使用独立模型环境。

    GPU 推理框架不在 env_backend 中导入；全过程由 gpu_task_guard 串行化。
    """
    if not input_path.is_file():
        raise FileNotFoundError(f"待解析输入媒体文件不存在: {input_path}")
    if parse_backend not in {"moss", "whisperx_diarizen"}:
        raise ValueError(f"不支持的解析方式：{parse_backend}")
    use_final = parse_backend == "whisperx_diarizen"
    worker = config.WORKERS_DIR / "parse_final_worker.py" if use_final else config.PARSE_WORKER_SCRIPT
    if not worker.is_file():
        raise FileNotFoundError(f"未找到解析 Worker 脚本: {worker}")
    python_bin = config.ENV_FINAL_PARSE_PYTHON if use_final else config.ENV_PARSE_PYTHON
    if not python_bin or (not Path(python_bin).is_file() and shutil.which(python_bin) is None):
        setting = "ENV_FINAL_PARSE_PYTHON" if use_final else "ENV_PARSE_PYTHON"
        raise ParseWorkerError(f"请检查解析环境配置 {setting}，找不到 Python 可执行文件")

    try:
        banquet_root, banquet_checkpoint = config.resolve_banquet_paths()
    except RuntimeError as exc:
        raise ParseWorkerError(str(exc)) from exc

    output_dir = config.WORKSPACE_DIR / project_id
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        python_bin,
        str(worker),
        "--project-id",
        project_id,
        "--input",
        str(input_path),
        "--output-dir",
        str(output_dir),
        "--target-lang",
        target_lang,
        "--mode",
        mode,
    ]

    if source_lang:
        cmd.extend(["--source-lang", source_lang])
    if device in {"auto", "cuda", "cpu"}:
        cmd.extend(["--device", device])
    if skip_llm:
        cmd.append("--skip-llm")
    if use_final:
        if compute_type in {"float16", "int8_float16", "int8", "float32"}:
            cmd.extend(["--compute-type", compute_type])
        if whisper_model and whisper_model.strip():
            cmd.extend(["--asr-model", whisper_model.strip()])
        if diarizen_ahc_threshold is not None:
            cmd.extend(["--diarizen-ahc-threshold", str(diarizen_ahc_threshold)])
        if diarizen_fa is not None:
            cmd.extend(["--diarizen-fa", str(diarizen_fa)])
        if diarizen_fb is not None:
            cmd.extend(["--diarizen-fb", str(diarizen_fb)])
        if reuse_stems:
            cmd.append("--reuse-stems")
    else:
        if not natural_polish:
            cmd.append("--no-natural-polish")
        if web_search:
            cmd.append("--web-search")

    sub_env = os.environ.copy()
    sub_env["PYTHONUTF8"] = "1"
    sub_env["BANQUET_ROOT"] = str(banquet_root)
    sub_env["BANQUET_CHECKPOINT"] = str(banquet_checkpoint)
    if config.HF_HOME:
        sub_env["HF_HOME"] = config.HF_HOME
    if config.HUGGINGFACE_HUB_CACHE:
        sub_env["HUGGINGFACE_HUB_CACHE"] = config.HUGGINGFACE_HUB_CACHE
    if config.TORCH_HOME:
        sub_env["TORCH_HOME"] = config.TORCH_HOME
    if config.HF_TOKEN:
        sub_env["HF_TOKEN"] = config.HF_TOKEN
    from backend.services.llm_settings import get_llm_snapshot
    llm = get_llm_snapshot()
    sub_env.update(
        LLM_API_KEY=llm.api_key,
        LLM_BASE_URL=llm.base_url,
        LLM_MODEL=llm.model,
        DIRECTOR_LLM_API_KEY=llm.director_api_key,
        DIRECTOR_LLM_BASE_URL=llm.director_base_url,
        DIRECTOR_LLM_MODEL=llm.director_model,
        STAGETTS_LLM_SNAPSHOT="1",
    )

    with gpu_task_guard():
        _reset_parse_progress(project_id)
        # 外层总超时同样按媒体时长动态计算：Banquet 分离 ~1.15x 实时，
        # 加上后续识别/翻译，按 5x 音频时长 + 600s 下限；探测失败回退到配置值。
        media_seconds = probe_media_duration(input_path)
        dynamic_timeout = max(config.PARSE_TIMEOUT_SEC, media_seconds * 5.0 + 600.0) if media_seconds else config.PARSE_TIMEOUT_SEC
        try:
            _prepare_gpu_for_parse()
        except GpuBusyError as exc:
            _finish_parse_progress(error=str(exc))
            raise
        collected_lines: List[str] = []
        # 子进程输出只存在内存里，后端一重启就查不到失败原因（例如 OOM 落在哪个阶段）。
        parse_log_path = output_dir / "parse.log"
        parse_log = None
        proc: Optional[subprocess.Popen[str]] = None
        try:
            parse_log = parse_log_path.open("w", encoding="utf-8", errors="replace")
            parse_log.write(f"# {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
            parse_log.flush()
            proc = subprocess.Popen(
                cmd,
                cwd=str(config.ROOT_DIR),
                env=sub_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                start_new_session=os.name != "nt",
            )

            def _drain_stdout() -> None:
                assert proc is not None and proc.stdout is not None
                for raw_line in proc.stdout:
                    collected_lines.append(raw_line)
                    try:
                        if parse_log is not None:
                            parse_log.write(raw_line)
                            parse_log.flush()
                    except ValueError:
                        pass  # 超时收尾已关闭日志句柄，剩余行仍进内存与活动时间线
                    _record_parse_line(raw_line)

            reader = threading.Thread(target=_drain_stdout, daemon=True)
            reader.start()
            try:
                returncode = proc.wait(timeout=dynamic_timeout)
            except subprocess.TimeoutExpired as exc:
                _terminate_process_tree(proc, grace_sec=0.5)
                reader.join(timeout=3)
                err_msg = f"parse_worker 执行超时（>{dynamic_timeout:.0f}s）"
                _finish_parse_progress(error=err_msg)
                raise ParseWorkerError(err_msg) from exc

            reader.join(timeout=5)
        except ParseWorkerError:
            raise
        except Exception as exc:
            err_msg = f"启动 parse_worker 失败: {exc}"
            _finish_parse_progress(error=err_msg)
            raise ParseWorkerError(err_msg) from exc
        finally:
            if parse_log is not None:
                parse_log.close()

        if returncode != 0:
            tail = "".join(collected_lines).strip()[-800:]
            err_msg = (
                f"parse_worker 子进程异常退出 (code={returncode}): {tail or '无日志输出'}"
                f"（完整日志：{parse_log_path}）"
            )
            _finish_parse_progress(error=err_msg)
            raise ParseWorkerError(err_msg)

        script_path = output_dir / "script.json"
        if not script_path.is_file():
            err_msg = "parse_worker 已退出，但没有生成 script.json"
            _finish_parse_progress(error=err_msg)
            raise ParseWorkerError(err_msg)
        _finish_parse_progress()
    return script_path
