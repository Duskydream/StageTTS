"""独立感知解析 Worker（运行在 env_parse：PyTorch cu128 + Banquet + WhisperX + pyannote）。

由 backend/services/task_runner.py 通过 subprocess.run 启动，进程退出时由 OS 100% 释放显存。
严禁在 env_backend 中直接导入本文件或依赖。

四阶段流水线：
  Stage 0: FFmpeg 抽取标准 WAV 并探测媒体精确时长
  Stage 1: Banquet 分离对白、歌声、伴奏和音效
  Stage 2: WhisperX 语音识别 + 词级时间戳对齐（含 CUDA OOM 自动降级 int8 / cpu）
  Stage 3: pyannote 3.x 说话人聚类（跳过、缺失 Token 或失败时标记 UNKNOWN 待人工确认）
  Stage 4: LLM 导演口语化翻译、情绪/动作/原声叹词标注，校验并落盘 script.json
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import wave
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# 阶段 0 前置：在导入任何 torch 前加载 backend/.env，
# 确保 HF_HOME / HUGGINGFACE_HUB_CACHE / TORCH_HOME 严格落盘到配置的 F 盘缓存目录。
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from dotenv import load_dotenv

    _env_file = ROOT_DIR / "backend" / ".env"
    if _env_file.is_file():
        load_dotenv(_env_file, override=False)
except ImportError:
    pass

from backend import config  # noqa: E402
from backend.schemas import (  # noqa: E402
    AvatarConfig,
    CharacterConfig,
    CinematicStems,
    EvidenceProvenance,
    MediaInfo,
    ProjectScript,
    Segment,
)
from backend.services.evidence import build_source_evidence  # noqa: E402
from backend.services.translation import create_director_client, create_openai_client, translate_script  # noqa: E402
from workers.moss_segmentation import refine_moss_segments  # noqa: E402

SPEAKER_PALETTE = [
    "#3b82f6",
    "#10b981",
    "#f59e0b",
    "#ec4899",
    "#8b5cf6",
    "#06b6d4",
    "#ef4444",
    "#84cc16",
]
SPEAKER_LABELS = ["角色 A", "角色 B", "角色 C", "角色 D", "角色 E", "角色 F"]
AUDIO_ONLY_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac", ".opus"}


def _log(stage: str, message: str) -> None:
    print(f"[parse_worker][{stage}] {message}", flush=True)


def _is_cuda_oom(exc: BaseException) -> bool:
    text = str(exc).lower()
    return (
        "out of memory" in text
        or "cudaerrormemoryallocation" in text
        or "cublas_status_alloc_failed" in text
        or "no kernel image" in text
    )


def _release_cuda_memory() -> None:
    """阶段间主动释放 Python 引用与 CUDA 缓存，防止 8GB 显卡阶段叠加 OOM。"""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except ImportError:
        pass


def _resolve_device(requested: str) -> str:
    if requested in {"cuda", "cpu"}:
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


_PYANNOTE_COMPAT_PATCHED = False


def _probe_duration(media_path: Path) -> float:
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
        raw = json.loads(res.stdout or "{}").get("format", {}).get("duration")
        return max(0.0, round(float(raw), 3)) if raw else 0.0
    except Exception:
        return 0.0


def _extract_wav_and_probe(input_path: Path, work_wav: Path) -> float:
    """用 FFmpeg 将任意音视频统一抽取为 48kHz stereo WAV（与 Banquet 采样率一致）。"""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("未在系统 PATH 中找到 ffmpeg，无法抽取音频。")
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "48000",
        "-ac",
        "2",
        str(work_wav),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    if proc.returncode != 0 or not work_wav.is_file():
        tail = (proc.stderr or proc.stdout or "").strip()[-500:]
        raise RuntimeError(f"FFmpeg 抽取音频失败 (code={proc.returncode}): {tail}")

    duration = _probe_duration(input_path) or _probe_duration(work_wav)
    _log("Stage0", f"音频抽取完成 ({work_wav.name})，媒体时长 {duration:.2f}s")
    return duration


_ACTIVE_BANQUET_PROC: Optional[subprocess.Popen[str]] = None


def _kill_banquet_tree(proc_obj: subprocess.Popen[str]) -> None:
    pid = getattr(proc_obj, "pid", None)
    real_pid = pid if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 else None
    if real_pid is None:
        proc_obj.kill()
        proc_obj.wait()
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(real_pid)],
                capture_output=True,
                timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
        if proc_obj.poll() is None:
            proc_obj.kill()
    else:
        try:
            os.killpg(real_pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            proc_obj.kill()
    proc_obj.wait()


def _handle_sigterm(_signum: int, _frame: Any) -> None:
    proc_obj = _ACTIVE_BANQUET_PROC
    if proc_obj is not None and proc_obj.poll() is None:
        _kill_banquet_tree(proc_obj)
    raise SystemExit(143)


# CPU 回退的实测速度约为此倍数的实时时长；用于判断回退是否可能跑完。
_BANQUET_CPU_REALTIME_FACTOR = 8.0


def _stage_banquet(extracted_wav: Path, output_dir: Path, device: str) -> None:
    source_root, checkpoint = config.resolve_banquet_paths()

    hop_raw = os.getenv("BANQUET_HOP_SECONDS", "").strip()
    hop_args: List[str] = []
    if hop_raw:
        try:
            hop_seconds = float(hop_raw)
        except ValueError as exc:
            raise RuntimeError(f"BANQUET_HOP_SECONDS 配置非法：{hop_raw}") from exc
        if not (0 < hop_seconds <= 4.0):
            raise RuntimeError(f"BANQUET_HOP_SECONDS 必须在 (0, 4.0] 秒范围内，当前为 {hop_raw}")
        hop_args = ["--hop-seconds", str(hop_seconds)]

    env = os.environ.copy()
    env.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
    env["PYTHONUTF8"] = "1"
    devices = ("cuda", "cpu") if device == "cuda" else ("cpu",)
    # Banquet GPU 分离实测约 1.15x 实时（1331s 音频需 ~1500s）。
    # 原硬编码 900s 会让 >13 分钟的视频跑到一半被掐断。按音频时长动态计算：
    # 3x 系数 + 900s 下限，留足 CPU 回退（OOM 重试）余量。
    try:
        import wave as _wave
        with _wave.open(str(extracted_wav), "rb") as _wf:
            _audio_seconds = _wf.getnframes() / max(1, _wf.getframerate())
    except Exception:
        _audio_seconds = 900.0
    banquet_timeout = max(900.0, _audio_seconds * 3.0)
    _log("Stage1", f"Banquet 分离超时上限 {banquet_timeout:.0f}s（音频 {_audio_seconds:.0f}s × 3）")
    deadline = time.monotonic() + banquet_timeout

    def _drain_banquet(stream: Any, lines: deque[str]) -> None:
        if stream is None:
            return
        for raw_line in stream:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("[banquet] "):
                _log("Stage1", line.removeprefix("[banquet] ").strip())
            else:
                lines.append(line)

    for target_device in devices:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(f"Banquet ({target_device}) 分离超时（>{banquet_timeout:.0f}s）。")
        _log("Stage1", f"Banquet ({target_device}) 直接分离对白、歌声、音乐与音效")
        if target_device == "cuda":
            # 8GB 显存下即使总量够，碎片化也会报 OOM；可扩展段分配能显著减少这类失败。
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        else:
            env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        cmd = [
            sys.executable,
            str(ROOT_DIR / "workers/banquet_worker.py"),
            "--source-root",
            str(source_root),
            "--checkpoint",
            str(checkpoint),
            "--input",
            str(extracted_wav),
            "--output-dir",
            str(output_dir),
            "--device",
            target_device,
            *hop_args,
        ]
        global _ACTIVE_BANQUET_PROC
        output_lines: deque[str] = deque(maxlen=200)
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            start_new_session=os.name != "nt",
        )
        _ACTIVE_BANQUET_PROC = proc
        reader = threading.Thread(target=_drain_banquet, args=(proc.stdout, output_lines), daemon=True)
        reader.start()
        try:
            try:
                returncode = proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired as exc:
                _kill_banquet_tree(proc)
                reader.join(timeout=3)
                raise RuntimeError(f"Banquet ({target_device}) 分离超时（>{banquet_timeout:.0f}s）。") from exc
            except BaseException:
                if proc.poll() is None:
                    _kill_banquet_tree(proc)
                reader.join(timeout=3)
                raise
            reader.join(timeout=5)
        finally:
            if proc.stdout is not None:
                proc.stdout.close()
            _ACTIVE_BANQUET_PROC = None
        if returncode == 0:
            return
        detail = "\n".join(output_lines).strip()
        if target_device == "cpu" or not _is_cuda_oom(RuntimeError(detail)):
            suffix = detail[-600:] if detail else "无错误输出"
            raise RuntimeError(f"Banquet ({target_device}) 分离失败 (code={returncode})：{suffix}")
        _log("Stage1", "Banquet CUDA 显存不足，改用 CPU 重试")
        cpu_seconds = _audio_seconds * _BANQUET_CPU_REALTIME_FACTOR
        if cpu_seconds > deadline - time.monotonic():
            _log("Stage1", f"提醒：CPU 重试预计约 {cpu_seconds / 60:.0f} 分钟，可能超出本次时限；"
                           "释放显存后重跑解析通常更快（停止配音服务、关闭浏览器硬件加速）。")


def _ffmpeg_filter_help(filter_name: str) -> str:
    """Return `ffmpeg -h filter=<name>` output, or empty text if unavailable."""
    try:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-h", f"filter={filter_name}"],
            capture_output=True, text=True, errors="replace", timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if proc.returncode != 0:
        return ""
    text = proc.stdout + proc.stderr
    if "Unknown filter" in text or f"Filter {filter_name}" not in text:
        return ""
    return text


def _ffmpeg_filter_has_option(help_text: str, option: str) -> bool:
    for line in help_text.splitlines():
        name = line.strip().split("<", 1)[0].strip()
        if name == option:
            return True
    return False


def _build_bgm_filter(inputs: int = 3) -> str:
    """Build a BGM mix filter compatible with both old and new FFmpeg builds."""
    filters: List[str] = []
    amix_help = _ffmpeg_filter_help("amix")
    if _ffmpeg_filter_has_option(amix_help, "normalize"):
        filters.append(f"amix=inputs={inputs}:duration=first:normalize=0")
    elif _ffmpeg_filter_has_option(amix_help, "weights"):
        filters.append(f"amix=inputs={inputs}:duration=first:weights={' '.join(['1'] * inputs)}")
    else:
        # Legacy amix always renormalizes; compensate approximately by input count.
        filters.append(f"amix=inputs={inputs}:duration=first")
        filters.append(f"volume={inputs}")

    limiter_help = _ffmpeg_filter_help("alimiter")
    if not limiter_help:
        filters.append("volume=0.98")
        return ",".join(filters)

    limiter_options = ["limit=0.98"]
    if _ffmpeg_filter_has_option(limiter_help, "level"):
        limiter_options.append("level=0")
    if _ffmpeg_filter_has_option(limiter_help, "latency"):
        limiter_options.append("latency=1")
    filters.append("alimiter=" + ":".join(limiter_options))
    return ",".join(filters)


def _finish_four_stems(output_dir: Path, project_id: str) -> Tuple[Path, Path, CinematicStems]:
    tracks = {stem: output_dir / f"{stem}.wav" for stem in ("dialogue", "singing", "music", "effects")}
    if not all(path.is_file() and path.stat().st_size > 44 for path in tracks.values()):
        raise RuntimeError("影视四轨分离未生成完整的对白、歌声、音乐、音效 WAV 文件。")

    bgm_path = output_dir / "bgm.wav"
    amix_filter = _build_bgm_filter(3)
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y",
         "-i", str(tracks["effects"]), "-i", str(tracks["music"]), "-i", str(tracks["singing"]),
         "-filter_complex", amix_filter,
         "-c:a", "pcm_s16le", str(bgm_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=900,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"影视背景轨合成失败：{proc.stderr[-600:]}")
    if not bgm_path.is_file() or bgm_path.stat().st_size <= 44:
        raise RuntimeError("影视背景轨合成结果为空，请检查分离音轨后重试。")

    stems = CinematicStems(**{
        stem: _project_media_url(path, output_dir.parent, project_id) for stem, path in tracks.items()
    })
    _log("Stage1", "四轨分离完成，交接对白轨至解析后端")
    return tracks["dialogue"], bgm_path, stems


def _moss_model_request() -> Dict[str, Any]:
    if not config.MOSS_MODEL_PATH or not config.MOSS_REVISION or not config.MOSS_CUSTOM_CODE_APPROVED:
        raise RuntimeError("MOSS backend is not configured: local model/revision/custom-code approval required; no automatic fallback")
    return {"id": "OpenMOSS-Team/MOSS-Transcribe-Diarize", "local_path": str(config.MOSS_MODEL_PATH),
            "revision": config.MOSS_REVISION, "transformers_version": config.MOSS_TRANSFORMERS_VERSION,
            "torch_version": config.MOSS_TORCH_VERSION, "custom_code_approved": config.MOSS_CUSTOM_CODE_APPROVED}


def _preflight_moss(device: str) -> None:
    from workers.moss_worker import validate_request
    try:
        validate_request({"version": "1.0", "model": _moss_model_request(),
                          "source": {"id": "preflight", "kind": "dialogue"},
                          "device": "cuda:0" if device == "cuda" else "cpu",
                          "max_audio_seconds": config.MOSS_MAX_AUDIO_SECONDS,
                          "max_new_tokens": config.MOSS_MAX_NEW_TOKENS}, model_only=True)
    except (OSError, ValueError, TypeError, importlib.metadata.PackageNotFoundError) as exc:
        raise RuntimeError(f"MOSS preflight failed before separation: {exc}; no automatic fallback") from exc


def _stage_moss_transcribe(vocals_wav: Path, device: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any], str]:
    """Joint ASR/speaker generation with source segment timestamps, not word alignment."""
    from workers.moss_worker import run_request as run_moss

    if not config.MOSS_MODEL_PATH or not config.MOSS_REVISION or not config.MOSS_CUSTOM_CODE_APPROVED:
        raise RuntimeError("MOSS backend is not configured: local model/revision/custom-code approval required; no automatic fallback")
    source_digest = hashlib.sha256()
    with vocals_wav.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            source_digest.update(chunk)
    source_id = f"sha256:{source_digest.hexdigest()}"
    with tempfile.TemporaryDirectory(prefix="moss_input_", dir=vocals_wav.parent) as temporary:
        mono = Path(temporary) / "dialogue_16k.wav"
        conversion = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(vocals_wav),
             "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(mono)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
        )
        if conversion.returncode != 0 or not mono.is_file():
            raise RuntimeError(f"MOSS explicit 16k mono conversion failed: {conversion.stderr[-500:]}")
        request = {
            "version": "1.0", "model": _moss_model_request(),
            "source": {"id": source_id, "kind": "dialogue", "audio_path": str(mono.resolve()),
                       "window_id": "whole_recording"},
            "device": "cuda:0" if device == "cuda" else "cpu",
            "max_audio_seconds": config.MOSS_MAX_AUDIO_SECONDS,
            "max_new_tokens": config.MOSS_MAX_NEW_TOKENS,
        }
        try:
            result = run_moss(request)
        finally:
            _release_cuda_memory()
    if result.get("status") not in {"ok", "partial"} or not result.get("segments"):
        raise RuntimeError(f"MOSS transcription did not complete: {result.get('error') or result.get('review_reasons')}; no automatic fallback")
    # A token-limit/invalid stream must be reviewed before publishing a source script.
    blocking_reasons = [reason for reason in result.get("review_reasons", [])
                        if reason != "source_wave_tail_within_explicit_0.05s_budget_tolerance"]
    if blocking_reasons:
        raise RuntimeError(f"MOSS generation requires review before import: {blocking_reasons}")
    scope_hash = hashlib.sha256(f"{source_id}:whole_recording".encode()).hexdigest()[:12]
    raw_segments, candidates, spans = [], [], []
    for row in result["segments"]:
        label = str(row.get("speaker") or "UNKNOWN")
        speaker = f"MOSS_{scope_hash}_{label}" if label != "UNKNOWN" else "UNKNOWN"
        raw_segments.append({"start": row["start"], "end": row["end"], "text": row["text"], "words": [],
                             "generated_start": row.get("generated_start", row["start"]),
                             "generated_end": row.get("generated_end", row["end"]),
                             "review_reasons": [*row.get("review_reasons", []), *result.get("review_reasons", [])]})
        candidates.append({
            "start": row["start"],
            "end": row["end"],
            "speaker": speaker,
            "orig_text": row["text"],
            "words": [],
            "alignment_needs_review": True,
            "alignment_granularity": "segment",
            "timing_source": "moss_joint_generated",
            "segment_timing_needs_review": True,
            "speaker_needs_review": True,
            "speaker_fallback_reason": "moss_joint_generated_segment_requires_review",
        })
        if speaker != "UNKNOWN":
            spans.append({"start": row["start"], "end": row["end"], "speaker": speaker,
                          "review_reasons": ["moss_joint_generated_activity_unvalidated", *row.get("review_reasons", [])]})
    normalized = refine_moss_segments(
        candidates,
        vocals_wav,
        duration=result.get("duration_seconds"),
    )
    context = {"raw_segments": raw_segments, "diarization_spans": spans, "exclusive_spans": [],
               "fallback_reason": "moss_joint_generated_segment_requires_review", "backend": "moss",
               "raw_generation": result["raw_text"], "speaker_scope": f"{source_id}:whole_recording",
               "model_revision": config.MOSS_REVISION, "device": request["device"],
               "source_audio_id": source_id,
               "source_wave_duration": result.get("duration_seconds"),
               "input_audio_budget_seconds": result.get("audio_budget_seconds"),
               "input_media_tail_tolerance_seconds": result.get("media_tail_tolerance_seconds"),
               "preprocessing": "ffmpeg_pcm16_mono_16000_whole_recording"}
    return normalized, context, ""


def _project_media_url(path: Path, project_dir: Path, project_id: str) -> str:
    return f"/workspace/{project_id}/{path.relative_to(project_dir).as_posix()}"


def _build_and_save_script(
    args: argparse.Namespace,
    duration: float,
    vocals_wav: Path,
    bgm_wav: Optional[Path],
    raw_segments: List[Dict[str, Any]],
    detected_lang: str,
    cinematic_stems: Optional[CinematicStems] = None,
    evidence_context: Optional[Dict[str, Any]] = None,
) -> Path:
    """组装并通过 Pydantic v2 强校验后落盘 workspace/{project_id}/script.json。"""
    project_id = args.project_id
    script_out = args.output_dir / "script.json"
    existing = ProjectScript.model_validate_json(script_out.read_text(encoding="utf-8")) if script_out.is_file() else None
    input_ext = args.input.suffix.lower()
    is_audio_only = input_ext in AUDIO_ONLY_EXTS

    source_video_url: Optional[str] = None
    if not is_audio_only:
        # 若输入文件位于 output_dir 内，直接映射标准 /workspace/{id}/{filename}
        if args.input.resolve().parent == args.output_dir.resolve():
            source_video_url = f"/workspace/{project_id}/{args.input.name}"
        else:
            copied_input = args.output_dir / f"input{input_ext or '.mp4'}"
            if not copied_input.exists():
                shutil.copyfile(args.input, copied_input)
            source_video_url = f"/workspace/{project_id}/{copied_input.name}"

    discovered_speakers = list(dict.fromkeys(seg["speaker"] for seg in raw_segments))
    characters = dict(existing.characters) if existing else {}
    for idx, spk in enumerate(discovered_speakers):
        if spk in characters:
            if spk == "UNKNOWN":
                characters[spk] = characters[spk].model_copy(update={"display_name": "待确认说话人"})
            continue
        label = "待确认说话人" if spk == "UNKNOWN" else (
            SPEAKER_LABELS[idx] if idx < len(SPEAKER_LABELS) else f"角色 {idx + 1}"
        )
        color = SPEAKER_PALETTE[idx % len(SPEAKER_PALETTE)]
        avatar_slot = "host_a" if idx % 2 == 0 else "host_b"
        characters[spk] = CharacterConfig(
            display_name=label,
            color=color,
            gpt_weights=None,
            sovits_weights=None,
            emotion_refs={},
            avatar=AvatarConfig(
                type="live2d",
                model_url=f"/assets/models/{avatar_slot}/model3.json",
            ),
        )

    for seg in raw_segments:
        if "alignment_granularity" not in seg:
            has_word_alignment = bool(seg.get("words")) and not seg.get("alignment_needs_review", True)
            seg["alignment_granularity"] = "word" if has_word_alignment else "unknown"
            seg["timing_source"] = "forced_alignment" if has_word_alignment else "unknown"
    segments = [
        Segment(**seg, target_text=seg["orig_text"], target_lang=args.target_lang, action="idle")
        for seg in raw_segments
    ]

    max_seg_end = max((s.end for s in segments), default=0.0)
    final_duration = round(max(duration, max_seg_end), 3)

    evidence = None
    if evidence_context is not None:
        digest = hashlib.sha256()
        with args.input.open("rb") as source_file:
            for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
                digest.update(chunk)
        source_id = f"sha256:{digest.hexdigest()}"
        provenance = [
            EvidenceProvenance(stage="asr", model="OpenMOSS-Team/MOSS-Transcribe-Diarize",
                               model_version=evidence_context.get("model_revision"),
                               source_id=source_id,
                               parameters={"audio_source": "dialogue", "language": getattr(args, "source_lang", None) or detected_lang or None,
                                           "timestamp_granularity": "segment",
                                           "preprocessing": evidence_context.get("preprocessing"),
                                           "source_audio_id": evidence_context.get("source_audio_id"),
                                           "source_wave_duration": evidence_context.get("source_wave_duration"),
                                           "input_audio_budget_seconds": evidence_context.get("input_audio_budget_seconds"),
                                           "input_media_tail_tolerance_seconds": evidence_context.get("input_media_tail_tolerance_seconds"),
                                           "source_language_kind": "user_declared" if getattr(args, "source_lang", None) else (
                                               "model_detected" if detected_lang else "unknown")}),
            EvidenceProvenance(stage="diarization", model="OpenMOSS-Team/MOSS-Transcribe-Diarize",
                               model_version=evidence_context.get("model_revision"),
                               source_id=source_id,
                               parameters={"audio_source": "dialogue", "device": evidence_context.get("device"),
                                           "fallback_reason": evidence_context.get("fallback_reason"),
                                           "speaker_scope": evidence_context.get("speaker_scope"),
                                           "timestamp_correction_policy": "clamp_source_bounds_tolerance_0.05s",
                                           "activity_kind": "joint_generated_derived_timestamps"}),
        ]
        evidence = build_source_evidence(
            evidence_context.get("raw_segments") or [], evidence_context.get("diarization_spans") or [],
            segments, source_id=source_id, provenance=provenance,
            fallback_reason=evidence_context.get("fallback_reason"),
            exclusive_spans=evidence_context.get("exclusive_spans") or [],
            raw_generation=evidence_context.get("raw_generation"),
            speaker_scope=evidence_context.get("speaker_scope"),
        )

    script = ProjectScript(
        project_id=project_id,
        mode=args.mode,
        parse_backend="moss",
        model_parameters=existing.model_parameters if existing else None,
        source_lang=getattr(args, "source_lang", None) or (existing.source_lang if existing else None) or detected_lang or None,
        glossary=existing.glossary if existing else {},
        media=MediaInfo(
            source_video=source_video_url,
            vocals_wav=_project_media_url(vocals_wav, args.output_dir, project_id),
            bgm_wav=_project_media_url(bgm_wav, args.output_dir, project_id) if bgm_wav else None,
            cinematic_stems=cinematic_stems,
            output_video=None,
            duration=final_duration,
            bgm_volume=0.75,
        ),
        characters=characters,
        segments=segments,
        evidence=evidence,
    )

    if evidence_context and evidence_context.get("backend") == "moss" and not script.source_lang:
        _log("Stage3", "MOSS未检测源语种，请到翻译设置确认原声语言；确认前自动参考不可用，不能用目标语种代填")
    if args.skip_llm or not config.is_llm_configured():
        _log("Stage4", "跳过翻译或未配置 LLM，保留识别原文")
    elif segments:
        translator_client = create_openai_client()
        director_client = create_director_client(translator_client)
        translated = translate_script(
            script,
            translator_client,
            lambda message: _log("Stage4", message),
            enable_analysis=(not args.no_natural_polish) or args.web_search,
            enable_polish=not args.no_natural_polish,
            enable_web_search=args.web_search,
            director_client=director_client,
        )
        _log("Stage4", f"已翻译 {len(translated)}/{len(segments)} 条台词")
        if script.source_lang:
            try:
                from backend.services.emotion_routing import build_character_emotion_refs

                populated = build_character_emotion_refs(
                    script,
                    overwrite=False,
                    log=lambda message: _log("Stage4", message),
                )
                if populated:
                    summary = "、".join(
                        f"{spk}({len(emos)})" for spk, emos in populated.items()
                    )
                    _log("Stage4", f"已自动匹配角色多情绪参考音：{summary}")
            except Exception as exc:
                _log("Stage4", f"自动匹配多情绪参考音跳过：{exc}")

    with tempfile.TemporaryDirectory(dir=args.output_dir) as temp:
        draft = Path(temp) / script_out.name
        draft.write_text(script.model_dump_json(indent=2), encoding="utf-8")
        draft.replace(script_out)
    _log(
        "Done",
        f"script.json 生成并校验通过：{len(segments)} 条片段，{len(characters)} 个角色 -> {script_out}",
    )
    return script_out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="StageTTS 上游感知解析流水线 (env_parse)")
    parser.add_argument("--project-id", required=True, help="项目唯一 ID")
    parser.add_argument("--input", required=True, type=Path, help="源视频或源音频路径")
    parser.add_argument("--output-dir", required=True, type=Path, help="项目输出目录 workspace/{project_id}")
    parser.add_argument("--target-lang", default="zh", help="目标配音语种（默认 zh）")
    parser.add_argument("--source-lang", choices=["zh", "en", "ja", "ko", "yue"], default=None,
                        help="人工声明源音频语种；MOSS不输出语言检测，留空待确认，不使用目标语种代填")
    parser.add_argument(
        "--mode",
        default="video_dubbing",
        choices=["video_dubbing", "virtual_stage"],
        help="项目初始化模式",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="计算设备（默认 auto 自动探测 CUDA 并支持 OOM 降级）",
    )
    parser.add_argument("--skip-llm", action="store_true", help="跳过 LLM 翻译与情绪标注")
    parser.add_argument("--no-natural-polish", action="store_true", help="关闭全片剧本分析与口语润色（仅单轮直译）")
    parser.add_argument("--web-search", action="store_true", help="翻译前联网校对专有名词与译名")
    return parser.parse_args()


def _cleanup_stale_cinematic_dirs(output_dir: Path, keep: Path) -> None:
    keep_resolved = keep.resolve()
    for candidate in output_dir.iterdir():
        if candidate.is_dir() and candidate.name.startswith("cinematic-") and candidate.resolve() != keep_resolved:
            shutil.rmtree(candidate, ignore_errors=True)


def run_pipeline(args: argparse.Namespace) -> Path:
    if not args.input.is_file():
        raise FileNotFoundError(f"输入媒体文件不存在: {args.input}")

    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(args.device)
    _log("Init", f"project={args.project_id}, backend=MOSS, device={device}, revision={config.MOSS_REVISION}")
    _preflight_moss(device)

    # Publish new audio separately so a failed reparse preserves the previous script's tracks.
    cache_key = {"input": str(args.input.resolve()), "size": args.input.stat().st_size,
                 "mtime_ns": args.input.stat().st_mtime_ns,
                 "separation_version": "silence_chunks_v1", "hop_seconds": os.getenv("BANQUET_HOP_SECONDS", "")}
    cached = None
    for folder in sorted(args.output_dir.glob("cinematic-*")):
        marker = folder / "separation_complete.json"
        try:
            if json.loads(marker.read_text(encoding="utf-8")) == cache_key and all((folder / (name + ".wav")).is_file() for name in ("dialogue", "singing", "music", "effects", "bgm")):
                cached = folder
                break
        except (OSError, ValueError):
            pass
    cinematic_dir = cached or Path(tempfile.mkdtemp(prefix="cinematic-", dir=args.output_dir))
    try:
        with tempfile.TemporaryDirectory(prefix="stagetts_work_") as work_tmp:
            extracted_wav = Path(work_tmp) / "extracted_audio.wav"
            duration = _extract_wav_and_probe(args.input, extracted_wav)
            with wave.open(str(extracted_wav), "rb") as extracted_audio:
                waveform_duration = extracted_audio.getnframes() / extracted_audio.getframerate()
            if not 0 < waveform_duration <= min(config.MOSS_MAX_AUDIO_SECONDS, 5400.0) + 0.05:
                raise RuntimeError(f"MOSS initial audio budget exceeded or unknown waveform duration: {waveform_duration:.6f}s; "
                                   "audio exceeds configured MOSS input limit (maximum 90 minutes)")
            if cached is None:
                _stage_banquet(extracted_wav, cinematic_dir, device)
            else:
                _log("Stage1", "复用已完成且输入未改变的 Banquet 分轨")
            vocals_wav, bgm_wav, cinematic_stems = _finish_four_stems(cinematic_dir, args.project_id)
            (cinematic_dir / "separation_complete.json").write_text(json.dumps(cache_key), encoding="utf-8")

        _log("Stage2", "MOSS 联合转写及句级时间")
        raw_segments, evidence_context, detected_lang = _stage_moss_transcribe(vocals_wav, device)
        review_count = sum(seg["alignment_needs_review"] or seg["speaker_needs_review"] for seg in raw_segments)
        if review_count:
            _log("Stage3", f"{review_count} 条片段的原文范围或说话人待人工校对")
        script_out = _build_and_save_script(
            args=args,
            duration=duration,
            vocals_wav=vocals_wav,
            bgm_wav=bgm_wav,
            raw_segments=raw_segments,
            detected_lang=detected_lang,
            cinematic_stems=cinematic_stems,
            evidence_context=evidence_context,
        )
    except BaseException:
        if not (cinematic_dir / "separation_complete.json").is_file():
            shutil.rmtree(cinematic_dir, ignore_errors=True)
        raise

    _cleanup_stale_cinematic_dirs(args.output_dir, keep=cinematic_dir)
    return script_out


def main() -> None:
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sigterm)
    args = parse_args()
    try:
        run_pipeline(args)
    finally:
        _release_cuda_memory()


if __name__ == "__main__":
    main()
