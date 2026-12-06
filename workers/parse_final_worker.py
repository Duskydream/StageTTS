"""独立感知解析 Worker（运行在 Final 解析环境：Banquet + 完整 DiariZen + Faster-Whisper）。

由 backend/services/task_runner.py 通过 subprocess.run 启动，进程退出时由 OS 100% 释放显存。
严禁在 env_backend 中直接导入本文件或依赖。

四阶段流水线：
  Stage 0: FFmpeg 抽取标准 WAV 并探测媒体精确时长
  Stage 1: Banquet 分离对白、歌声、伴奏和音效
  Stage 2: 完整 DiariZen 活动检测和说话人聚类
  Stage 3: 防截尾裁切和 Faster-Whisper 整段转写
  Stage 4: LLM 导演口语化翻译、情绪/动作/原声叹词标注，校验并落盘 script.json
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import importlib.metadata
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# 阶段 0 前置：在导入任何 torch/whisperx 前加载 backend/.env，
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

# PyTorch 2.6+ 默认 weights_only=True 会拦截 pyannote/lightning 的 omegaconf/Task 权重反序列化。
# 本 worker 仅在受控子进程中加载官方 WhisperX/pyannote 检查点，显式开启兼容模式。
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

from backend import config  # noqa: E402
from backend.schemas import (  # noqa: E402
    AvatarConfig,
    CharacterConfig,
    CinematicStems,
    EvidenceProvenance,
    MediaInfo,
    ModelParameters,
    ProjectScript,
    Segment,
)
from backend.services.evidence import build_source_evidence  # noqa: E402
from backend.services.translation import create_openai_client, translate_script  # noqa: E402
from workers.whisperx_aligned_segments import normalize_segments  # noqa: E402
from workers.whisperx_runtime import prepare_whisperx  # noqa: E402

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


def _enable_pyannote_torch_load_compat() -> None:
    """兼容 PyTorch 2.6+ 与 pyannote 3.x / lightning / speechbrain 在 Python 3.12 下的运行时问题。

    1. 部分 lightning 版本会显式传入 weights_only=True，绕过 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD；
       此处在独立解析 worker 内对 torch.load 做一次性降级包装。
    2. speechbrain 1.0 的 LazyModule.__getattr__ 在 Python 3.12 被 inspect.stack()/getmodule()
       访问 __file__ 时会触发 inspect.getframeinfo 无限递归；对内置元属性直接抛出 AttributeError。
    """
    global _PYANNOTE_COMPAT_PATCHED
    if _PYANNOTE_COMPAT_PATCHED:
        return
    try:
        import torch

        orig_load = torch.load

        def _compat_torch_load(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get("weights_only", None) is not False:
                kwargs["weights_only"] = False
            return orig_load(*args, **kwargs)

        torch.load = _compat_torch_load  # type: ignore[assignment]
    except Exception:
        pass

    try:
        import speechbrain.utils.importutils as sb_iu

        orig_getattr = sb_iu.LazyModule.__getattr__

        def _safe_lazy_getattr(self: Any, attr: str) -> Any:
            if attr in ("__file__", "__path__", "__spec__", "__wrapped__"):
                raise AttributeError(attr)
            return orig_getattr(self, attr)

        sb_iu.LazyModule.__getattr__ = _safe_lazy_getattr  # type: ignore[method-assign]
    except Exception:
        pass

    _PYANNOTE_COMPAT_PATCHED = True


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


def _stage_banquet(extracted_wav: Path, output_dir: Path, device: str, *, hop_seconds: float | None = None) -> None:
    source_root, checkpoint = config.resolve_banquet_paths()

    hop_raw = str(hop_seconds) if hop_seconds is not None else os.getenv("BANQUET_HOP_SECONDS", "").strip()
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
    deadline = time.monotonic() + config.PARSE_TIMEOUT_SEC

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
            raise RuntimeError(f"Banquet ({target_device}) 分离超时。")
        _log("Stage1", f"Banquet ({target_device}) 直接分离对白、歌声、音乐与音效")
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
                raise RuntimeError(f"Banquet ({target_device}) 分离超时。") from exc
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


def _stage_whisperx_asr_align(
    vocals_wav: Path,
    compute_type: str,
    whisper_model: str,
    device: str,
    source_lang: str | None = None,
    vad_threshold: float | None = None,
    recheck_threshold: float | None = None,
) -> Tuple[Any, Dict[str, Any], str]:
    """阶段 2：WhisperX 语音识别与词级时间戳对齐（含 CUDA OOM 自动降级 int8 / cpu）。"""
    _enable_pyannote_torch_load_compat()
    whisperx = prepare_whisperx()

    from workers.speech_segmentation import ASR_MAX_SPEECH_SECONDS, ASR_VAD_THRESHOLD, enable_sentence_vad

    audio = whisperx.load_audio(str(vocals_wav))
    vad_threshold = vad_threshold if vad_threshold is not None else ASR_VAD_THRESHOLD

    candidates: List[Tuple[str, str, int]] = []
    if device == "cuda":
        if compute_type == "float16":
            candidates.append(("cuda", "float16", 8))
        candidates.append(("cuda", "int8", 4))
    candidates.append(("cpu", "int8", 4))

    result: Optional[Dict[str, Any]] = None
    used_device = "cpu"
    last_exc: Optional[BaseException] = None

    for dev, ctype, batch_size in candidates:
        model = None
        try:
            _log("Stage2", f"加载 WhisperX 模型 {whisper_model} (device={dev}, compute_type={ctype})...")
            model = whisperx.load_model(
                whisper_model,
                device=dev,
                compute_type=ctype,
                language=source_lang,
                vad_options={"vad_onset": vad_threshold, "vad_offset": vad_threshold},
            )
            vad_adapter = (enable_sentence_vad(model) if recheck_threshold is None
                           else enable_sentence_vad(model, recheck_threshold))
            result = model.transcribe(audio, batch_size=batch_size, chunk_size=ASR_MAX_SPEECH_SECONDS)
            used_device = dev
            _log(
                "Stage2",
                f"ASR 完成：识别语言={result.get('language', 'unknown')}，初稿片段数={len(result.get('segments', []))}",
            )
            break
        except Exception as exc:
            last_exc = exc
            if dev == "cuda" and (_is_cuda_oom(exc) or "float16" in str(exc).lower()):
                _log("Stage2", f"CUDA ({ctype}) 失败，准备降级重试：{str(exc)[:180]}")
            else:
                _log("Stage2", f"WhisperX ({dev}/{ctype}) 异常，尝试下一方案：{str(exc)[:180]}")
        finally:
            if model is not None:
                del model
            _release_cuda_memory()

    if result is None:
        raise RuntimeError(f"WhisperX 语音识别全部方案失败: {last_exc}")

    detected_lang = str(result.get("language") or "")
    if detected_lang and result.get("segments"):
        align_attempts = [used_device, "cpu"] if used_device == "cuda" else ["cpu"]
        for align_dev in align_attempts:
            align_model = None
            try:
                _log("Stage2", f"加载词级对齐模型 (lang={detected_lang}, device={align_dev})...")
                align_model, metadata = whisperx.load_align_model(
                    language_code=detected_lang,
                    device=align_dev,
                )
                result = whisperx.align(
                    result["segments"],
                    align_model,
                    metadata,
                    audio,
                    align_dev,
                    return_char_alignments=False,
                )
                _log("Stage2", f"词级时间戳对齐完成 ({align_dev})")
                break
            except Exception as exc:
                _log("Stage2", f"词级对齐 ({align_dev}) 跳过/降级：{str(exc)[:180]}")
            finally:
                if align_model is not None:
                    del align_model
                _release_cuda_memory()

    if getattr(vad_adapter, "last_chunks", None) and vad_adapter.duration is not None:
        result["vad_chunks"] = vad_adapter.last_chunks
        result["vad_duration"] = vad_adapter.duration
        result["vad_recheck_regions"] = getattr(vad_adapter, "recheck_regions", [])
    return audio, result, detected_lang


def _speaker_settings(device: str) -> dict:
    return {
        "python": config.ENV_DIARIZATION_PYTHON,
        "model_path": str(config.DIARIZEN_MODEL_PATH or ""),
        "embedding_path": str(config.DIARIZEN_EMBEDDING_PATH or ""),
        "device": device, "batch_size": config.DIARIZEN_BATCH_SIZE,
        "timeout": config.PARSE_TIMEOUT_SEC,
    }


def _stage_diarize(
    audio: Path | None,
    aligned_result: Dict[str, Any],
    device: str,
    skip_diarization: bool,
    evidence_context: Optional[Dict[str, Any]] = None,
    prepared_segments: Optional[List[Dict[str, Any]]] = None,
    clustering_parameters: dict[str, float] | None = None,
) -> List[Dict[str, Any]]:
    """Cluster the final source audio clips without modifying their boundaries."""
    from workers.speaker_pipeline import assign_interval, run_speaker_job

    original = aligned_result.get("segments") or []
    normalized = (copy.deepcopy(prepared_segments) if prepared_segments is not None
                  else normalize_segments(original, semantic_cuts=frozenset()))
    if evidence_context is not None:
        evidence_context.update(raw_segments=copy.deepcopy(original), diarization_spans=[],
                                exclusive_spans=[], fallback_reason=None, diarization_backend="diarizen")
    if skip_diarization:
        if evidence_context is not None:
            evidence_context["fallback_reason"] = "diarization_skipped"
        for part in normalized:
            part.update(speaker="UNKNOWN", speaker_needs_review=True, speaker_fallback_reason="diarization_skipped")
            for word in part["words"]:
                word["speaker"] = None
        return normalized

    if audio is None:
        raise ValueError("DiariZen clustering requires the source dialogue audio")
    _log("Stage3", f"DiariZen 声纹聚类 (device={device})")
    settings = _speaker_settings(device)
    if clustering_parameters:
        settings["clustering_parameters"] = clustering_parameters
    units = {part["id"]: {
        "id": part["id"],
        "start": part["source_audio_start"] if part.get("source_audio_start") is not None else part["start"],
        "end": part["source_audio_end"] if part.get("source_audio_end") is not None else part["end"],
    } for part in normalized}
    settings["dialogue_units"] = list(units.values())
    result = run_speaker_job(audio, settings)
    spans = result["diarization_spans"]
    assignments = {row["id"]: row for row in result["dialogue_assignments"]}
    if assignments.keys() != units.keys() or len(result["dialogue_assignments"]) != len(units):
        raise RuntimeError("DiariZen did not return one assignment per dialogue unit")

    for part in normalized:
        unit, assignment = units[part["id"]], assignments[part["id"]]
        speaker = assignment["speaker"]
        _, coverage_issue = assign_interval(unit["start"], unit["end"], spans)
        reason = ("source_overlap" if part.get("overlap_status") == "detected"
                  else assignment.get("reason") or coverage_issue)
        if not reason and part["alignment_needs_review"]:
            reason = "dialogue_alignment_needs_review"
        part.update(speaker=speaker, speaker_needs_review=bool(reason), speaker_fallback_reason=reason)
        for word in part["words"]:
            word["speaker"] = speaker if not reason and word["start"] is not None and word["end"] is not None else None

    report = audio.parent / "speaker_analysis.json"
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if evidence_context is not None:
        evidence_context.update(
            diarization_spans=spans, device=device, diarization_revision=result.get("model_revision"),
            diarization_input=result.get("clustering_input"), speaker_analysis_path=str(report),
            speaker_scope=f"sha256:{result.get('source_audio_sha256')}:whole_recording",
        )
    return normalized


def _full_speaker_settings(device: str, parameters: ModelParameters) -> dict:
    return {
        **_speaker_settings(device),
        "clustering_parameters": {
            name: value for name, value in {
                "ahc_threshold": parameters.diarizen_ahc_threshold,
                "Fa": parameters.diarizen_fa,
                "Fb": parameters.diarizen_fb,
            }.items() if value is not None
        },
    }


def _stage_full_dialogue(
    audio_path: Path, device: str, parameters: ModelParameters, *,
    source_lang: str | None = None, whisper_model: str | None = None, compute_type: str = "float16",
):
    """Use full DiariZen boundaries and labels, then transcribe the same clips."""
    import soundfile as sf

    from workers.diarizen_full_worker import sha
    from workers.full_dialogue import clip_ranges, read_audio, transcribe_clips
    from workers.speaker_pipeline import run_full_speaker_job

    audio = read_audio(audio_path)
    with tempfile.TemporaryDirectory(prefix="stagetts_full_audio_") as directory:
        analysis_audio = Path(directory) / "dialogue.wav"
        sf.write(analysis_audio, audio, 16000, subtype="FLOAT")
        _log("Stage2", "完整 DiariZen WavLM＋Conformer 活动检测、WeSpeaker、PLDA、VBx")
        result = run_full_speaker_job(analysis_audio, _full_speaker_settings(device, parameters))

    rows = clip_ranges(result["diarization_spans"], len(audio) / 16000)
    if not rows:
        raise ValueError("完整 DiariZen 未检测到对白活动")
    asr_model = whisper_model or os.getenv("WHISPER_MODEL_PATH") or "large-v3"
    _log("Stage3", f"Faster-Whisper 转写 {len(rows)} 个 DiariZen 片段")
    try:
        language = transcribe_clips(
            audio, rows, model_name=asr_model, device=device,
            compute_type=compute_type if device == "cuda" else "int8", language=source_lang,
        )
    finally:
        _release_cuda_memory()

    result.update(parent_audio_path=str(audio_path), parent_audio_sha256=sha(audio_path),
                  channel_policy="ffmpeg_mono_16khz")
    report = audio_path.parent / "speaker_analysis.json"
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    context = {
        "raw_segments": [{"start": row["start"], "end": row["end"], "text": row["orig_text"], "words": []}
                         for row in rows],
        "diarization_spans": result["diarization_spans"],
        "diarization_revision": result.get("model_revision"),
        "device": device,
        "speaker_analysis_path": str(report),
        "speaker_scope": f"sha256:{result['source_audio_sha256']}:whole_recording",
        "full_diarizen": True,
        "asr_model": asr_model,
        "parameters": result.get("parameters"),
    }
    return audio, rows, language, context


def _project_media_url(path: Path, project_dir: Path, project_id: str) -> str:
    return f"/workspace/{project_id}/{path.relative_to(project_dir).as_posix()}"


def _write_project_script(path: Path, script: ProjectScript) -> None:
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        draft = Path(temp) / path.name
        draft.write_text(script.model_dump_json(indent=2), encoding="utf-8")
        draft.replace(path)


def _build_and_save_script(
    args: argparse.Namespace,
    duration: float,
    vocals_wav: Path,
    bgm_wav: Optional[Path],
    raw_segments: List[Dict[str, Any]],
    detected_lang: str,
    cinematic_stems: Optional[CinematicStems] = None,
    evidence_context: Optional[Dict[str, Any]] = None,
    audio_samples: Any = None,
    model_parameters_override: Optional[ModelParameters] = None,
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
    discovered_set = set(discovered_speakers)

    def _is_default_character(cfg: CharacterConfig) -> bool:
        if (
            cfg.gpt_weights
            or cfg.sovits_weights
            or cfg.gpt_v5_weights
            or cfg.sovits_v5_weights
            or cfg.emotion_refs
            or (cfg.speaking_style or "").strip()
        ):
            return False
        name = (cfg.display_name or "").strip()
        return (
            name in SPEAKER_LABELS
            or name == "待确认说话人"
            or (name.startswith("角色 ") and name[3:].isdigit())
        )

    characters = (
        {
            spk: cfg
            for spk, cfg in existing.characters.items()
            if spk in discovered_set or not _is_default_character(cfg)
        }
        if existing
        else {}
    )
    used_labels = {cfg.display_name for cfg in characters.values()}
    for idx, spk in enumerate(discovered_speakers):
        if spk in characters:
            if spk == "UNKNOWN":
                characters[spk] = characters[spk].model_copy(update={"display_name": "待确认说话人"})
            continue
        if spk == "UNKNOWN":
            label = "待确认说话人"
        else:
            label = next((cand for cand in SPEAKER_LABELS if cand not in used_labels), None)
            if label is None:
                n = len(SPEAKER_LABELS) + 1
                while f"角色 {n}" in used_labels:
                    n += 1
                label = f"角色 {n}"
        used_labels.add(label)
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
    if audio_samples is not None:
        from backend.services.dialogue_cues import (
            attach_speech_cues,
            exclude_quiet_training_clips,
            load_subtitle_references,
        )

        attach_speech_cues(segments, raw_segments, audio_samples, final_duration)
        exclude_quiet_training_clips(segments)
        load_subtitle_references(segments, args.output_dir, None if is_audio_only else args.input)

    evidence = None
    if evidence_context is not None:
        digest = hashlib.sha256()
        with args.input.open("rb") as source_file:
            for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
                digest.update(chunk)
        source_id = f"sha256:{digest.hexdigest()}"
        def package_version(name: str) -> str | None:
            try:
                return importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                return None
        full = evidence_context.get("full_diarizen", False)
        asr_package = "faster-whisper" if full else "whisperx"
        asr_details = {
            "window_source": "diarizen_full", "timestamp_granularity": "segment",
        } if full else {
            "asr_max_speech_seconds": 8.0, "asr_min_silence_seconds": 0.25,
            "timestamp_granularity": "word_or_unknown",
        }
        provenance = [
            EvidenceProvenance(stage="asr",
                               model=evidence_context.get("asr_model") or getattr(args, "whisper_model", None) or "large-v3",
                               model_version=package_version(asr_package), source_id=source_id,
                               parameters={"audio_source": "dialogue", "language": detected_lang,
                                           "text_source": "audio_asr_only", "subtitle_input": False,
                                           **asr_details}),
            EvidenceProvenance(stage="diarization", model="BUT-FIT/diarizen-wavlm-large-s80-md-v2",
                               model_version=evidence_context.get("diarization_revision"), source_id=source_id,
                               parameters={"audio_source": "dialogue", "device": evidence_context.get("device"),
                                           "fallback_reason": evidence_context.get("fallback_reason"),
                                           "speaker_scope": evidence_context.get("speaker_scope"),
                                           "speaker_analysis_path": evidence_context.get("speaker_analysis_path"),
                                           "timestamp_correction_policy": ("derived_clip_padding_raw_activity_unchanged"
                                                                           if full else "fixed_dialogue_clip_ranges"),
                                           "activity_kind": "official_frame_activity" if full else "dialogue_unit_cluster",
                                           "configuration": json.dumps(evidence_context["parameters"], sort_keys=True)
                                           if full and evidence_context.get("parameters") else None}),
        ]
        evidence = build_source_evidence(
            evidence_context.get("raw_segments") or [], evidence_context.get("diarization_spans") or [],
            segments, source_id=source_id, provenance=provenance,
            fallback_reason=evidence_context.get("fallback_reason"),
            exclusive_spans=evidence_context.get("exclusive_spans") or [],
            raw_generation=evidence_context.get("raw_generation"),
            speaker_scope=evidence_context.get("speaker_scope"),
        )

        if existing and existing.evidence and existing.evidence.source_id == source_id:
            reviewed_by_text: dict[str, list[Segment]] = defaultdict(list)
            for prior in existing.segments:
                text = prior.orig_text.strip()
                if prior.speaker_reviewed_by_user and prior.speaker in characters and text:
                    reviewed_by_text[text].append(prior)
            matches: list[tuple[Segment, Segment]] = []
            for row in segments:
                candidates = [prior for prior in reviewed_by_text.get(row.orig_text.strip(), [])
                              if abs(prior.dub_start - row.dub_start) <= 0.15
                              and abs(prior.end - row.end) <= 0.15]
                if len(candidates) == 1:
                    matches.append((row, candidates[0]))
            counts = Counter(prior.id for _, prior in matches)
            for row, prior in matches:
                if counts[prior.id] == 1:
                    row.speaker = prior.speaker
                    row.speaker_reviewed_by_user = True
                    row.speaker_needs_review = False
                    row.speaker_fallback_reason = None

    script = ProjectScript(
        project_id=project_id,
        mode=args.mode,
        source_lang=getattr(args, "source_lang", None) or (existing.source_lang if existing else None) or detected_lang or None,
        glossary=existing.glossary if existing else {},
        parse_backend="whisperx_diarizen",
        show_bible=existing.show_bible if existing else None,
        model_parameters=model_parameters_override if model_parameters_override is not None else (existing.model_parameters if existing else None),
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

    if args.skip_llm or not config.is_llm_configured():
        _log("Stage4", "跳过翻译或未配置 LLM，保留识别原文")
    elif segments:
        translated = translate_script(script, create_openai_client(), lambda message: _log("Stage4", message))
        _log("Stage4", f"已翻译 {len(translated)}/{len(segments)} 条台词")

    _write_project_script(script_out, script)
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
                        help="人工声明源音频语种；留空由 ASR 检测")
    parser.add_argument("--asr-model", "--whisper-model", dest="whisper_model",
                        help="本地 Faster-Whisper 模型目录或已缓存模型名称")
    parser.add_argument("--compute-type", default="float16", choices=("float16", "int8_float16", "int8", "float32"))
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
    parser.add_argument("--skip-diarization", action="store_true", help="以旧 WhisperX 切分执行纯转写，角色标为待确认")
    parser.add_argument("--skip-llm", action="store_true", help="跳过 LLM 翻译与情绪标注")
    parser.add_argument("--diarizen-ahc-threshold", type=float, default=None, help="覆盖 DiariZen AHC 聚类距离阈值 (0~1)")
    parser.add_argument("--diarizen-fa", type=float, default=None, help="覆盖 DiariZen VBx Fa 参数 (0~1)")
    parser.add_argument("--diarizen-fb", type=float, default=None, help="覆盖 DiariZen VBx Fb 参数 (0~15)")
    parser.add_argument("--reuse-stems", action="store_true", help="复用项目已有对白与伴奏分轨，跳过 Banquet 重复分离")
    return parser.parse_args()


def _cleanup_stale_cinematic_dirs(output_dir: Path, keep: Path) -> None:
    keep_resolved = keep.resolve()
    for candidate in output_dir.iterdir():
        if candidate.is_dir() and candidate.name.startswith("cinematic-") and candidate.resolve() != keep_resolved:
            shutil.rmtree(candidate, ignore_errors=True)


def split_and_scan(vocals_wav: Path, device: str, parameters: ModelParameters, *,
                   source_lang: str | None = None, compute_type: str = "float16",
                   whisper_model: str = "large-v3"):
    """Run final transcription, boundary checks and pre-cluster overlap detection."""
    audio, aligned_result, detected_lang = _stage_whisperx_asr_align(
        vocals_wav=vocals_wav,
        compute_type=compute_type,
        whisper_model=whisper_model,
        device=device,
        source_lang=source_lang,
        vad_threshold=parameters.asr_vad_threshold,
        recheck_threshold=parameters.asr_recheck_vad_threshold,
    )
    from workers.dialogue_segmentation import resolve_dialogue_boundaries

    prepared = resolve_dialogue_boundaries(aligned_result, lambda message: _log("Stage3", message))
    from workers.overlap_scan import annotate_overlaps, scan_speaker_activity

    activity = None
    if prepared:
        try:
            activity = scan_speaker_activity(vocals_wav, device)
            if not activity:
                activity = None
                _log("Stage3", "pyannote 未返回说话人活动，片段标为未检查并禁止训练")
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            _log("Stage3", f"pyannote 叠话检查未完成，片段禁止训练：{exc}")
    annotate_overlaps(prepared, activity)
    if activity is not None:
        count = sum(row["overlap_status"] == "detected" for row in prepared)
        _log("Stage3", f"pyannote 发现 {count} 条叠话，已保存各说话人原片时间和禁训标记")
    return audio, aligned_result, detected_lang, prepared


def _try_reuse_existing_stems(
    saved_script: Path,
    args: argparse.Namespace,
) -> Optional[Tuple[Path, Optional[Path], Optional[CinematicStems], float, Path]]:
    """Reuse already separated dialogue/bgm stems inside output_dir when valid."""
    if not saved_script.is_file():
        return None
    try:
        current = ProjectScript.model_validate_json(saved_script.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not current.media.vocals_wav:
        return None
    try:
        vocals_wav = config.resolve_media_path(current.media.vocals_wav).resolve()
    except Exception:
        return None
    if not vocals_wav.is_file() or vocals_wav.stat().st_size <= 44 or not vocals_wav.is_relative_to(args.output_dir):
        return None

    bgm_wav: Optional[Path] = None
    if current.media.bgm_wav:
        try:
            candidate_bgm = config.resolve_media_path(current.media.bgm_wav).resolve()
            if candidate_bgm.is_file() and candidate_bgm.stat().st_size > 44 and candidate_bgm.is_relative_to(args.output_dir):
                bgm_wav = candidate_bgm
        except Exception:
            bgm_wav = None

    duration = current.media.duration if (current.media.duration or 0) > 0 else (_probe_duration(args.input) or _probe_duration(vocals_wav))
    return vocals_wav, bgm_wav, current.media.cinematic_stems, duration, vocals_wav.parent


def run_pipeline(args: argparse.Namespace) -> Path:
    if not args.input.is_file():
        raise FileNotFoundError(f"输入媒体文件不存在: {args.input}")

    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    saved_script = args.output_dir / "script.json"
    saved_parameters = json.loads(saved_script.read_text(encoding="utf-8")).get("model_parameters") if saved_script.is_file() else None
    merged_parameters = dict(saved_parameters or {})
    has_cluster_override = False
    for arg_name, field_name in (
        ("diarizen_ahc_threshold", "diarizen_ahc_threshold"),
        ("diarizen_fa", "diarizen_fa"),
        ("diarizen_fb", "diarizen_fb"),
    ):
        val = getattr(args, arg_name, None)
        if val is not None:
            merged_parameters[field_name] = val
            has_cluster_override = True
    parameters = ModelParameters.model_validate(merged_parameters)
    device = _resolve_device(args.device)
    skip_diarization = getattr(args, "skip_diarization", False)
    route = "WhisperX (ASR only)" if skip_diarization else "full DiariZen + Faster-Whisper"
    _log("Init", f"project={args.project_id}, device={device}, {route}")

    reused = _try_reuse_existing_stems(saved_script, args) if getattr(args, "reuse_stems", False) else None
    if reused is not None:
        vocals_wav, bgm_wav, cinematic_stems, duration, cinematic_dir = reused
        separation_saved = True
        if not skip_diarization:
            from workers.speaker_pipeline import run_full_speaker_job
            run_full_speaker_job(None, _full_speaker_settings(device, parameters), preflight=True)
        _log("Stage1", f"复用已有四轨（跳过 Banquet 分离）：{vocals_wav.name}")
    else:
        if getattr(args, "reuse_stems", False):
            _log("Stage1", "未找到可复用的完整四轨，回退执行 Banquet 音轨分离")
        # Publish new audio separately so a failed reparse preserves the previous script's tracks.
        cinematic_dir = Path(tempfile.mkdtemp(prefix="cinematic-", dir=args.output_dir))
        separation_saved = False
    try:
        if reused is None:
            with tempfile.TemporaryDirectory(prefix="stagetts_work_") as work_tmp:
                extracted_wav = Path(work_tmp) / "extracted_audio.wav"
                duration = _extract_wav_and_probe(args.input, extracted_wav)
                if not skip_diarization:
                    from workers.speaker_pipeline import run_full_speaker_job
                    run_full_speaker_job(None, _full_speaker_settings(device, parameters), preflight=True)
                hop_options = ({"hop_seconds": parameters.banquet_hop_seconds} if parameters.banquet_hop_seconds is not None else {})
                _stage_banquet(extracted_wav, cinematic_dir, device, **hop_options)
                vocals_wav, bgm_wav, cinematic_stems = _finish_four_stems(cinematic_dir, args.project_id)

            if saved_script.is_file():
                current = ProjectScript.model_validate_json(saved_script.read_text(encoding="utf-8"))
                # Commit a first separation without replacing media used by an existing edit.
                if not (current.media.cinematic_stems or current.segments or current.media.output_video):
                    current.media.duration = duration
                    current.media.vocals_wav = _project_media_url(vocals_wav, args.output_dir, args.project_id)
                    current.media.bgm_wav = _project_media_url(bgm_wav, args.output_dir, args.project_id)
                    current.media.cinematic_stems = cinematic_stems
                    _write_project_script(saved_script, current)
                    separation_saved = True
                    _log("Stage1", "四轨已保存到项目，可单独试听或继续语音切分")

        if skip_diarization:
            audio, aligned_result, detected_lang, prepared = split_and_scan(
                vocals_wav, device, parameters, source_lang=getattr(args, "source_lang", None),
                compute_type=getattr(args, "compute_type", "float16"),
                whisper_model=getattr(args, "whisper_model", None) or "large-v3",
            )
            evidence_context: Dict[str, Any] = {}
            raw_segments = _stage_diarize(
                vocals_wav, aligned_result, device, True, evidence_context, prepared_segments=prepared,
            )
        else:
            audio, raw_segments, detected_lang, evidence_context = _stage_full_dialogue(
                vocals_wav, device, parameters, source_lang=getattr(args, "source_lang", None),
                compute_type=getattr(args, "compute_type", "float16"),
                whisper_model=getattr(args, "whisper_model", None),
            )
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
            audio_samples=audio,
            model_parameters_override=parameters if has_cluster_override else None,
        )
    except BaseException:
        if not separation_saved:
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
