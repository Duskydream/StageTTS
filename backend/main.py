"""StageTTS 主后端 FastAPI 入口（运行在 env_backend，纯 CPU 0 显存占用）。"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from typing import AsyncIterator, Dict, List, Literal
from urllib.parse import urlparse

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, Response, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend import config
from backend.agent.orchestrator import run_agent_chat, run_auto_qa_loop
from backend.agent.tools import (
    load_project_script,
    project_task_guard,
    render_final_video,
    save_project_script,
    synthesize_project,
)
from backend.schemas import (
    ActivityLogResponse,
    AgentAutoQaRequest,
    AgentChatRequest,
    AgentChatResponse,
    ClearDubbingRequest,
    ClearDubbingResponse,
    ExportDirOption,
    ExportDirsResponse,
    GpuStatusResponse,
    HealthResponse,
    MediaInfo,
    ModelParameters,
    ParseRequest,
    ParseStatusResponse,
    ProjectListResponse,
    ProjectMetricsResponse,
    ProjectMode,
    ProjectScript,
    ReanalyzeAcousticsResponse,
    ReferencePreview,
    ReferenceUploadResponse,
    RenderRequest,
    RenderResponse,
    ReRefineRequest,
    ReRefineResponse,
    ScriptSnapshotListResponse,
    SpeakerVerifyRequest,
    SpeakerVerifyResponse,
    StageAssetDeleteResponse,
    StageAssetsResponse,
    StageAutoDirectRequest,
    StageAutoDirectResponse,
    StageLive2DAsset,
    StageMediaAsset,
    StagePreset,
    StagePresetCreateRequest,
    StagePresetDeleteResponse,
    StagePresetListResponse,
    StageSpritePackAsset,
    SubtitleLayout,
    SynthesizeRequest,
    SynthesizeResponse,
    TranslationRequest,
    TranslationResponse,
    UploadResponse,
    VoicePreset,
    VoicePresetCreateRequest,
    VoicePresetDeleteResponse,
    VoicePresetListResponse,
)
from backend.services import stage_assets, stage_director, stage_exporter
from backend.services.cache_cleanup import cleanup_stage_caches
from backend.services.cluster_training import router as cluster_training_router
from backend.services.dubbing_workflow import router as dubbing_workflow_router
from backend.services.emotion_routing import build_character_emotion_refs
from backend.services.gsv_finetune import (
    FinetuneJobStatus,
    FinetuneStartRequest,
    get_finetune_status,
    start_finetune_job,
)
from backend.services.llm_settings import (
    LLMSettingsResponse,
    LLMSettingsTestRequest,
    LLMSettingsTestResult,
    LLMSettingsUpdate,
    get_llm_snapshot,
    save_llm_settings,
    test_llm_connection,
)
from backend.services.media_mixer import _subtitle_canvas, check_ffmpeg_available
from backend.services.project_rename import rename_project_files
from backend.services.references import automatic_reference, store_reference_audio
from backend.services.subtitles import generate_ass_subtitles
from backend.services.task_runner import (
    GpuBusyError,
    ParseWorkerError,
    ensure_tts_stopped,
    get_parse_progress,
    gpu_task_guard,
    is_gpu_busy,
    probe_media_duration,
    read_gpu_memory,
    run_parse_worker,
    stop_local_tts_listeners,
)
from backend.services.text_normalization import normalize_tts_lang
from backend.services.training_settings import (
    InferenceModelUpdate,
    TrainingSettings,
    TrainingSettingsResponse,
    apply_inference_base_model,
    save_training_settings,
    training_settings_response,
)
from backend.services.translation import (
    LLMNotConfiguredError,
    LLMServiceError,
    create_director_client,
    create_openai_client,
    translate_script,
)
from backend.services.tts_client import (
    TTSServiceUnavailableError,
    check_tts_service,
)
from backend.services.tts_settings import (
    TtsSettings,
    TtsSettingsResponse,
    read_tts_engine,
    save_tts_engine,
    tts_settings_response,
)
from backend.services.voice_presets import (
    create_voice_preset,
    delete_voice_preset,
    list_voice_presets,
)

# 确保挂载目录存在，避免 StaticFiles 初始化报错
config.WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
config.ASSETS_DIR.mkdir(parents=True, exist_ok=True)

_PROJECT_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

# 与 batch_update_segments 的判定保持一致：这些字段一变，已生成的配音就不再适用。
_AUDIO_INVALIDATING_FIELDS = (
    "speaker", "target_text", "target_lang", "emotion", "keep_original",
    "speed_factor", "start", "end", "orig_text",
)


@asynccontextmanager
async def _app_lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Run lightweight cache cleanup on backend startup without blocking readiness."""
    try:
        cleanup_stage_caches()
    except Exception:
        pass
    yield


app = FastAPI(
    title="StageTTS Backend API",
    version="0.2.0",
    description="基于剧本中间表示 script.json 与 Agent 协同的多角色配音及虚拟演播平台后端服务",
    lifespan=_app_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(cluster_training_router)
app.include_router(dubbing_workflow_router)

# 静态文件挂载：供前端加载视频、纯人声/BGM、单句 TTS 音频以及 Live2D/VRM 模型
# assets/models 在本机可能是指向其他盘符的目录联接/符号链接，先挂载其解析后的真实目录以避免 Starlette 报 "Paths don't have the same drive"
_models_dir = (config.ASSETS_DIR / "models").resolve()
_models_dir.mkdir(parents=True, exist_ok=True)
app.mount("/workspace", StaticFiles(directory=str(config.WORKSPACE_DIR)), name="workspace")
app.mount("/assets/models", StaticFiles(directory=str(_models_dir)), name="assets_models")
app.mount("/assets", StaticFiles(directory=str(config.ASSETS_DIR)), name="assets")


# ---------------------------------------------------------------------------
# 统一业务异常映射（保持接口错误码语义清晰）
# ---------------------------------------------------------------------------


def _err_detail(exc: Exception) -> str:
    if isinstance(exc, KeyError) and exc.args:
        return str(exc.args[0])
    return str(exc)


@app.exception_handler(GpuBusyError)
def _gpu_busy_handler(_: Request, exc: GpuBusyError) -> JSONResponse:
    return JSONResponse(status_code=409, content={"detail": _err_detail(exc)})


@app.exception_handler(ParseWorkerError)
def _parse_worker_handler(_: Request, exc: ParseWorkerError) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": _err_detail(exc)})


@app.exception_handler(TTSServiceUnavailableError)
def _tts_unavailable_handler(_: Request, exc: TTSServiceUnavailableError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": _err_detail(exc)})


@app.exception_handler(LLMNotConfiguredError)
def _llm_unconfigured_handler(_: Request, exc: LLMNotConfiguredError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": _err_detail(exc)})


@app.exception_handler(LLMServiceError)
def _llm_service_error_handler(_: Request, exc: LLMServiceError) -> JSONResponse:
    return JSONResponse(status_code=502, content={"detail": _err_detail(exc)})


@app.exception_handler(FileNotFoundError)
def _not_found_handler(_: Request, exc: FileNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": _err_detail(exc)})


@app.exception_handler(ValueError)
def _value_error_handler(_: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": _err_detail(exc)})


@app.exception_handler(RuntimeError)
def _runtime_error_handler(_: Request, exc: RuntimeError) -> JSONResponse:
    msg = _err_detail(exc)
    status_code = 400 if "导出待审核" in msg else 500
    return JSONResponse(status_code=status_code, content={"detail": msg})


@app.exception_handler(KeyError)
def _key_error_handler(_: Request, exc: KeyError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": _err_detail(exc)})


@app.exception_handler(NotImplementedError)
def _not_implemented_handler(_: Request, exc: NotImplementedError) -> JSONResponse:
    return JSONResponse(status_code=501, content={"detail": _err_detail(exc)})


def _validate_project_id(raw_id: str) -> str:
    cleaned = raw_id.strip()
    if not _PROJECT_ID_RE.match(cleaned):
        raise ValueError("project_id 仅允许字母、数字、下划线或连字符（1~64 位）")
    return cleaned


def _find_input_media(project_id: str, script: ProjectScript | None) -> Path:
    if script and script.media.source_video:
        candidate = config.resolve_media_path(script.media.source_video)
        if candidate.is_file():
            return candidate

    project_dir = config.WORKSPACE_DIR / project_id
    if project_dir.is_dir():
        for match in sorted(project_dir.glob("input.*")):
            if match.is_file():
                return match
    raise FileNotFoundError(f"项目 {project_id} 尚未上传源视频或音频文件")


# ---------------------------------------------------------------------------
# 健康检查与项目剧本读写接口
# ---------------------------------------------------------------------------


@app.get("/api/settings/training", response_model=TrainingSettingsResponse)
def get_training_settings() -> TrainingSettingsResponse:
    return training_settings_response()


@app.put("/api/settings/training", response_model=TrainingSettingsResponse)
def put_training_settings(req: TrainingSettings) -> TrainingSettingsResponse:
    return save_training_settings(req)


@app.put("/api/settings/training/inference", response_model=TrainingSettingsResponse)
def put_inference_base_model(req: InferenceModelUpdate) -> TrainingSettingsResponse:
    return apply_inference_base_model(req.base_model)


@app.get("/api/settings/tts", response_model=TtsSettingsResponse)
def get_tts_settings() -> TtsSettingsResponse:
    return tts_settings_response()


@app.put("/api/settings/tts", response_model=TtsSettingsResponse)
def put_tts_settings(req: TtsSettings) -> TtsSettingsResponse:
    return save_tts_engine(req.engine)


@app.get("/api/voice-presets", response_model=VoicePresetListResponse)
def get_voice_presets() -> VoicePresetListResponse:
    return VoicePresetListResponse(presets=list_voice_presets())


@app.post("/api/voice-presets", response_model=VoicePreset)
def post_voice_preset(req: VoicePresetCreateRequest) -> VoicePreset:
    return create_voice_preset(req)


@app.delete("/api/voice-presets/{preset_id}", response_model=VoicePresetDeleteResponse)
def remove_voice_preset(preset_id: str) -> VoicePresetDeleteResponse:
    return VoicePresetDeleteResponse(deleted_id=delete_voice_preset(preset_id))


@app.get("/api/settings/llm", response_model=LLMSettingsResponse)
def read_llm_settings() -> LLMSettingsResponse:
    return get_llm_snapshot().public()


@app.put("/api/settings/llm", response_model=LLMSettingsResponse)
def update_llm_settings(req: LLMSettingsUpdate) -> LLMSettingsResponse:
    return save_llm_settings(req)


@app.post("/api/settings/llm/test", response_model=LLMSettingsTestResult)
def test_llm_settings(req: LLMSettingsTestRequest) -> LLMSettingsTestResult:
    return test_llm_connection(req)


@app.get("/api/health", response_model=HealthResponse)
def health_check() -> Dict[str, object]:
    """服务健康检查、GPU 单任务锁状态与外部环境就绪度探测。"""
    active_tts_url = config.tts_api_url(read_tts_engine())
    return {
        "status": "ok",
        "busy": is_gpu_busy(),
        "workspace_dir": str(config.WORKSPACE_DIR),
        "assets_dir": str(config.ASSETS_DIR),
        "readiness": {
            "ffmpeg": check_ffmpeg_available(),
            "tts_service": check_tts_service(),
            "tts_auto_manage": config.TTS_AUTO_MANAGE,
            "tts_url": active_tts_url,
            "llm_configured": config.is_llm_configured(),
            "hf_token_configured": config.is_hf_token_configured(),
            "banquet_configured": config.is_banquet_configured(),
            "env_parse_python": config.ENV_PARSE_PYTHON,
        },
    }


class StopListenersResponse(BaseModel):
    message: str


@app.post("/api/runtime/stop-listeners", responses={409: {"description": "GPU busy or port still listening"}})
def stop_tts_listeners(x_stagetts_action: Literal["stop-listeners"] = Header()) -> StopListenersResponse:
    return StopListenersResponse(message=stop_local_tts_listeners())


@app.get("/api/gpu", response_model=GpuStatusResponse)
def gpu_status() -> Dict[str, object]:
    return {"devices": read_gpu_memory()}


class CacheCleanupResponse(BaseModel):
    removed_dirs: int
    removed_files: int
    freed_bytes: int
    freed_mb: float


@app.post("/api/system/cleanup-cache", response_model=CacheCleanupResponse)
def cleanup_system_cache() -> CacheCleanupResponse:
    """手动触发或定时清理训练中间特征、临时目录及未引用的过期参考音缓存。"""
    return CacheCleanupResponse(**cleanup_stage_caches())


@app.get("/api/projects", response_model=ProjectListResponse)
def list_projects() -> Dict[str, List[str]]:
    """列出 workspace/ 下所有包含 script.json 的有效项目 ID。"""
    projects: List[str] = []
    if config.WORKSPACE_DIR.exists():
        for item in sorted(config.WORKSPACE_DIR.iterdir()):
            if item.is_dir() and (item / "script.json").is_file():
                projects.append(item.name)
    return {"projects": projects}


@app.delete("/api/projects/{project_id}")
def delete_project(project_id: str) -> Dict[str, str]:
    """校验无活跃任务后彻底删除 workspace/{project_id} 目录。"""
    safe_id = _validate_project_id(project_id)
    with project_task_guard(safe_id):
        workspace_root = config.WORKSPACE_DIR.resolve()
        project_dir = (workspace_root / safe_id).resolve()
        if project_dir.parent != workspace_root:
            raise ValueError(f"非法项目路径: {safe_id}")
        if not project_dir.exists():
            raise FileNotFoundError(f"未找到项目目录: {safe_id}")
        shutil.rmtree(project_dir)
    return {"status": "deleted", "project_id": safe_id}


class ProjectRenameRequest(BaseModel):
    new_project_id: str


@app.put("/api/projects/{project_id}/rename")
def rename_project_route(project_id: str, req: ProjectRenameRequest) -> Dict[str, object]:
    """重命名项目：同步修改 workspace 文件夹名与剧本/快照中的路径引用。"""
    safe_id = _validate_project_id(project_id)
    new_id = _validate_project_id(req.new_project_id)
    if new_id == safe_id:
        raise ValueError("新项目名与原项目名相同")
    with project_task_guard(safe_id), project_task_guard(new_id):
        if (config.WORKSPACE_DIR.resolve() / new_id).exists():
            raise HTTPException(status_code=409, detail=f"项目 {new_id} 已存在")
        try:
            return rename_project_files(safe_id, new_id)
        except PermissionError as exc:
            raise HTTPException(
                status_code=409,
                detail=(
                    "项目文件正被占用（音频/视频播放、导出或杀毒软件），"
                    f"请暂停播放后重试：{exc}"
                ),
            ) from exc


@app.get("/api/projects/{project_id}/script", response_model=ProjectScript)
def get_project_script(project_id: str) -> ProjectScript:
    """读取指定项目的唯一真相源 script.json。"""
    safe_id = _validate_project_id(project_id)
    return load_project_script(safe_id)


@app.get("/api/projects/{project_id}/history", response_model=ScriptSnapshotListResponse)
def get_project_history(project_id: str) -> ScriptSnapshotListResponse:
    """列出项目最近的历史快照（倒序，最多 20 条）。"""
    from backend.services.history import list_snapshots

    safe_id = _validate_project_id(project_id)
    return ScriptSnapshotListResponse(project_id=safe_id, snapshots=list_snapshots(safe_id))


@app.post("/api/projects/{project_id}/history/{snapshot_id}/restore", response_model=ProjectScript)
def restore_project_snapshot(project_id: str, snapshot_id: str) -> ProjectScript:
    """回滚恢复至指定历史快照（恢复前保留当前版本快照）。"""
    from backend.services.history import create_snapshot, load_snapshot_script

    safe_id = _validate_project_id(project_id)
    with project_task_guard(safe_id):
        restored = load_snapshot_script(safe_id, snapshot_id)
        try:
            current = load_project_script(safe_id)
            create_snapshot(current, label="恢复前自动备份", protect_ids=[snapshot_id])
        except FileNotFoundError:
            pass
        save_project_script(restored)
        return load_project_script(safe_id)


@app.put("/api/projects/{project_id}/script", response_model=ProjectScript)
def put_project_script(project_id: str, payload: ProjectScript) -> ProjectScript:
    """校验并保存前端修改后的完整 ProjectScript。"""
    safe_id = _validate_project_id(project_id)
    if payload.project_id != safe_id:
        raise ValueError(
            f"路径 project_id ({safe_id}) 与请求体 project_id ({payload.project_id}) 不一致"
        )
    with project_task_guard(safe_id):
        try:
            previous = load_project_script(safe_id)
        except FileNotFoundError:
            previous = None
        if previous is not None:
            from backend.services.training_review import confirm_full_clip

            originals = {segment.id: segment for segment in previous.segments}
            for segment in payload.segments:
                before = originals.get(segment.id)
                if before is None:
                    segment.alignment_granularity = "unknown"
                    segment.timing_source = "unknown"
                    segment.segment_timing_needs_review = True
                    segment.source_audio_start = segment.source_audio_end = None
                    segment.speech_cue = None
                    segment.overlap_status = "unchecked"
                    segment.overlap_turns = []
                    segment.training_excluded = True
                    segment.training_exclusion_reasons = []
                    continue
                # Source capabilities come from parsing, not a client-side claim.
                segment.alignment_granularity = before.alignment_granularity
                segment.timing_source = before.timing_source
                segment.overlap_status = before.overlap_status
                segment.overlap_turns = before.overlap_turns
                segment.training_excluded = before.training_excluded
                segment.training_exclusion_reasons = before.training_exclusion_reasons.copy()
                segment.tts_source_rms_dbfs = before.tts_source_rms_dbfs if segment.tts_wav == before.tts_wav else None
                if (segment.start, segment.end, payload.media.vocals_wav) == (
                    before.start, before.end, previous.media.vocals_wav
                ):
                    segment.source_audio_start = before.source_audio_start
                    segment.source_audio_end = before.source_audio_end
                    segment.speech_cue = before.speech_cue.model_copy(deep=True) if before.speech_cue else None
                else:
                    segment.source_audio_start = segment.source_audio_end = None
                    segment.speech_cue = None
                    if payload.media.vocals_wav != previous.media.vocals_wav:
                        segment.overlap_turns = []
                    if not segment.overlap_turns:
                        segment.overlap_status = "unchecked"
                    segment.training_excluded = True
                if segment.speech_cue and segment.orig_text != before.orig_text:
                    segment.speech_cue.corrected_source_text = None
                if (segment.orig_text, segment.start, segment.end, segment.speaker) != (
                    before.orig_text, before.start, before.end, before.speaker
                ) or payload.media.vocals_wav != previous.media.vocals_wav:
                    segment.segment_timing_needs_review = True
                if segment.speaker != before.speaker:
                    segment.invalidate_audio()
                if (segment.orig_text, segment.start, segment.end) != (before.orig_text, before.start, before.end):
                    segment.alignment_needs_review = True
                if segment.tts_wav is None and before.tts_wav and not any(
                    getattr(segment, field) != getattr(before, field)
                    for field in _AUDIO_INVALIDATING_FIELDS
                ):
                    # 配音成品同样不是客户端能声明的：拿着合成前的旧剧本整份保存
                    # （撤销、陈旧标签页）不得抹掉磁盘上已经生成的音频引用。
                    segment.tts_wav = before.tts_wav
                    segment.status = before.status
                    segment.actual_duration = before.actual_duration
                    segment.applied_speed_factor = before.applied_speed_factor
                    segment.tts_source_rms_dbfs = before.tts_source_rms_dbfs
                confirm_full_clip(segment)
        save_project_script(payload)
    return payload


@app.post("/api/projects/{project_id}/recluster", response_model=ProjectScript)
def recluster_project(project_id: str, options: ModelParameters | None = None) -> ProjectScript:
    from backend.services.speaker_recluster import recluster_existing_dialogue

    safe_id = _validate_project_id(project_id)
    with project_task_guard(safe_id):
        script = load_project_script(safe_id)
        if not script.media.vocals_wav:
            raise ValueError("项目缺少对白轨")
        if options is not None:
            settings = (script.model_parameters or ModelParameters()).model_dump()
            for field in {"diarizen_ahc_threshold", "diarizen_fa", "diarizen_fb"} & options.model_fields_set:
                settings[field] = getattr(options, field)
            script.model_parameters = ModelParameters.model_validate(settings)
        try:
            recluster_existing_dialogue(script, config.resolve_media_path(script.media.vocals_wav))
        except GpuBusyError:
            raise
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            raise ParseWorkerError(f"重新聚类失败：{exc}") from exc
        save_project_script(script)
        return script


@app.post("/api/projects/{project_id}/match-dubbing-loudness", response_model=ProjectScript)
def match_project_dubbing_loudness(project_id: str) -> ProjectScript:
    from backend.services.speech_loudness import sync_existing_dub_loudness

    safe_id = _validate_project_id(project_id)
    with project_task_guard(safe_id):
        script = load_project_script(safe_id)
        sync_existing_dub_loudness(script)
        save_project_script(script)
        return script


@app.post("/api/projects/{project_id}/references", response_model=ReferenceUploadResponse)
def upload_project_reference(project_id: str, file: UploadFile = File(...)) -> dict[str, str]:
    safe_id = _validate_project_id(project_id)
    load_project_script(safe_id)
    if file.size is not None and file.size > 32 * 1024 * 1024:
        raise ValueError("参考音文件不能超过 32 MB")
    return {"wav": store_reference_audio(safe_id, file.file)}


class AutoEmotionRefsRequest(BaseModel):
    overwrite: bool = False


class AutoEmotionRefsResponse(BaseModel):
    script: ProjectScript
    populated_emotions: List[str] = Field(default_factory=list)


@app.post("/api/projects/{project_id}/characters/{speaker}/reference-preview", response_model=ReferencePreview)
def preview_automatic_reference(project_id: str, speaker: str) -> ReferencePreview:
    safe_id = _validate_project_id(project_id)
    with project_task_guard(safe_id), gpu_task_guard():
        script = load_project_script(safe_id)
        if speaker not in script.characters:
            raise FileNotFoundError("角色不存在")
        ref = automatic_reference(script, speaker)
        if ref is None:
            raise ValueError("找不到 3–10 秒的同角色参考音。请确认台词原文、时间范围、说话人和源语种，或上传参考音")
        return ref


@app.post("/api/projects/{project_id}/characters/{speaker}/emotion-refs", response_model=AutoEmotionRefsResponse)
def auto_match_character_emotion_refs(
    project_id: str,
    speaker: str,
    req: AutoEmotionRefsRequest | None = None,
) -> AutoEmotionRefsResponse:
    safe_id = _validate_project_id(project_id)
    with project_task_guard(safe_id), gpu_task_guard():
        script = load_project_script(safe_id)
        if speaker not in script.characters:
            raise FileNotFoundError("角色不存在")
        if speaker == "UNKNOWN":
            raise ValueError("请先在剧本或角色面板确认说话人，再自动匹配多情绪参考音")
        if not normalize_tts_lang(script.source_lang, default=""):
            raise ValueError("请先在翻译设置中确认原声语种，再自动匹配多情绪参考音")
        if not script.media.vocals_wav:
            raise ValueError("项目缺少源人声音轨，无法自动匹配参考音")
        overwrite = bool(req.overwrite) if req is not None else False
        populated = build_character_emotion_refs(script, speaker=speaker, overwrite=overwrite)
        emotions = populated.get(speaker, [])
        if emotions:
            save_project_script(script)
        return AutoEmotionRefsResponse(script=script, populated_emotions=emotions)


@app.post("/api/projects/{project_id}/characters/{speaker}/finetune", response_model=FinetuneJobStatus)
def start_character_finetune(
    project_id: str,
    speaker: str,
    req: FinetuneStartRequest | None = None,
) -> FinetuneJobStatus:
    safe_id = _validate_project_id(project_id)
    from backend.services.activity_log import begin_stage

    try:
        display = load_project_script(safe_id).characters.get(speaker)
        speaker_label = display.display_name if display and display.display_name else speaker
    except (FileNotFoundError, ValueError):
        speaker_label = speaker
    begin_stage(safe_id, "finetune", f"角色「{speaker_label}」微调已启动（数据准备→SoVITS→GPT）")
    return start_finetune_job(safe_id, speaker, req or FinetuneStartRequest())


@app.get("/api/projects/{project_id}/finetune/status", response_model=FinetuneJobStatus)
def read_project_finetune_status(project_id: str, speaker: str | None = None) -> FinetuneJobStatus:
    safe_id = _validate_project_id(project_id)
    return get_finetune_status(safe_id, speaker=speaker)


@app.post("/api/projects/{project_id}/translate", response_model=TranslationResponse)
def retranslate_project(project_id: str, req: TranslationRequest | None = None) -> TranslationResponse:
    """Resume from saved source text; never invoke the media parsing worker."""
    safe_id = _validate_project_id(project_id)
    with project_task_guard(safe_id):
        script = load_project_script(safe_id)
        if not script.segments:
            raise ValueError("没有可翻译片段。请先解析媒体或导入含原文台词的剧本，再从翻译步骤开始。")
        eligible = {seg.id for seg in script.segments if seg.orig_text.strip()}
        if not eligible:
            raise ValueError("片段原文 orig_text 为空。请先补全原文台词，再从翻译步骤开始。")
        requested = set(req.segment_ids) if req is not None and req.segment_ids else None
        scoped = requested is not None
        if scoped:
            unknown = requested - {seg.id for seg in script.segments}
            if unknown:
                raise KeyError("片段不存在：" + ", ".join(f"#{item}" for item in sorted(unknown)))
            eligible &= requested
            if not eligible:
                raise ValueError("所选片段原文 orig_text 为空，无法重译。")

        # Translate an isolated candidate. A language override must not relabel
        # failed rows or leave old TTS audio attached to the wrong language.
        candidate = script.model_copy(deep=True)
        target_lang = req.target_lang.lower() if req is not None and req.target_lang is not None else None
        if target_lang is not None:
            for seg in candidate.segments:
                if seg.id in eligible:
                    seg.target_lang = target_lang
        batch_errors: list[str] = []
        natural_polish = bool(req.natural_polish) if req is not None else False
        web_search = bool(req.web_search) if req is not None else False
        from backend.services.activity_log import begin_stage, end_stage, log_activity

        scope_note = ("片段 " + ", ".join(f"#{item}" for item in sorted(eligible))) if scoped else f"{len(eligible)} 条台词"
        begin_stage(safe_id, "translate", f"开始翻译 {scope_note}（润色={'开' if natural_polish else '关'}，联网={'开' if web_search else '关'}）")
        try:
            translator_client = create_openai_client()
            director_client = (translator_client if candidate.parse_backend == "whisperx_diarizen"
                               else create_director_client(translator_client))
            translated = translate_script(
                candidate,
                translator_client,
                errors=batch_errors,
                log=lambda msg: log_activity(safe_id, "translate", msg),
                enable_analysis=(natural_polish or web_search) and not scoped,
                enable_polish=natural_polish,
                enable_web_search=web_search and not scoped,
                director_client=director_client,
                only_ids=requested,
            )
            successful = set(translated) & eligible
            if not successful:
                detail = batch_errors[0] if batch_errors else "LLM 未返回任何合法译文，请检查模型配置后重试"
                raise LLMServiceError(f"台词重译失败：{detail}")

            for spk, candidate_char in candidate.characters.items():
                if spk in script.characters and not (script.characters[spk].speaking_style or "").strip():
                    if (candidate_char.speaking_style or "").strip():
                        script.characters[spk].speaking_style = candidate_char.speaking_style.strip()
            for term, mapped in candidate.glossary.items():
                if isinstance(term, str) and isinstance(mapped, str) and term.strip() and mapped.strip():
                    if term not in script.glossary:
                        script.glossary[term] = mapped
            for term, reading in candidate.glossary_zh.items():
                if isinstance(term, str) and isinstance(reading, str) and term.strip() and reading.strip():
                    if term not in script.glossary_zh:
                        script.glossary_zh[term] = reading
            if candidate.show_bible:
                script.show_bible = candidate.show_bible

            candidates = {seg.id: seg for seg in candidate.segments}
            for seg in script.segments:
                if seg.id not in successful:
                    continue
                result = candidates[seg.id]
                before_audio = (seg.target_text, seg.target_lang, seg.emotion, seg.keep_original)
                seg.target_text = result.target_text
                seg.target_lang = result.target_lang
                seg.emotion = result.emotion
                seg.action = result.action
                seg.keep_original = result.keep_original
                if seg.speech_cue and result.speech_cue:
                    seg.speech_cue.corrected_source_text = result.speech_cue.corrected_source_text
                if (seg.target_text, seg.target_lang, seg.emotion, seg.keep_original) != before_audio:
                    seg.invalidate_audio()
            missing = eligible - successful
            if missing and not batch_errors:
                batch_errors.append("以下片段未返回合法译文，已保留旧文本/语种/音频：" + ", ".join(f"#{item}" for item in sorted(missing)))
            save_project_script(script)
        except Exception as exc:
            end_stage(safe_id, "translate", f"翻译失败：{str(exc)[:200]}", "error")
            raise
        end_stage(
            safe_id, "translate",
            f"翻译完成：{len(successful)} 条更新，{len(missing)} 条保留原文"
            + (f"，{len(batch_errors)} 条异常" if batch_errors else ""),
            "warn" if batch_errors else "success",
        )
        return TranslationResponse(
            script=script,
            translated_ids=sorted(successful),
            skipped_count=(len(eligible) if scoped else len(script.segments)) - len(successful),
            errors=batch_errors,
        )


# ---------------------------------------------------------------------------
# 上传、解析、分组 TTS 合成、Agent 协同与后期导出接口
# ---------------------------------------------------------------------------


@app.post("/api/projects/upload", response_model=UploadResponse)
def upload_project_media(
    file: UploadFile = File(...),
    mode: ProjectMode = Form("video_dubbing"),
    project_id: str = Form(""),
) -> Dict[str, object]:
    """接收用户上传视频/音频，初始化 workspace/{project_id}/ 与初始 script.json。"""
    safe_id = (
        _validate_project_id(project_id)
        if project_id.strip()
        else f"proj_{int(time.time())}"
    )

    with project_task_guard(safe_id):
        project_dir = config.WORKSPACE_DIR / safe_id
        project_dir.mkdir(parents=True, exist_ok=True)

        ext = Path(file.filename or "input.mp4").suffix.lower() or ".mp4"
        input_name = f"input{ext}"
        input_path = project_dir / input_name

        with input_path.open("wb") as out_fp:
            shutil.copyfileobj(file.file, out_fp)

        duration = probe_media_duration(input_path)
        media_url = f"/workspace/{safe_id}/{input_name}"

        initial_script = ProjectScript(
            parse_backend=config.DEFAULT_VIDEO_PARSE_BACKEND if mode == "video_dubbing" else "moss",
            project_id=safe_id,
            mode=mode,
            media=MediaInfo(
                source_video=media_url,
                duration=duration,
                bgm_volume=0.75,
            ),
            characters={},
            segments=[],
        )
        save_project_script(initial_script)

    return {
        "project_id": safe_id,
        "media_url": media_url,
        "duration": duration,
    }


@app.post("/api/projects/upload-videos", response_model=UploadResponse)
def upload_project_videos(files: list[UploadFile] = File(...)) -> dict[str, object]:
    from backend.services.multi_video_import import import_videos

    return import_videos(files)


@app.post("/api/projects/{project_id}/subtitle-reference/{language}")
def upload_subtitle_reference(project_id: str, language: Literal["ja", "zh"], file: UploadFile = File(...)) -> dict[str, int]:
    from tempfile import TemporaryDirectory

    from backend.services.dialogue_cues import SUBTITLE_MAX_BYTES, parse_subtitle_cues, subtitle_path

    safe_id = _validate_project_id(project_id)
    if Path(file.filename or "").suffix.lower() not in {".srt", ".vtt"}:
        raise ValueError("参考字幕需为 SRT 或 WebVTT 文件")
    raw = file.file.read(SUBTITLE_MAX_BYTES + 1)
    cues = parse_subtitle_cues(raw)
    if not cues:
        raise ValueError("字幕文件没有有效的时间轴条目")
    with project_task_guard(safe_id):
        script = load_project_script(safe_id)
        from backend.services.dialogue_cues import apply_subtitle_references

        path = subtitle_path(config.WORKSPACE_DIR / safe_id, language)
        with TemporaryDirectory(dir=path.parent) as temp:
            draft = Path(temp) / path.name
            draft.write_bytes(raw)
            draft.replace(path)
        apply_subtitle_references(script.segments, language, cues)
        save_project_script(script)
    return {"cues": len(cues)}


@app.get("/api/projects/{project_id}/parse/status", response_model=ParseStatusResponse)
def get_project_parse_status(project_id: str) -> Dict[str, object]:
    """查询指定项目的离线解析实时阶段与日志（供前端节点流轮询）。"""
    safe_id = _validate_project_id(project_id)
    return get_parse_progress(safe_id)


@app.get("/api/projects/{project_id}/parse/stream")
async def stream_project_parse_status(project_id: str, request: Request) -> StreamingResponse:
    """SSE 实时推送指定项目的离线解析阶段与日志。"""
    safe_id = _validate_project_id(project_id)

    async def event_generator() -> AsyncIterator[str]:
        last_key: tuple[object, ...] | None = None
        saw_active = False
        idle_ticks = 0
        while not await request.is_disconnected():
            status = get_parse_progress(safe_id)
            active = bool(status.get("active"))
            if active:
                saw_active = True
            key = (active, status.get("stage"), status.get("log_count"), status.get("error"))
            if key != last_key:
                last_key = key
                yield f"data: {json.dumps(status, ensure_ascii=False)}\n\n"
            if not active and (saw_active or idle_ticks >= 15):
                break
            idle_ticks += 1
            await asyncio.sleep(0.4)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/projects/{project_id}/parse", response_model=ProjectScript)
def parse_project_media(project_id: str, req: ParseRequest) -> ProjectScript:
    """启动 env_parse 子进程执行离线解析并生成 script.json（受 GPU 单任务锁保护）。"""
    safe_id = _validate_project_id(project_id)
    with project_task_guard(safe_id):
        existing_script: ProjectScript | None = None
        try:
            existing_script = load_project_script(safe_id)
        except FileNotFoundError:
            existing_script = None

        input_path = _find_input_media(safe_id, existing_script)
        mode = existing_script.mode if existing_script else "video_dubbing"

        run_parse_worker(
            project_id=safe_id,
            input_path=input_path,
            target_lang=req.target_lang,
            source_lang=req.source_lang or (existing_script.source_lang if existing_script else None),
            mode=mode,
            natural_polish=req.natural_polish,
            web_search=req.web_search,
            parse_backend=req.parse_backend or (existing_script.parse_backend if existing_script else "moss"),
            compute_type=req.compute_type,
            device=req.device,
            skip_llm=req.skip_llm,
            whisper_model=req.whisper_model,
            diarizen_ahc_threshold=req.diarizen_ahc_threshold,
            diarizen_fa=req.diarizen_fa,
            diarizen_fb=req.diarizen_fb,
            reuse_stems=req.reuse_stems,
        )
        return load_project_script(safe_id)


class PerformanceAnalysisRequest(BaseModel):
    segment_ids: List[int] | None = None
    enable_emotion: bool = False
    enable_prosody: bool = True


class PerformanceAnalysisResponse(BaseModel):
    project_id: str
    status: str
    stage_status: Dict[str, str] = Field(default_factory=dict)
    review_reasons: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    script: ProjectScript


@app.post("/api/projects/{project_id}/analyze-performance", response_model=PerformanceAnalysisResponse)
def analyze_project_source(project_id: str, req: PerformanceAnalysisRequest) -> PerformanceAnalysisResponse:
    """Explicit local source analysis; no downloads or inferred neutral defaults."""
    from backend.services.performance_analysis import analyze_project_performance, apply_analysis_to_evidence

    safe_id = _validate_project_id(project_id)
    with project_task_guard(safe_id):
        script = load_project_script(safe_id)
        known_ids = {seg.id for seg in script.segments}
        if req.segment_ids is not None and not set(req.segment_ids) <= known_ids:
            raise ValueError("分析请求包含不存在的片段 ID")
        if not req.enable_emotion and not req.enable_prosody:
            raise ValueError("请至少选择一项源声分析")
        source_path = config.resolve_media_path(script.media.vocals_wav) if script.media.vocals_wav else None
        with gpu_task_guard() if req.enable_emotion else nullcontext():
            ser_configured = all((config.ENV_ANALYSIS_PYTHON, config.EMOTION_MODEL_PATH,
                                  config.EMOTION_MODEL_ID, config.EMOTION_REVISION,
                                  config.EMOTION_FUNASR_VERSION, config.EMOTION_USER_AUTHORIZED))
            if req.enable_emotion and ser_configured:
                # Serialize managed GPU stages; never terminate an external TTS process.
                if config.TTS_AUTO_MANAGE:
                    ensure_tts_stopped()
                tts_host = urlparse(config.tts_api_url(read_tts_engine())).hostname or "localhost"
                try:
                    local_tts = ipaddress.ip_address(tts_host).is_loopback or ipaddress.ip_address(tts_host).is_unspecified
                except ValueError:
                    local_tts = tts_host.lower() == "localhost"
                if local_tts and check_tts_service():
                    raise GpuBusyError("源声情绪分析前请释放本机外部 GPT-SoVITS 服务，避免同时占用显存。")
            report = analyze_project_performance(
                script,
                segment_ids=req.segment_ids,
                audio_path=source_path,
                enable_emotion=req.enable_emotion,
                enable_prosody=req.enable_prosody,
                emotion_python=config.ENV_ANALYSIS_PYTHON or None,
                emotion_worker_path=config.ROOT_DIR / "workers" / "emotion_worker.py",
                emotion_model_path=str(config.EMOTION_MODEL_PATH) if config.EMOTION_MODEL_PATH else None,
                emotion_model_id=config.EMOTION_MODEL_ID or None,
                emotion_revision=config.EMOTION_REVISION or None,
                emotion_funasr_version=config.EMOTION_FUNASR_VERSION or None,
                emotion_user_authorized=config.EMOTION_USER_AUTHORIZED,
                emotion_device=config.EMOTION_DEVICE,
                enable_f0=config.ANALYSIS_ENABLE_F0,
                prosody_python=config.ENV_ANALYSIS_PYTHON or None,
                prosody_worker_path=config.ROOT_DIR / "workers" / "prosody_worker.py",
            )
        annotations = apply_analysis_to_evidence(script, report)
        if script.evidence is not None and annotations:
            additions = {annotation.id: annotation for annotation in annotations}
            previous = [annotation for annotation in script.evidence.annotations if annotation.id not in additions]
            evidence = script.evidence.model_copy(update={"annotations": [*previous, *annotations]})
            script = ProjectScript.model_validate({**script.model_dump(), "evidence": evidence.model_dump()})
            save_project_script(script)
        return PerformanceAnalysisResponse(
            project_id=safe_id,
            status=report.status,
            stage_status={"emotion": report.emotion.status, "prosody": report.prosody.status},
            review_reasons=report.review_reasons,
            errors=report.errors,
            script=script,
        )


@app.post("/api/projects/{project_id}/synthesize", response_model=SynthesizeResponse)
def synthesize_project_segments(project_id: str, req: SynthesizeRequest) -> SynthesizeResponse:
    """分组配音并执行双向时长闭环（可选自动 Agent 质检调优），返回最终剧本和仍偏离时间槽的片段。"""
    safe_id = _validate_project_id(project_id)
    from backend.services.activity_log import begin_stage, end_stage

    scope = "全部待合成" if req.segment_ids is None else f"{len(req.segment_ids)} 句"
    begin_stage(safe_id, "synthesize", f"开始配音合成（范围：{scope}）")
    try:
        result = synthesize_project(safe_id, req.segment_ids)
    except Exception as exc:
        end_stage(safe_id, "synthesize", f"合成失败：{str(exc)[:200]}", "error")
        raise
    if req.auto_agent_qa and result.script.parse_backend != "whisperx_diarizen":
        from backend.services.synthesis import _check_duration

        begin_stage(safe_id, "qa", "导演 Agent 自动质检（最多 2 轮）")
        qa_res = run_auto_qa_loop(safe_id, max_rounds=2, auto_synthesize=True)
        merged_synth = sorted(set(result.synthesized_ids) | set(qa_res.synthesized_ids))
        refreshed_overflow = [
            check
            for seg in qa_res.script.segments
            if not seg.keep_original and seg.status == "ready"
            and (check := _check_duration(seg)) is not None
        ]
        result = SynthesizeResponse(
            project_id=safe_id,
            synthesized_ids=merged_synth,
            overflow_segments=refreshed_overflow,
            errors=result.errors,
            qa_summary=qa_res.reply,
            script=qa_res.script,
        )
        end_stage(safe_id, "qa", "质检完成")
    end_stage(
        safe_id, "synthesize",
        f"合成完成：{len(result.synthesized_ids)} 句就绪"
        + (f"，{len(result.errors)} 条异常" if result.errors else ""),
        "warn" if result.errors else "success",
    )
    return result


@app.post("/api/projects/{project_id}/clear-dubbing", response_model=ClearDubbingResponse)
def clear_project_dubbing(
    project_id: str,
    req: ClearDubbingRequest | None = None,
) -> ClearDubbingResponse:
    """清除指定范围或全片的已生成配音并重置为待合成状态（可选解绑微调权重）。"""
    safe_id = _validate_project_id(project_id)
    opts = req or ClearDubbingRequest()
    with project_task_guard(safe_id):
        script = load_project_script(safe_id)
        tts_dir = (config.WORKSPACE_DIR / safe_id / "tts").resolve()

        if opts.segment_ids is not None:
            id_set = set(opts.segment_ids)
            selected = [seg for seg in script.segments if seg.id in id_set]
        elif opts.speaker is not None:
            selected = [seg for seg in script.segments if seg.speaker == opts.speaker]
        else:
            selected = list(script.segments)

        cleared_speakers: list[str] = []
        if opts.clear_finetune_weights:
            weight_fields = ("gpt_weights", "sovits_weights", "gpt_v5_weights", "sovits_v5_weights")
            target_speakers = (
                [opts.speaker]
                if opts.speaker is not None
                else (
                    sorted({seg.speaker for seg in selected})
                    if opts.segment_ids is not None
                    else list(script.characters.keys())
                )
            )
            for spk in target_speakers:
                char_cfg = script.characters.get(spk)
                if char_cfg is None:
                    continue
                if any(getattr(char_cfg, field) for field in weight_fields):
                    for field in weight_fields:
                        setattr(char_cfg, field, None)
                    cleared_speakers.append(spk)
            if cleared_speakers:
                cleared_spk_set = set(cleared_speakers)
                selected_ids = {seg.id for seg in selected}
                for seg in script.segments:
                    if seg.speaker in cleared_spk_set and not seg.keep_original and seg.id not in selected_ids:
                        selected.append(seg)
                        selected_ids.add(seg.id)

        cleared_segment_ids: list[int] = []
        deleted_files = 0
        for seg in selected:
            has_dub_state = (
                bool(seg.tts_wav)
                or seg.status != "pending"
                or seg.actual_duration is not None
                or seg.applied_speed_factor is not None
                or seg.tts_source_rms_dbfs is not None
            )
            if not has_dub_state:
                continue
            if opts.delete_files and seg.tts_wav:
                try:
                    resolved = config.resolve_media_path(seg.tts_wav).resolve()
                    if resolved.is_relative_to(tts_dir) and resolved.is_file():
                        resolved.unlink()
                        deleted_files += 1
                except (ValueError, OSError):
                    pass
            seg.invalidate_audio()
            seg.tts_source_rms_dbfs = None
            cleared_segment_ids.append(seg.id)

        save_project_script(script)
        return ClearDubbingResponse(
            project_id=safe_id,
            cleared_segment_ids=cleared_segment_ids,
            cleared_speakers=cleared_speakers,
            deleted_files=deleted_files,
            script=script,
        )


@app.post("/api/projects/{project_id}/agent/auto-qa", response_model=AgentChatResponse)
def agent_auto_qa(project_id: str, req: AgentAutoQaRequest | None = None) -> AgentChatResponse:
    """触发全片自主 Agent 体检与局部调优闭环。"""
    safe_id = _validate_project_id(project_id)
    opts = req or AgentAutoQaRequest()
    from backend.services.activity_log import begin_stage, end_stage

    begin_stage(safe_id, "qa", f"导演 Agent 自主体检（最多 {opts.max_rounds} 轮）")
    try:
        result = run_auto_qa_loop(
            safe_id,
            max_rounds=opts.max_rounds,
            auto_synthesize=opts.auto_synthesize,
        )
    except Exception as exc:
        end_stage(safe_id, "qa", f"体检失败：{str(exc)[:200]}", "error")
        raise
    end_stage(safe_id, "qa", f"体检完成：{result.reply[:160] if result.reply else '无重大问题'}")
    return result


@app.post("/api/projects/{project_id}/re-refine", response_model=ReRefineResponse)
def re_refine_project_endpoint(project_id: str, req: ReRefineRequest | None = None) -> ReRefineResponse:
    """按最新声学切分算法重切已有项目（保留原文证据与可复用译文，不重新解析媒体）。"""
    from backend.services.re_refine import re_refine_project

    safe_id = _validate_project_id(project_id)
    opts = req or ReRefineRequest()
    from backend.services.activity_log import begin_stage, end_stage

    begin_stage(safe_id, "segment", "按最新声学算法重新切分…")
    result = re_refine_project(safe_id, dry_run=opts.dry_run)
    end_stage(
        safe_id, "segment",
        f"重切完成：{result.before_count}→{result.after_count} 句，{len(result.invalidated_ids)} 句待重合成"
        + ("（预览未落盘）" if opts.dry_run else ""),
    )
    return ReRefineResponse(
        project_id=safe_id,
        before_count=result.before_count,
        after_count=result.after_count,
        changed_ids=result.changed_ids,
        new_ids=result.new_ids,
        invalidated_ids=result.invalidated_ids,
        chained_timestamps=result.chained_timestamps,
        notes=result.notes,
        script=result.script,
    )


@app.post("/api/projects/{project_id}/reanalyze-acoustics", response_model=ReanalyzeAcousticsResponse)
def reanalyze_project_acoustics(project_id: str) -> ReanalyzeAcousticsResponse:
    """刷新声学/情绪缓存（含已配置的本地 SER），供旧项目享受最新情绪路由。"""
    from backend.services.emotion_routing import extract_segment_acoustics

    safe_id = _validate_project_id(project_id)
    from backend.services.activity_log import begin_stage, end_stage

    begin_stage(safe_id, "analyze", "重新分析声学特征与情绪路由…")
    try:
        with project_task_guard(safe_id):
            script = load_project_script(safe_id)
            cache = None
            if script.media.vocals_wav:
                try:
                    project_dir = (config.WORKSPACE_DIR / safe_id).resolve()
                    cache = project_dir / "references" / "_acoustic_hints_v2.json"
                except ValueError:
                    cache = None
            if cache is not None and cache.is_file():
                cache.unlink(missing_ok=True)
            hints = extract_segment_acoustics(script, use_ser=True, allow_gpu_ser=False)
            response = ReanalyzeAcousticsResponse(
                project_id=safe_id,
                analyzed_segments=len(hints),
                ser_active=any(h.get("ser_top") for h in hints.values()),
                script=load_project_script(safe_id),
            )
    except Exception as exc:
        end_stage(safe_id, "analyze", f"声学分析失败：{str(exc)[:200]}", "error")
        raise
    end_stage(safe_id, "analyze", f"声学分析完成：{response.analyzed_segments} 句")
    return response


@app.post("/api/projects/{project_id}/verify-speakers", response_model=SpeakerVerifyResponse)
def verify_project_speakers(project_id: str, req: SpeakerVerifyRequest | None = None) -> SpeakerVerifyResponse:
    """用已捆绑 ERes2NetV2 声纹模型复核说话人标签、参考音纯度与过度拆分。"""
    from backend.services.speaker_verification import verify_project_speakers as run_verify

    safe_id = _validate_project_id(project_id)
    opts = req or SpeakerVerifyRequest()
    from backend.services.activity_log import begin_stage, end_stage

    begin_stage(safe_id, "verify", "声纹校验启动（ERes2NetV2 复核说话人标签与参考音纯度）")
    with project_task_guard(safe_id):
        try:
            result = run_verify(safe_id, segment_ids=opts.segment_ids, mark_review=opts.mark_review)
        except Exception as exc:
            end_stage(safe_id, "verify", f"声纹校验失败：{str(exc)[:200]}", "error")
            raise
    if result.marked_review_ids or result.errors:
        verify_msg = f"声纹校验完成：{len(result.marked_review_ids)} 句标记待复核"
        if result.errors:
            verify_msg += f"，{len(result.errors)} 条异常"
        end_stage(safe_id, "verify", verify_msg, "warn")
    else:
        end_stage(safe_id, "verify", "声纹校验完成：无异常")
    return result


@app.get("/api/projects/{project_id}/metrics", response_model=ProjectMetricsResponse)
def project_quality_metrics(project_id: str) -> ProjectMetricsResponse:
    """项目质量看板：切分、时长贴合、音频健康、参考覆盖与问题统计。"""
    from backend.services.project_metrics import compute_project_metrics

    safe_id = _validate_project_id(project_id)
    return compute_project_metrics(safe_id)


@app.post("/api/projects/{project_id}/agent/chat", response_model=AgentChatResponse)
def agent_chat(project_id: str, req: AgentChatRequest) -> AgentChatResponse:
    """自然语言批量剪辑对话（5 大确定性原子工具调度 + 时长超标反思改写闭环）。"""
    safe_id = _validate_project_id(project_id)
    return run_agent_chat(
        project_id=safe_id,
        user_message=req.message,
        auto_synthesize=req.auto_synthesize,
    )


@app.get("/api/projects/{project_id}/subtitles")
def download_project_subtitles(
    project_id: str,
    layout: SubtitleLayout = "target",
) -> Response:
    """导出指定项目的 ASS 字幕文件（原文、译文或双语对照）。"""
    safe_id = _validate_project_id(project_id)
    script = load_project_script(safe_id)
    canvas_w, canvas_h = _subtitle_canvas(script)
    ass_content = generate_ass_subtitles(script, layout=layout, width=canvas_w, height=canvas_h)
    return Response(
        content=ass_content.encode("utf-8-sig"),
        media_type="text/x-ssa; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{safe_id}_{layout}.ass"',
            "Cache-Control": "no-store",
        },
    )


def _discover_user_export_dirs() -> List[ExportDirOption]:
    """Discover common local export directories across Windows, macOS, and Linux."""
    home = Path.home()
    candidates: List[tuple[str, Path]] = []
    if sys.platform == "darwin":
        candidates = [("影片目录", home / "Movies"), ("下载目录", home / "Downloads")]
    elif os.name == "nt":
        candidates = [("视频目录", home / "Videos"), ("下载目录", home / "Downloads"), ("桌面", home / "Desktop")]
    else:
        xdg = shutil.which("xdg-user-dir")
        mapping = {"VIDEOS": "视频目录", "DOWNLOAD": "下载目录", "DESKTOP": "桌面"}
        if xdg:
            for key, label in mapping.items():
                try:
                    proc = subprocess.run([xdg, key], capture_output=True, text=True, timeout=3)
                    raw = (proc.stdout or "").strip()
                    if proc.returncode == 0 and raw:
                        candidates.append((label, Path(raw)))
                except (OSError, subprocess.SubprocessError):
                    pass
        else:
            candidates = [("视频目录", home / "Videos"), ("下载目录", home / "Downloads")]
    seen: set[Path] = {home.resolve()}
    result: List[ExportDirOption] = []
    for label, path in candidates:
        resolved = path.expanduser().resolve()
        if resolved not in seen and resolved.is_dir():
            seen.add(resolved)
            result.append(ExportDirOption(label=label, path=str(resolved)))
    return result


@app.get("/api/export/dirs", response_model=ExportDirsResponse)
def get_export_dirs() -> ExportDirsResponse:
    """返回项目工作区及本机常用推荐导出目录。"""
    return ExportDirsResponse(
        workspace_dir=str(config.WORKSPACE_DIR.resolve()),
        suggested_dirs=_discover_user_export_dirs(),
    )


@app.post("/api/projects/{project_id}/render", response_model=RenderResponse)
def render_project_video(project_id: str, req: RenderRequest) -> RenderResponse:
    """执行 pydub 毫秒拼轨与 FFmpeg 混音封装，导出 output.mp4（或虚拟舞台音频）。"""
    safe_id = _validate_project_id(project_id)
    from backend.services.activity_log import begin_stage, end_stage

    range_desc = ""
    if req.range_start is not None or req.range_end is not None:
        range_desc = f"（区间 {req.range_start or 0:.1f}s–{req.range_end or '末尾'}）"
    begin_stage(safe_id, "export", f"开始导出成片{range_desc}（拼轨/混音/字幕烧录/封装）")
    try:
        rendered = render_final_video(
            safe_id,
            burn_watermark=req.burn_watermark,
            burn_subtitles=req.burn_subtitles,
            export_ass_sidecar=req.export_ass_sidecar,
            auto_ducking=req.auto_ducking,
            auto_fit_overflow=req.auto_fit_overflow,
            output_filename=req.output_filename,
            output_dir=req.output_dir,
            range_start=req.range_start,
            range_end=req.range_end,
        )
    except Exception as exc:
        end_stage(safe_id, "export", f"导出失败：{str(exc)[:200]}", "error")
        raise
    end_stage(safe_id, "export", f"导出完成：{rendered.get('output_path') or 'output.mp4'}")
    return RenderResponse(project_id=safe_id, **rendered)


# ---------------------------------------------------------------------------
# 项目统一活动日志（后端权威）：前端关闭/刷新/退出项目后可恢复「跑到哪了」
# ---------------------------------------------------------------------------


@app.get("/api/projects/{project_id}/activity", response_model=ActivityLogResponse)
def get_project_activity(project_id: str, since_seq: int = 0, limit: int = 400) -> ActivityLogResponse:
    """查询项目运行时间线；since_seq>0 时仅返回增量条目（供轮询/恢复）。"""
    safe_id = _validate_project_id(project_id)
    from backend.services.activity_log import get_activity

    data = get_activity(safe_id, since_seq, limit=min(max(limit, 1), 400))
    return ActivityLogResponse(**data)


@app.get("/api/projects/{project_id}/activity/stream")
async def stream_project_activity(project_id: str, since_seq: int = 0, request: Request = None) -> StreamingResponse:
    """SSE 实时推送项目活动时间线；断线重连带 since_seq 可无损续传。"""
    safe_id = _validate_project_id(project_id)
    from backend.services.activity_log import get_activity

    async def event_generator() -> AsyncIterator[str]:
        cursor = since_seq
        idle_ticks = 0
        # 最长保持 30 分钟或空闲 90 秒无新日志即关闭（前端可重连）
        while not (request is not None and await request.is_disconnected()):
            data = get_activity(safe_id, cursor)
            entries = data["entries"]
            if entries:
                cursor = data["last_seq"]
                idle_ticks = 0
                yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
            else:
                idle_ticks += 1
                if idle_ticks >= 225 or data.get("running_stage") is None and idle_ticks >= 45:
                    break
            await asyncio.sleep(0.4)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# 虚拟舞台：动作目录、模型扫描与驱动时间轴
# ---------------------------------------------------------------------------


@app.get("/api/avatar/catalog")
def get_avatar_catalog() -> dict:
    """动作白名单 + Live2D 参数映射 + 情绪偏置，供前端渲染与提示使用。"""
    from backend.services import avatar_actions

    return avatar_actions.catalog()


@app.get("/api/projects/{project_id}/avatar/cues")
def get_avatar_cues(
    project_id: str,
    include_mouth: bool = True,
    mouth_fps: int = 25,
    include_spectrum: bool = False,
    fps: int | None = None,
    spectrum_bands: int = 16,
) -> dict:
    """把脚本文本编译成舞台 cue：情绪、动作、参数轨道、口型与确定性 16 频段频谱包络。"""
    from backend.services import avatar_actions

    safe_id = _validate_project_id(project_id)
    script = load_project_script(safe_id)
    effective_fps = max(10, min(60, int(fps if fps is not None else mouth_fps)))
    bands = max(4, min(64, int(spectrum_bands)))

    def _resolve_seg_wav(seg) -> Path | None:
        if not getattr(seg, "tts_wav", None):
            return None
        try:
            path = config.resolve_media_path(seg.tts_wav)
        except (OSError, ValueError):
            return None
        return path if path.is_file() else None

    mouth_provider = None
    if include_mouth:
        def mouth_provider(seg):
            path = _resolve_seg_wav(seg)
            if path is None:
                return None
            return avatar_actions.mouth_envelope_from_wav(path, fps=effective_fps)

    spectrum_provider = None
    if include_spectrum:
        def spectrum_provider(seg):
            path = _resolve_seg_wav(seg)
            if path is None:
                return None
            return avatar_actions.spectrum_envelope_from_wav(path, fps=effective_fps, bands=bands)

    cues = avatar_actions.compile_cues(
        segments=script.segments,
        mouth_fps=effective_fps,
        mouth_provider=mouth_provider,
        spectrum_provider=spectrum_provider,
    )
    return {
        "project_id": safe_id,
        "fps": effective_fps,
        "duration": script.media.duration,
        "spectrum_bands": bands if include_spectrum else 0,
        "cues": cues,
    }


@app.get("/api/avatar/models")
def list_avatar_models() -> dict:
    """扫描 assets/models 下的 Live2D 模型，供前端下拉与角色绑定使用。"""
    root = config.ASSETS_DIR / "models"
    items = [item.model_dump(mode="json") for item in stage_assets.list_live2d_assets()]
    return {"models": items, "root": str(root)}


@app.get("/api/stage/assets", response_model=StageAssetsResponse)
def get_stage_assets(project_id: str | None = None) -> StageAssetsResponse:
    """列出全局与指定项目的 Live2D、2D 立绘包、上传媒体及内置 SVG 演播室道具。"""
    safe_project_id = _validate_project_id(project_id) if project_id else None
    return stage_assets.list_all_stage_assets(project_id=safe_project_id)


@app.post("/api/stage/assets/live2d", response_model=StageLive2DAsset)
async def upload_stage_live2d(
    file: UploadFile = File(...),
    label: str = Form(default=""),
) -> StageLive2DAsset:
    """上传并安全解压 Live2D .zip 模型包到全局资产库。"""
    raw = await file.read()
    return stage_assets.import_live2d_zip(
        filename=file.filename or "live2d.zip",
        raw_bytes=raw,
        label=label or None,
    )


@app.post("/api/stage/assets/sprite-pack", response_model=StageSpritePackAsset)
async def upload_stage_sprite_pack(
    label: str = Form(...),
    files: List[UploadFile] = File(...),
    slots: List[str] = Form(default=[]),
    talk_bounce: float = Form(default=0.015),
    mouth_threshold: float = Form(default=0.12),
) -> StageSpritePackAsset:
    """上传单张或多状态 2D 立绘 PNG 并注册为 SpritePackConfig。"""
    if not files:
        raise ValueError("请至少上传 1 张 2D 立绘图片")
    if slots and len(slots) != len(files):
        raise ValueError("立绘槽位数量与上传文件数量不一致")

    slot_map: Dict[str, tuple[str, bytes]] = {}
    for index, upload in enumerate(files):
        slot_key = slots[index] if slots else ("neutral:idle_closed" if index == 0 else f"neutral:slot_{index}")
        if not slots and index > 0:
            raise ValueError("上传多张立绘时必须通过 slots 指定对应的情绪与口型槽位")
        raw = await upload.read()
        slot_map[slot_key] = (upload.filename or f"frame_{index}.png", raw)

    return stage_assets.create_sprite_pack(
        label=label,
        slots=slot_map,
        talk_bounce=max(0.0, min(0.1, float(talk_bounce))),
        mouth_threshold=max(0.01, min(0.8, float(mouth_threshold))),
    )


@app.post("/api/stage/assets/media", response_model=StageMediaAsset)
async def upload_stage_media_asset(
    file: UploadFile = File(...),
    scope: Literal["global", "project"] = Form(default="global"),
    category: Literal["backdrop", "prop", "screen", "logo"] = Form(default="prop"),
    project_id: str = Form(default=""),
    label: str = Form(default=""),
) -> StageMediaAsset:
    """上传舞台背景图、透明道具、台标或演播大屏讲解素材。"""
    safe_project_id: str | None = None
    if scope == "project":
        safe_project_id = _validate_project_id(project_id)
        load_project_script(safe_project_id)
    raw = await file.read()
    return stage_assets.upload_stage_media(
        filename=file.filename or "media.png",
        raw_bytes=raw,
        scope=scope,
        category=category,
        project_id=safe_project_id,
        label=label or None,
    )


@app.delete("/api/stage/assets/{kind}/{asset_id}", response_model=StageAssetDeleteResponse)
def remove_stage_asset(
    kind: Literal["live2d", "sprite", "media", "builtin"],
    asset_id: str,
    project_id: str | None = None,
) -> StageAssetDeleteResponse:
    """删除用户上传的舞台资产（保护内置演播室资产不可删除）。"""
    safe_project_id = _validate_project_id(project_id) if project_id else None
    return stage_assets.delete_stage_asset(kind=kind, asset_id=asset_id, project_id=safe_project_id)


@app.get("/api/stage/presets", response_model=StagePresetListResponse)
def get_stage_presets() -> StagePresetListResponse:
    """列出 4 套内置舞台模板以及用户保存的跨项目自定义模板。"""
    return StagePresetListResponse(presets=stage_assets.list_stage_presets())


@app.post("/api/stage/presets", response_model=StagePreset)
def save_stage_preset(req: StagePresetCreateRequest) -> StagePreset:
    """将当前舞台配置另存为跨项目可复用模板。"""
    return stage_assets.create_stage_preset(req)


@app.delete("/api/stage/presets/{preset_id}", response_model=StagePresetDeleteResponse)
def remove_stage_preset(preset_id: str) -> StagePresetDeleteResponse:
    """删除指定用户自定义舞台模板（内置模板受保护）。"""
    return stage_assets.delete_stage_preset(preset_id)


@app.post("/api/projects/{project_id}/stage/auto-direct", response_model=StageAutoDirectResponse)
def auto_direct_project_stage(
    project_id: str,
    req: StageAutoDirectRequest | None = None,
) -> StageAutoDirectResponse:
    """触发 AI 舞台导演一键自动编排动作、克制切镜、大屏切图与氛围灯光。"""
    from backend.services.activity_log import begin_stage, end_stage

    safe_id = _validate_project_id(project_id)
    payload = req or StageAutoDirectRequest()
    begin_stage(safe_id, "stage", "AI 舞台导演正在分析剧本与素材并排演机位/动作…")
    try:
        result = stage_director.auto_direct_stage(safe_id, payload)
        end_stage(safe_id, "stage", result.summary, level="success")
        return result
    except Exception as exc:
        end_stage(safe_id, "stage", f"AI 舞台导演排演失败：{_err_detail(exc)}", level="error")
        raise


@app.websocket("/api/ws/projects/{project_id}/stage/render")
async def render_stage_video_ws(websocket: WebSocket, project_id: str) -> None:
    """2.5D 虚拟舞台确定性逐帧 MP4 导出 WebSocket 流端点（每 8 帧 ACK 背压 + 四轨混音合流）。"""
    from backend.services.activity_log import begin_stage, end_stage

    await websocket.accept()
    session: stage_exporter.StageRenderSession | None = None
    safe_id: str | None = None
    stage_started = False

    async def _send_json_safe(payload: dict) -> None:
        try:
            await websocket.send_json(payload)
        except Exception:
            pass

    try:
        safe_id = _validate_project_id(project_id)
        raw_handshake = await websocket.receive_json()
        req = stage_exporter.StageRenderHandshake.model_validate(raw_handshake)

        with project_task_guard(safe_id):
            script = load_project_script(safe_id)
            begin_stage(
                safe_id,
                "export",
                f"开始导出 2.5D 虚拟舞台 MP4（{req.width}×{req.height} @ {req.fps}fps）",
            )
            stage_started = True

            session = stage_exporter.StageRenderSession(script, req)
            ready_payload = await asyncio.to_thread(session.prepare)
            await websocket.send_json(ready_payload)

            ack_every = stage_exporter.STAGE_EXPORT_ACK_EVERY
            finished_requested = False

            while True:
                msg = await websocket.receive()
                msg_type = msg.get("type")
                if msg_type == "websocket.disconnect":
                    session.abort()
                    end_stage(safe_id, "export", "虚拟舞台导出连接中断，已自动回收任务", level="warn")
                    stage_started = False
                    return

                raw_bytes = msg.get("bytes")
                if raw_bytes is not None:
                    received = await asyncio.to_thread(session.write_frame, raw_bytes)
                    if received % ack_every == 0:
                        await websocket.send_json(
                            {
                                "type": "ack",
                                "received": received,
                                "total_frames": session.total_frames,
                            }
                        )
                    continue

                raw_text = msg.get("text")
                if raw_text is not None:
                    ctrl = json.loads(raw_text)
                    ctrl_type = ctrl.get("type")
                    if ctrl_type == "cancel":
                        session.abort()
                        await _send_json_safe({"type": "cancelled"})
                        end_stage(safe_id, "export", "用户已取消虚拟舞台 MP4 导出", level="warn")
                        stage_started = False
                        return
                    if ctrl_type == "finish":
                        finished_requested = True
                        break

            if not finished_requested:
                session.abort()
                return

            await websocket.send_json({"type": "encoding"})
            result = await asyncio.to_thread(session.finish)
            session = None

            # 在当前持有 project_task_guard(RLock) 的事件循环线程回写 script.media.output_video
            latest = load_project_script(safe_id)
            latest.media.output_video = result["output_video"]
            save_project_script(latest)

            end_stage(
                safe_id,
                "export",
                f"虚拟舞台 MP4 导出完成：{result['saved_path']}（{result['duration']:.1f}s）",
                level="success",
            )
            stage_started = False
            await websocket.send_json({"type": "complete", "result": result})
    except WebSocketDisconnect:
        if session is not None:
            session.abort()
        if safe_id and stage_started:
            end_stage(safe_id, "export", "虚拟舞台导出客户端断连，已清理临时文件", level="warn")
    except Exception as exc:
        if session is not None:
            session.abort()
        if safe_id and stage_started:
            end_stage(safe_id, "export", f"虚拟舞台导出失败：{_err_detail(exc)}", level="error")
        await _send_json_safe({"type": "error", "detail": _err_detail(exc)})
    finally:
        if session is not None:
            session.abort()
        try:
            await websocket.close()
        except Exception:
            pass
