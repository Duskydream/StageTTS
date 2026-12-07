import createClient from "openapi-fetch";
import type { components, paths } from "../types/api.generated";
import type {
  AgentChatResponse,
  AutoEmotionRefsResponse,
  ExportDirsResponse,
  FinetuneJobStatus,
  FinetuneStartRequest,
  GpuDevice,
  GpuStatusResponse,
  HealthResponse,
  ParseStatusResponse,
  ProjectMode,
  ProjectScript,
  ReferencePreview,
  ReferenceUploadResponse,
  RenderRequest,
  RenderResponse,
  ScriptSnapshotListResponse,
  SubtitleLayout,
  SynthesizeResponse,
  TranslationResponse,
  UploadResponse,
  VoicePreset,
  VoicePresetCreateRequest,
  VoicePresetDeleteResponse,
  VoicePresetListResponse,
} from "../types/script";

export type { ExportDirsResponse, GpuDevice, HealthResponse, ParseStatusResponse, UploadResponse };

export class ApiError extends Error {
  status: number;
  isNotImplemented: boolean;
  isNetworkError: boolean;

  constructor(message: string, status: number, options?: { isNetworkError?: boolean }) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.isNotImplemented = status === 501;
    this.isNetworkError = Boolean(options?.isNetworkError);
  }
}

export const apiClient = createClient<paths>({ baseUrl: "" });

function formatApiErrorDetail(raw: unknown, status: number): string {
  if (typeof raw === "string" && raw.trim()) {
    return raw.trim();
  }
  if (Array.isArray(raw)) {
    const items = raw
      .map((item) => {
        if (typeof item === "string") return item.trim();
        if (item && typeof item === "object") {
          const rec = item as { loc?: unknown[]; msg?: unknown; message?: unknown };
          const path = Array.isArray(rec.loc)
            ? rec.loc.filter((part) => part !== "body").join(".")
            : "";
          const msg =
            typeof rec.msg === "string"
              ? rec.msg
              : typeof rec.message === "string"
                ? rec.message
                : JSON.stringify(item);
          return path ? `${path}: ${msg}` : msg;
        }
        return String(item);
      })
      .filter(Boolean);
    if (items.length > 0) {
      return items.join("；");
    }
  }
  if (raw && typeof raw === "object") {
    const rec = raw as { detail?: unknown; message?: unknown; msg?: unknown };
    if (typeof rec.detail === "string" && rec.detail.trim()) return rec.detail.trim();
    if (typeof rec.message === "string" && rec.message.trim()) return rec.message.trim();
    if (typeof rec.msg === "string" && rec.msg.trim()) return rec.msg.trim();
    try {
      return JSON.stringify(raw);
    } catch {
      // ignore serialization failure
    }
  }
  return `请求失败 (${status})`;
}

async function unwrap<T>(
  promise: Promise<{ data?: T; error?: unknown; response: Response }>,
): Promise<T> {
  let result: { data?: T; error?: unknown; response: Response };
  try {
    result = await promise;
  } catch (err) {
    throw new ApiError(err instanceof Error ? err.message : "无法连接到 StageTTS 后端服务", 0, {
      isNetworkError: true,
    });
  }

  if (!result.response.ok || result.error !== undefined || result.data === undefined) {
    const errObj = result.error as { detail?: unknown } | undefined;
    const detail = formatApiErrorDetail(errObj?.detail ?? result.error, result.response.status);
    throw new ApiError(detail, result.response.status);
  }

  return result.data;
}

export type TrainingSettingsResponse = components["schemas"]["TrainingSettingsResponse"];
export type TrainingSettings = components["schemas"]["TrainingSettings"];
export function fetchTrainingSettings(): Promise<TrainingSettingsResponse> {
  return unwrap(apiClient.GET("/api/settings/training", { cache: "no-store" }));
}
export function saveTrainingSettings(
  settings: TrainingSettings,
): Promise<TrainingSettingsResponse> {
  return unwrap(apiClient.PUT("/api/settings/training", { body: settings }));
}
export function applyInferenceBaseModel(
  baseModel: TrainingSettings["base_model"],
): Promise<TrainingSettingsResponse> {
  return unwrap(
    apiClient.PUT("/api/settings/training/inference", { body: { base_model: baseModel } }),
  );
}

export type TtsEngineId = "gpt_sovits" | "gpt_sovits_v5" | "cosyvoice3";

export interface TtsEngineOption {
  id: TtsEngineId;
  label: string;
  available: boolean;
  missing_files: string[];
}

export interface TtsSettingsResponse {
  engine: TtsEngineId;
  engines: TtsEngineOption[];
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(url, init);
  } catch (err) {
    throw new ApiError(err instanceof Error ? err.message : "无法连接到 StageTTS 后端服务", 0, {
      isNetworkError: true,
    });
  }
  const payload = (await response.json().catch(() => null)) as { detail?: string } | null;
  if (!response.ok || payload === null) {
    throw new ApiError(payload?.detail || `请求失败 (${response.status})`, response.status);
  }
  return payload as T;
}

export function fetchTtsSettings(): Promise<TtsSettingsResponse> {
  return requestJson<TtsSettingsResponse>("/api/settings/tts", { cache: "no-store" });
}

export function saveTtsEngine(engine: TtsEngineId): Promise<TtsSettingsResponse> {
  return requestJson<TtsSettingsResponse>("/api/settings/tts", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ engine }),
  });
}

export type LLMSettings = components["schemas"]["LLMSettingsResponse"];
export type LLMSettingsUpdate = components["schemas"]["LLMSettingsUpdate"];
export type LLMSettingsTestResult = components["schemas"]["LLMSettingsTestResult"];

export function fetchLLMSettings(): Promise<LLMSettings> {
  return unwrap(apiClient.GET("/api/settings/llm", { cache: "no-store" }));
}

export function saveLLMSettings(settings: LLMSettingsUpdate): Promise<LLMSettings> {
  return unwrap(apiClient.PUT("/api/settings/llm", { body: settings }));
}

export function testLLMSettings(
  target: "primary" | "director" = "primary",
): Promise<LLMSettingsTestResult> {
  return unwrap(apiClient.POST("/api/settings/llm/test", { body: { target } }));
}

export function checkHealth(): Promise<HealthResponse> {
  return unwrap(apiClient.GET("/api/health", { cache: "no-store" }));
}

export function fetchGpuStatus(signal?: AbortSignal): Promise<GpuStatusResponse> {
  return unwrap(apiClient.GET("/api/gpu", { signal, cache: "no-store" }));
}

export async function fetchProjects(): Promise<string[]> {
  const data = await unwrap(apiClient.GET("/api/projects"));
  return data.projects;
}

export async function deleteProject(
  projectId: string,
): Promise<{ status: string; project_id: string }> {
  let response: Response;
  try {
    response = await fetch(`/api/projects/${encodeURIComponent(projectId)}`, {
      method: "DELETE",
    });
  } catch (err) {
    throw new ApiError(err instanceof Error ? err.message : "无法连接到 StageTTS 后端服务", 0, {
      isNetworkError: true,
    });
  }
  const payload = await response.json().catch(() => undefined);
  if (!response.ok) {
    const errObj = payload as { detail?: unknown } | undefined;
    throw new ApiError(
      formatApiErrorDetail(errObj?.detail ?? payload, response.status),
      response.status,
    );
  }
  return payload as { status: string; project_id: string };
}

export async function renameProject(
  projectId: string,
  newProjectId: string,
): Promise<{ status: string; project_id: string; new_project_id: string }> {
  let response: Response;
  try {
    response = await fetch(`/api/projects/${encodeURIComponent(projectId)}/rename`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ new_project_id: newProjectId }),
    });
  } catch (err) {
    throw new ApiError(err instanceof Error ? err.message : "无法连接到 StageTTS 后端服务", 0, {
      isNetworkError: true,
    });
  }
  const payload = await response.json().catch(() => undefined);
  if (!response.ok) {
    const errObj = payload as { detail?: unknown } | undefined;
    throw new ApiError(
      formatApiErrorDetail(errObj?.detail ?? payload, response.status),
      response.status,
    );
  }
  return payload as { status: string; project_id: string; new_project_id: string };
}

export function uploadProjectMedia(
  file: File,
  mode: ProjectMode = "video_dubbing",
  projectId = "",
): Promise<UploadResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("mode", mode);
  if (projectId) {
    form.append("project_id", projectId);
  }
  return unwrap(
    apiClient.POST("/api/projects/upload", {
      body: form as unknown as components["schemas"]["Body_upload_project_media_api_projects_upload_post"],
    }),
  );
}

export function fetchProjectScript(projectId: string): Promise<ProjectScript> {
  return unwrap(
    apiClient.GET("/api/projects/{project_id}/script", {
      params: { path: { project_id: projectId } },
    }),
  );
}

export function saveProjectScript(script: ProjectScript): Promise<ProjectScript> {
  return unwrap(
    apiClient.PUT("/api/projects/{project_id}/script", {
      params: { path: { project_id: script.project_id } },
      body: script,
    }),
  );
}

export function uploadReference(projectId: string, file: File): Promise<ReferenceUploadResponse> {
  const form = new FormData();
  form.append("file", file);
  return unwrap(
    apiClient.POST("/api/projects/{project_id}/references", {
      params: { path: { project_id: projectId } },
      body: form as unknown as components["schemas"]["Body_upload_project_reference_api_projects__project_id__references_post"],
    }),
  );
}

export function previewAutomaticReference(
  projectId: string,
  speaker: string,
): Promise<ReferencePreview> {
  return unwrap(
    apiClient.POST("/api/projects/{project_id}/characters/{speaker}/reference-preview", {
      params: { path: { project_id: projectId, speaker } },
    }),
  );
}

export function autoMatchEmotionRefs(
  projectId: string,
  speaker: string,
  overwrite = false,
): Promise<AutoEmotionRefsResponse> {
  return unwrap(
    apiClient.POST("/api/projects/{project_id}/characters/{speaker}/emotion-refs", {
      params: { path: { project_id: projectId, speaker } },
      body: { overwrite },
    }),
  );
}

export function startCharacterFinetune(
  projectId: string,
  speaker: string,
  payload: Partial<FinetuneStartRequest> = {},
): Promise<FinetuneJobStatus> {
  return unwrap(
    apiClient.POST("/api/projects/{project_id}/characters/{speaker}/finetune", {
      params: { path: { project_id: projectId, speaker } },
      body: {
        allow_unreviewed: false,
        bind_to_character: true,
        save_as_preset: true,
        mode: "auto",
        ...payload,
      },
    }),
  );
}

export function fetchFinetuneStatus(
  projectId: string,
  speaker?: string,
): Promise<FinetuneJobStatus> {
  return unwrap(
    apiClient.GET("/api/projects/{project_id}/finetune/status", {
      params: {
        path: { project_id: projectId },
        query: speaker ? { speaker } : undefined,
      },
      cache: "no-store",
    }),
  );
}

export function translateProject(
  projectId: string,
  options?: {
    target_lang?: string | null;
    natural_polish?: boolean;
    web_search?: boolean;
    segment_ids?: number[];
  },
): Promise<TranslationResponse> {
  return unwrap(
    apiClient.POST("/api/projects/{project_id}/translate", {
      params: { path: { project_id: projectId } },
      body: options
        ? {
            target_lang: options.target_lang,
            natural_polish: options.natural_polish ?? false,
            web_search: options.web_search ?? false,
            segment_ids: options.segment_ids,
          }
        : undefined,
    }),
  );
}

export function parseProjectMedia(
  projectId: string,
  options: {
    target_lang: string;
    source_lang?: string | null;
    parse_backend?: "moss" | "whisperx_diarizen" | null;
    compute_type?: "float16" | "int8_float16" | "int8" | "float32" | null;
    device?: "auto" | "cuda" | "cpu" | null;
    skip_llm?: boolean;
    whisper_model?: string | null;
    diarizen_ahc_threshold?: number | null;
    diarizen_fa?: number | null;
    diarizen_fb?: number | null;
    reuse_stems?: boolean;
    natural_polish?: boolean;
    web_search?: boolean;
  },
): Promise<ProjectScript> {
  return unwrap(
    apiClient.POST("/api/projects/{project_id}/parse", {
      params: { path: { project_id: projectId } },
      body: {
        target_lang: options.target_lang,
        source_lang:
          options.source_lang && ["zh", "en", "ja", "ko", "yue"].includes(options.source_lang)
            ? (options.source_lang as "zh" | "en" | "ja" | "ko" | "yue")
            : undefined,
        ...(options.parse_backend ? { parse_backend: options.parse_backend } : {}),
        ...(options.compute_type ? { compute_type: options.compute_type } : {}),
        ...(options.device ? { device: options.device } : {}),
        ...(options.skip_llm !== undefined ? { skip_llm: options.skip_llm } : {}),
        ...(options.whisper_model ? { whisper_model: options.whisper_model } : {}),
        ...(options.diarizen_ahc_threshold !== undefined && options.diarizen_ahc_threshold !== null
          ? { diarizen_ahc_threshold: options.diarizen_ahc_threshold }
          : {}),
        ...(options.diarizen_fa !== undefined && options.diarizen_fa !== null
          ? { diarizen_fa: options.diarizen_fa }
          : {}),
        ...(options.diarizen_fb !== undefined && options.diarizen_fb !== null
          ? { diarizen_fb: options.diarizen_fb }
          : {}),
        ...(options.reuse_stems !== undefined ? { reuse_stems: options.reuse_stems } : {}),
        natural_polish: options.natural_polish ?? true,
        web_search: options.web_search ?? false,
      },
    }),
  );
}

export function fetchParseStatus(projectId: string): Promise<ParseStatusResponse> {
  return unwrap(
    apiClient.GET("/api/projects/{project_id}/parse/status", {
      params: { path: { project_id: projectId } },
    }),
  );
}

/**
 * 通过 SSE 实时订阅离线解析进度与日志，返回关闭订阅的清理函数。
 */
export function subscribeParseStatus(
  projectId: string,
  onUpdate: (status: ParseStatusResponse) => void,
  onError?: () => void,
): () => void {
  if (typeof EventSource === "undefined") {
    onError?.();
    return () => {};
  }
  const url = `/api/projects/${encodeURIComponent(projectId)}/parse/stream`;
  const source = new EventSource(url);
  source.onmessage = (event) => {
    try {
      const data = JSON.parse(event.data) as ParseStatusResponse;
      onUpdate(data);
    } catch {
      // ignore malformed SSE chunk
    }
  };
  source.onerror = () => {
    source.close();
    onError?.();
  };
  return () => {
    source.close();
  };
}

export function synthesizeSegments(
  projectId: string,
  segmentIds?: number[],
  options?: { autoAgentQa?: boolean },
): Promise<SynthesizeResponse> {
  return unwrap(
    apiClient.POST("/api/projects/{project_id}/synthesize", {
      params: { path: { project_id: projectId } },
      body: {
        segment_ids: segmentIds ?? null,
        auto_agent_qa: Boolean(options?.autoAgentQa),
      },
    }),
  );
}

export interface ClearDubbingRequest {
  segment_ids?: number[] | null;
  speaker?: string | null;
  clear_finetune_weights?: boolean;
  delete_files?: boolean;
}

export interface ClearDubbingResponse {
  project_id: string;
  cleared_segment_ids: number[];
  cleared_speakers: string[];
  deleted_files: number;
  script: ProjectScript;
}

export function clearProjectDubbing(
  projectId: string,
  options: ClearDubbingRequest = {},
): Promise<ClearDubbingResponse> {
  return requestJson<ClearDubbingResponse>(
    `/api/projects/${encodeURIComponent(projectId)}/clear-dubbing`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(options),
    },
  );
}

export function runAutoQa(
  projectId: string,
  options?: { maxRounds?: number; autoSynthesize?: boolean },
): Promise<AgentChatResponse> {
  return unwrap(
    apiClient.POST("/api/projects/{project_id}/agent/auto-qa", {
      params: { path: { project_id: projectId } },
      body: {
        max_rounds: options?.maxRounds ?? 2,
        auto_synthesize: options?.autoSynthesize ?? true,
      },
    }),
  );
}

export type ReRefineResponse = components["schemas"]["ReRefineResponse"];
export type ReanalyzeAcousticsResponse = components["schemas"]["ReanalyzeAcousticsResponse"];
export type SpeakerVerifyResponse = components["schemas"]["SpeakerVerifyResponse"];
export type ProjectMetricsResponse = components["schemas"]["ProjectMetricsResponse"];

export function reRefineProject(projectId: string, dryRun = false): Promise<ReRefineResponse> {
  return unwrap(
    apiClient.POST("/api/projects/{project_id}/re-refine", {
      params: { path: { project_id: projectId } },
      body: { dry_run: dryRun },
    }),
  );
}

export function reanalyzeAcoustics(projectId: string): Promise<ReanalyzeAcousticsResponse> {
  return unwrap(
    apiClient.POST("/api/projects/{project_id}/reanalyze-acoustics", {
      params: { path: { project_id: projectId } },
    }),
  );
}

export function verifySpeakers(
  projectId: string,
  options?: { segmentIds?: number[]; markReview?: boolean },
): Promise<SpeakerVerifyResponse> {
  return unwrap(
    apiClient.POST("/api/projects/{project_id}/verify-speakers", {
      params: { path: { project_id: projectId } },
      body: {
        segment_ids: options?.segmentIds ?? null,
        mark_review: options?.markReview ?? true,
      },
    }),
  );
}

export function fetchProjectMetrics(projectId: string): Promise<ProjectMetricsResponse> {
  return unwrap(
    apiClient.GET("/api/projects/{project_id}/metrics", {
      params: { path: { project_id: projectId } },
      cache: "no-store",
    }),
  );
}

export type ActivityLogResponse = components["schemas"]["ActivityLogResponse"];

/** 拉取项目运行时间线（sinceSeq>0 为增量）；前端关闭后重开用它恢复历史。 */
export function fetchProjectActivity(
  projectId: string,
  sinceSeq = 0,
  limit = 400,
): Promise<ActivityLogResponse> {
  return unwrap(
    apiClient.GET("/api/projects/{project_id}/activity", {
      params: { path: { project_id: projectId }, query: { since_seq: sinceSeq, limit } },
      cache: "no-store",
    }),
  );
}

/**
 * 通过 SSE 实时订阅项目活动时间线，返回关闭订阅的清理函数。
 * EventSource 原生自动重连：后端空闲时会主动关流，浏览器会自行重连，
 * 因此这里**不**在 onerror 里 close（否则将永久退化为轮询）。断线重连
 * 仍用同一 sinceSeq，服务端按 seq 去重，不会重复或丢日志。
 */
export function subscribeProjectActivity(
  projectId: string,
  handlers: {
    onUpdate: (data: ActivityLogResponse) => void;
    onOpen?: () => void;
    onError?: () => void;
  },
  sinceSeq = 0,
): () => void {
  if (typeof EventSource === "undefined") {
    handlers.onError?.();
    return () => {};
  }
  const url = `/api/projects/${encodeURIComponent(projectId)}/activity/stream${sinceSeq > 0 ? `?since_seq=${sinceSeq}` : ""}`;
  const source = new EventSource(url);
  source.onopen = () => handlers.onOpen?.();
  source.onmessage = (event) => {
    try {
      handlers.onUpdate(JSON.parse(event.data) as ActivityLogResponse);
    } catch {
      // ignore malformed SSE chunk
    }
  };
  source.onerror = () => {
    // 让 EventSource 自行重连；仅通知调用方（用于判断是否需要轮询兜底）。
    handlers.onError?.();
  };
  return () => {
    source.close();
  };
}

export function sendAgentChat(
  projectId: string,
  message: string,
  autoSynthesize = true,
): Promise<AgentChatResponse> {
  return unwrap(
    apiClient.POST("/api/projects/{project_id}/agent/chat", {
      params: { path: { project_id: projectId } },
      body: { message, auto_synthesize: autoSynthesize },
    }),
  );
}

export function fetchExportDirs(): Promise<ExportDirsResponse> {
  return unwrap(apiClient.GET("/api/export/dirs"));
}

export function getSubtitlesUrl(projectId: string, layout: SubtitleLayout = "target"): string {
  return `/api/projects/${encodeURIComponent(projectId)}/subtitles?layout=${encodeURIComponent(layout)}`;
}

export function renderVideo(
  projectId: string,
  options: Partial<RenderRequest> = {},
): Promise<RenderResponse> {
  return unwrap(
    apiClient.POST("/api/projects/{project_id}/render", {
      params: { path: { project_id: projectId } },
      body: {
        burn_watermark: false,
        burn_subtitles: "none",
        auto_fit_overflow: true,
        ...options,
      },
    }),
  );
}

export function fetchProjectHistory(projectId: string): Promise<ScriptSnapshotListResponse> {
  return unwrap(
    apiClient.GET("/api/projects/{project_id}/history", {
      params: { path: { project_id: projectId } },
    }),
  );
}

export function restoreProjectSnapshot(
  projectId: string,
  snapshotId: string,
): Promise<ProjectScript> {
  return unwrap(
    apiClient.POST("/api/projects/{project_id}/history/{snapshot_id}/restore", {
      params: { path: { project_id: projectId, snapshot_id: snapshotId } },
    }),
  );
}

export function fetchVoicePresets(): Promise<VoicePresetListResponse> {
  return unwrap(apiClient.GET("/api/voice-presets"));
}

export function createVoicePreset(payload: VoicePresetCreateRequest): Promise<VoicePreset> {
  return unwrap(
    apiClient.POST("/api/voice-presets", {
      body: payload,
    }),
  );
}

export function deleteVoicePreset(presetId: string): Promise<VoicePresetDeleteResponse> {
  return unwrap(
    apiClient.DELETE("/api/voice-presets/{preset_id}", {
      params: { path: { preset_id: presetId } },
    }),
  );
}

export type CacheCleanupResponse = components["schemas"]["CacheCleanupResponse"];

export function reclusterProject(
  projectId: string,
  options?: {
    diarizen_ahc_threshold?: number | null;
    diarizen_fa?: number | null;
    diarizen_fb?: number | null;
  },
): Promise<ProjectScript> {
  return unwrap(
    apiClient.POST("/api/projects/{project_id}/recluster", {
      params: { path: { project_id: projectId } },
      body: options ?? null,
    }),
  );
}

export function matchDubbingLoudness(projectId: string): Promise<ProjectScript> {
  return unwrap(
    apiClient.POST("/api/projects/{project_id}/match-dubbing-loudness", {
      params: { path: { project_id: projectId } },
    }),
  );
}

export function cleanupSystemCache(): Promise<CacheCleanupResponse> {
  return unwrap(apiClient.POST("/api/system/cleanup-cache"));
}

export function analyzePerformance(
  projectId: string,
  segmentIds: number[],
  enableEmotion = false,
): Promise<components["schemas"]["PerformanceAnalysisResponse"]> {
  return unwrap(
    apiClient.POST("/api/projects/{project_id}/analyze-performance", {
      params: { path: { project_id: projectId } },
      body: { segment_ids: segmentIds, enable_emotion: enableEmotion, enable_prosody: true },
    }),
  );
}
