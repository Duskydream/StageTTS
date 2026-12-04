import type {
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
} from "../types/script";
import type { AvatarActionCue } from "../types/stage";

const API_BASE = "/api";

export interface AvatarCatalogEntry {
  id: string;
  label: string;
  aliases: string[];
  duration: number;
  curve: string;
  vrm_expression: string;
  params: Record<string, Array<[number, number]>>;
}

export interface AvatarCatalog {
  actions: AvatarCatalogEntry[];
  emotions: Record<string, Record<string, number>>;
  vrm_emotions: Record<string, string>;
}

export interface AvatarCuesResponse {
  project_id: string;
  fps: number;
  duration: number | null;
  spectrum_bands?: number;
  cues: AvatarActionCue[];
}

async function readErrorMessage(response: Response, fallback: string): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: string };
    if (body?.detail) {
      return body.detail;
    }
  } catch {
    /* 使用兜底提示 */
  }
  return `${fallback}（${response.status}）`;
}

export async function fetchAvatarCatalog(): Promise<AvatarCatalog> {
  const response = await fetch(`${API_BASE}/avatar/catalog`);
  if (!response.ok) {
    throw new Error(await readErrorMessage(response, "动作目录读取失败"));
  }
  return (await response.json()) as AvatarCatalog;
}

export async function fetchAvatarCues(
  projectId: string,
  options:
    | boolean
    | {
        includeMouth?: boolean;
        includeSpectrum?: boolean;
        fps?: number;
        spectrumBands?: number;
      } = true,
): Promise<AvatarCuesResponse> {
  const normalized = typeof options === "boolean" ? { includeMouth: options } : options;
  const params = new URLSearchParams({
    include_mouth: String(normalized.includeMouth ?? true),
    include_spectrum: String(normalized.includeSpectrum ?? true),
  });
  if (normalized.fps) {
    params.set("fps", String(normalized.fps));
  }
  if (normalized.spectrumBands) {
    params.set("spectrum_bands", String(normalized.spectrumBands));
  }
  const response = await fetch(
    `${API_BASE}/projects/${encodeURIComponent(projectId)}/avatar/cues?${params}`,
  );
  if (!response.ok) {
    throw new Error(await readErrorMessage(response, "舞台时间轴读取失败"));
  }
  return (await response.json()) as AvatarCuesResponse;
}

export interface AvatarModelEntry {
  id: string;
  label: string;
  url: string;
  format: string;
  size_mb: number;
  expressions?: string[];
  motion_groups?: string[];
}

export async function fetchAvatarModels(): Promise<AvatarModelEntry[]> {
  const response = await fetch(`${API_BASE}/avatar/models`);
  if (!response.ok) {
    throw new Error(await readErrorMessage(response, "模型列表读取失败"));
  }
  const data = (await response.json()) as { models: AvatarModelEntry[] };
  return data.models ?? [];
}

export async function fetchStageAssets(projectId?: string | null): Promise<StageAssetsResponse> {
  const query = projectId ? `?project_id=${encodeURIComponent(projectId)}` : "";
  const response = await fetch(`${API_BASE}/stage/assets${query}`);
  if (!response.ok) {
    throw new Error(await readErrorMessage(response, "舞台资产列表读取失败"));
  }
  return (await response.json()) as StageAssetsResponse;
}

export async function uploadStageLive2D(file: File, label?: string): Promise<StageLive2DAsset> {
  const form = new FormData();
  form.append("file", file);
  if (label?.trim()) {
    form.append("label", label.trim());
  }
  const response = await fetch(`${API_BASE}/stage/assets/live2d`, {
    method: "POST",
    body: form,
  });
  if (!response.ok) {
    throw new Error(await readErrorMessage(response, "Live2D 模型上传失败"));
  }
  return (await response.json()) as StageLive2DAsset;
}

export async function uploadStageSpritePack(params: {
  label: string;
  entries: Array<{ slot: string; file: File }>;
  talkBounce?: number;
  mouthThreshold?: number;
}): Promise<StageSpritePackAsset> {
  const form = new FormData();
  form.append("label", params.label);
  if (params.talkBounce !== undefined) {
    form.append("talk_bounce", String(params.talkBounce));
  }
  if (params.mouthThreshold !== undefined) {
    form.append("mouth_threshold", String(params.mouthThreshold));
  }
  for (const entry of params.entries) {
    form.append("files", entry.file);
    form.append("slots", entry.slot);
  }
  const response = await fetch(`${API_BASE}/stage/assets/sprite-pack`, {
    method: "POST",
    body: form,
  });
  if (!response.ok) {
    throw new Error(await readErrorMessage(response, "2D 立绘上传失败"));
  }
  return (await response.json()) as StageSpritePackAsset;
}

export async function uploadStageMedia(params: {
  file: File;
  scope?: "global" | "project";
  category?: "backdrop" | "prop" | "screen" | "logo";
  projectId?: string | null;
  label?: string;
}): Promise<StageMediaAsset> {
  const form = new FormData();
  form.append("file", params.file);
  form.append("scope", params.scope ?? "global");
  form.append("category", params.category ?? "prop");
  if (params.projectId) {
    form.append("project_id", params.projectId);
  }
  if (params.label?.trim()) {
    form.append("label", params.label.trim());
  }
  const response = await fetch(`${API_BASE}/stage/assets/media`, {
    method: "POST",
    body: form,
  });
  if (!response.ok) {
    throw new Error(await readErrorMessage(response, "舞台素材上传失败"));
  }
  return (await response.json()) as StageMediaAsset;
}

export async function deleteStageAsset(
  kind: "live2d" | "sprite" | "media",
  assetId: string,
  projectId?: string | null,
): Promise<StageAssetDeleteResponse> {
  const query = projectId ? `?project_id=${encodeURIComponent(projectId)}` : "";
  const response = await fetch(
    `${API_BASE}/stage/assets/${encodeURIComponent(kind)}/${encodeURIComponent(assetId)}${query}`,
    { method: "DELETE" },
  );
  if (!response.ok) {
    throw new Error(await readErrorMessage(response, "舞台资产删除失败"));
  }
  return (await response.json()) as StageAssetDeleteResponse;
}

export async function fetchStagePresets(): Promise<StagePreset[]> {
  const response = await fetch(`${API_BASE}/stage/presets`);
  if (!response.ok) {
    throw new Error(await readErrorMessage(response, "舞台模板列表读取失败"));
  }
  const data = (await response.json()) as StagePresetListResponse;
  return data.presets ?? [];
}

export async function createStagePreset(payload: StagePresetCreateRequest): Promise<StagePreset> {
  const response = await fetch(`${API_BASE}/stage/presets`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    throw new Error(await readErrorMessage(response, "保存舞台模板失败"));
  }
  return (await response.json()) as StagePreset;
}

export async function deleteStagePreset(presetId: string): Promise<StagePresetDeleteResponse> {
  const response = await fetch(`${API_BASE}/stage/presets/${encodeURIComponent(presetId)}`, {
    method: "DELETE",
  });
  if (!response.ok) {
    throw new Error(await readErrorMessage(response, "删除舞台模板失败"));
  }
  return (await response.json()) as StagePresetDeleteResponse;
}

export async function autoDirectStage(
  projectId: string,
  payload: Partial<StageAutoDirectRequest> = {},
): Promise<StageAutoDirectResponse> {
  const response = await fetch(
    `${API_BASE}/projects/${encodeURIComponent(projectId)}/stage/auto-direct`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        replace_cues: payload.replace_cues ?? true,
        update_actions: payload.update_actions ?? true,
        min_camera_hold_sec: payload.min_camera_hold_sec ?? 3.0,
        style_hint: payload.style_hint ?? "",
      }),
    },
  );
  if (!response.ok) {
    throw new Error(await readErrorMessage(response, "AI 导演舞台排演失败"));
  }
  return (await response.json()) as StageAutoDirectResponse;
}
