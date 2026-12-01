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
  cues: AvatarActionCue[];
}

export async function fetchAvatarCatalog(): Promise<AvatarCatalog> {
  const response = await fetch(`${API_BASE}/avatar/catalog`);
  if (!response.ok) {
    throw new Error(`模型列表读取失败（${response.status}）`);
  }
  return (await response.json()) as AvatarCatalog;
}

export async function fetchAvatarCues(
  projectId: string,
  includeMouth = true,
): Promise<AvatarCuesResponse> {
  const params = new URLSearchParams({ include_mouth: String(includeMouth) });
  const response = await fetch(
    `${API_BASE}/projects/${encodeURIComponent(projectId)}/avatar/cues?${params}`,
  );
  if (!response.ok) {
    throw new Error(`模型列表读取失败（${response.status}）`);
  }
  return (await response.json()) as AvatarCuesResponse;
}

export interface AvatarModelEntry {
  id: string;
  label: string;
  url: string;
  format: string;
  size_mb: number;
}

export async function fetchAvatarModels(): Promise<AvatarModelEntry[]> {
  const response = await fetch(`${API_BASE}/avatar/models`);
  if (!response.ok) {
    throw new Error(`模型列表读取失败（${response.status}）`);
  }
  const data = (await response.json()) as { models: AvatarModelEntry[] };
  return data.models ?? [];
}
