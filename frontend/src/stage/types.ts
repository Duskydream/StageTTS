import type * as PIXI from "pixi.js";
import type {
  ActorLayer,
  LayerTransform,
  ProjectScript,
  StageConfig,
  StageCue,
  StageLayer,
} from "../types/script";
import type { AvatarActionCue } from "../types/stage";

export type LightingMood = NonNullable<StageCue["mood"]>;

export interface ResolvedCamera {
  x: number;
  y: number;
  zoom: number;
  cameraId: string;
  label: string;
}

export interface MediaSwitchState {
  itemId: string;
  previousItemId: string | null;
  progress: number;
}

export interface ResolvedTransform {
  x: number;
  y: number;
  scale: number;
  width: number | null;
  height: number | null;
  rotation: number;
  flip_x: boolean;
  opacity: number;
  parallax: number;
}

export interface ForcedStageAction {
  actionId: string;
  params: Record<string, Array<[number, number]>>;
  duration: number;
  startedAtSec: number;
  speaker?: string | null;
}

export interface ActorRuntimeAnchor {
  layerId: string;
  speaker: string;
  screenX: number;
  screenY: number;
  normX: number;
  normY: number;
  speaking: boolean;
}

export interface StageNodeRuntimeContext {
  canvasWidth: number;
  canvasHeight: number;
  timeSec: number;
  deltaMs: number;
  isPlaying: boolean;
  isExportMode: boolean;
  script: ProjectScript;
  stage: StageConfig;
  cues: AvatarActionCue[];
  activeCue: AvatarActionCue | null;
  isWithinActiveCue: boolean;
  activeSpeaker: string | null;
  activeMouth: number;
  activeSpectrum: number[];
  camera: ResolvedCamera;
  lightingMood: LightingMood | null;
  mediaSwitches: Map<string, MediaSwitchState>;
  layerPatches: Map<string, Record<string, unknown>>;
  sourceVideoUrl: string | null;
  forceAction: ForcedStageAction | null;
  mouthTest: boolean;
  motionsOff: boolean;
  actorAnchors: Map<string, ActorRuntimeAnchor>;
}

export interface StageNodeDiagnostics {
  layerId: string;
  layerType: StageLayer["type"];
  status: string;
  detail?: string;
  expressions?: string[];
  motionGroups?: string[];
  speaker?: string;
  avatarType?: string;
}

export interface StageNode {
  readonly layerId: string;
  readonly layerType: StageLayer["type"];
  readonly container: PIXI.Container;
  syncConfig(layer: StageLayer, ctx: StageNodeRuntimeContext): void | Promise<void>;
  update(layer: StageLayer, ctx: StageNodeRuntimeContext): void | Promise<void>;
  waitReady?(): Promise<void>;
  getDiagnostics?(): StageNodeDiagnostics;
  destroy(): void;
}

export interface StageFrameSummary {
  timeSec: number;
  camera: ResolvedCamera;
  activeCue: AvatarActionCue | null;
  activeSpeaker: string | null;
  activeMouth: number;
  lightingMood: LightingMood | null;
}

export interface StageEngineDiagnostics {
  runtimeReady: boolean;
  layerCount: number;
  actorDiagnostics: StageNodeDiagnostics[];
  warnings: string[];
}

export function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function easeInOutCubic(t: number): number {
  const x = clamp(t, 0, 1);
  return x < 0.5 ? 4 * x * x * x : 1 - (-2 * x + 2) ** 3 / 2;
}

/** 确定性伪随机（0..1），确保实时预览与离线逐帧导出完全一致。 */
export function seededHash(seed: number): number {
  const s = Math.sin(seed * 12.9898 + 78.233) * 43758.5453;
  return s - Math.floor(s);
}

/**
 * 确定性眨眼脉冲（0 = 睁眼，1 = 闭眼），按时间与角色种子稳定计算。
 */
export function deterministicBlink(timeSec: number, seed: number): number {
  const cycleSec = 3.4 + (Math.abs(seed) % 17) * 0.13;
  const phaseOffset = seededHash(seed + 11.3) * cycleSec;
  const t = Math.max(0, timeSec + phaseOffset);
  const cycleIndex = Math.floor(t / cycleSec);
  const local = t - cycleIndex * cycleSec;
  const blinkAt = 0.6 + seededHash(cycleIndex * 31.7 + seed) * (cycleSec - 1.0);
  const blinkDuration = 0.14;
  const dist = Math.abs(local - blinkAt);
  if (dist >= blinkDuration * 0.5) {
    return 0;
  }
  return Math.cos((dist / (blinkDuration * 0.5)) * (Math.PI / 2));
}

export function hashString(input: string): number {
  let hash = 2166136261;
  for (let i = 0; i < input.length; i += 1) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return Math.abs(hash) % 100000;
}

export function parseHexColor(hex: string | null | undefined, fallback = 0x141414): number {
  if (!hex) {
    return fallback;
  }
  const cleaned = hex.trim().replace(/^#/, "");
  if (/^[0-9a-fA-F]{3}$/.test(cleaned)) {
    const expanded = cleaned
      .split("")
      .map((ch) => ch + ch)
      .join("");
    return Number.parseInt(expanded, 16);
  }
  if (/^[0-9a-fA-F]{6}$/.test(cleaned)) {
    return Number.parseInt(cleaned, 16);
  }
  return fallback;
}

export function resolveLayerTransform(
  transform?: LayerTransform | null,
  patch?: Record<string, unknown>,
): ResolvedTransform {
  const patchTransform =
    patch && typeof patch.transform === "object" && patch.transform !== null
      ? (patch.transform as Partial<LayerTransform>)
      : undefined;
  return {
    x: patchTransform?.x ?? transform?.x ?? 0.5,
    y: patchTransform?.y ?? transform?.y ?? 0.5,
    scale: patchTransform?.scale ?? transform?.scale ?? 1.0,
    width: patchTransform?.width ?? transform?.width ?? null,
    height: patchTransform?.height ?? transform?.height ?? null,
    rotation: patchTransform?.rotation ?? transform?.rotation ?? 0,
    flip_x: patchTransform?.flip_x ?? transform?.flip_x ?? false,
    opacity: clamp(patchTransform?.opacity ?? transform?.opacity ?? 1.0, 0, 1),
    parallax: clamp(patchTransform?.parallax ?? transform?.parallax ?? 0, 0, 1),
  };
}

export function resolveLayerVisible(layer: StageLayer, patch?: Record<string, unknown>): boolean {
  if (patch && typeof patch.visible === "boolean") {
    return patch.visible;
  }
  return layer.visible;
}

export function lerpTrack(track: Array<[number, number]>, progress: number): number {
  if (!track.length) {
    return 0;
  }
  if (progress <= track[0][0]) {
    return track[0][1];
  }
  const last = track[track.length - 1];
  if (progress >= last[0]) {
    return last[1];
  }
  for (let i = 1; i < track.length; i += 1) {
    const [t1, v1] = track[i];
    if (progress <= t1) {
      const [t0, v0] = track[i - 1];
      const span = t1 - t0 || 1;
      return v0 + (v1 - v0) * ((progress - t0) / span);
    }
  }
  return last[1];
}

export function findActorLayerForSpeaker(
  layers: StageLayer[],
  speaker: string | null,
): ActorLayer | null {
  if (!speaker) {
    return null;
  }
  for (const layer of layers) {
    if (layer.type === "actor" && layer.speaker === speaker) {
      return layer;
    }
  }
  return null;
}
