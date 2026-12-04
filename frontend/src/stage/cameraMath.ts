import type { ActorLayer, StageCameraPreset, StageConfig, StageCue } from "../types/script";
import type { AvatarActionCue } from "../types/stage";
import {
  type LightingMood,
  type MediaSwitchState,
  type ResolvedCamera,
  type ResolvedTransform,
  clamp,
  easeInOutCubic,
  lerp,
} from "./types";

export interface StageTimelineEval {
  camera: ResolvedCamera;
  lightingMood: LightingMood | null;
  mediaSwitches: Map<string, MediaSwitchState>;
  layerPatches: Map<string, Record<string, unknown>>;
}

function defaultCameraPreset(stage: StageConfig): StageCameraPreset {
  const byId = stage.cameras.find((cam) => cam.id === stage.active_camera_id);
  if (byId) {
    return byId;
  }
  if (stage.cameras.length > 0) {
    return stage.cameras[0];
  }
  return { id: "wide", label: "全景", x: 0.5, y: 0.5, zoom: 1.0 };
}

function resolveCueCamera(
  stage: StageConfig,
  cue: StageCue,
  fallback: StageCameraPreset,
): StageCameraPreset {
  if (cue.camera_override) {
    return cue.camera_override;
  }
  if (cue.camera_id) {
    const found = stage.cameras.find((cam) => cam.id === cue.camera_id);
    if (found) {
      return found;
    }
  }
  return fallback;
}

/**
 * 确定性计算给定时间点 `timeSec` 下的机位插值、自动跟焦、大屏切页、图层补丁与灯光氛围。
 */
export function evaluateStageTimeline(
  stage: StageConfig,
  timeSec: number,
  activeCue: AvatarActionCue | null,
  isWithinActiveCue: boolean,
): StageTimelineEval {
  const sortedCues = [...stage.cues].sort((a, b) => a.time - b.time);
  const baseCam = defaultCameraPreset(stage);

  let prevCam: StageCameraPreset = baseCam;
  let targetCam: StageCameraPreset = baseCam;
  let camTransitionStart = Number.NEGATIVE_INFINITY;
  let camTransitionSec = 0;
  let hasExplicitCameraCue = false;

  let lightingMood: LightingMood | null = null;
  const mediaSwitches = new Map<string, MediaSwitchState>();
  const layerPatches = new Map<string, Record<string, unknown>>();

  for (const cue of sortedCues) {
    if (cue.time > timeSec) {
      break;
    }
    if (cue.kind === "camera") {
      hasExplicitCameraCue = true;
      prevCam = targetCam;
      targetCam = resolveCueCamera(stage, cue, baseCam);
      camTransitionStart = cue.time;
      camTransitionSec = cue.transition_sec ?? stage.default_transition_sec ?? 0.45;
    } else if (cue.kind === "media_switch" && cue.layer_id && cue.media_item_id) {
      const existing = mediaSwitches.get(cue.layer_id);
      const transSec = Math.max(0.001, cue.transition_sec ?? stage.default_transition_sec ?? 0.45);
      const progress = cue.transition_sec === 0 ? 1 : clamp((timeSec - cue.time) / transSec, 0, 1);
      mediaSwitches.set(cue.layer_id, {
        itemId: cue.media_item_id,
        previousItemId: existing && existing.itemId !== cue.media_item_id ? existing.itemId : null,
        progress: easeInOutCubic(progress),
      });
    } else if (cue.kind === "layer_patch" && cue.layer_id && cue.patch) {
      const current = layerPatches.get(cue.layer_id) ?? {};
      const nextPatch: Record<string, unknown> = { ...current, ...cue.patch };
      if (
        typeof current.transform === "object" &&
        current.transform !== null &&
        typeof cue.patch.transform === "object" &&
        cue.patch.transform !== null
      ) {
        nextPatch.transform = {
          ...(current.transform as Record<string, unknown>),
          ...(cue.patch.transform as Record<string, unknown>),
        };
      }
      layerPatches.set(cue.layer_id, nextPatch);
    } else if (cue.kind === "lighting_mood" && cue.mood) {
      lightingMood = cue.mood;
    }
  }

  let camX = targetCam.x;
  let camY = targetCam.y;
  let camZoom = targetCam.zoom;

  if (camTransitionSec > 0 && timeSec - camTransitionStart < camTransitionSec) {
    const rawT = clamp((timeSec - camTransitionStart) / camTransitionSec, 0, 1);
    const eased = easeInOutCubic(rawT);
    camX = lerp(prevCam.x, targetCam.x, eased);
    camY = lerp(prevCam.y, targetCam.y, eased);
    camZoom = lerp(prevCam.zoom, targetCam.zoom, eased);
  }

  // 自动跟焦说话人（仅当未锁定到显式特写机位，且存在当前发言角色图层时生效）
  const cameraAtWide = !hasExplicitCameraCue || targetCam.id === "wide";
  if (stage.auto_focus_speaker && cameraAtWide && activeCue && isWithinActiveCue) {
    const actorLayer = stage.layers.find(
      (layer): layer is ActorLayer =>
        layer.type === "actor" && layer.speaker === activeCue.speaker && layer.visible,
    );
    if (actorLayer) {
      const actorX = actorLayer.transform?.x ?? 0.5;
      const actorY = clamp((actorLayer.transform?.y ?? 0.55) - 0.06, 0.25, 0.72);
      const focusZoom = clamp(stage.auto_focus_zoom ?? 1.18, 1.0, 2.0);
      const transSec = Math.max(0.12, stage.default_transition_sec ?? 0.45);
      const elapsed = Math.max(0, timeSec - activeCue.start);
      const blend = easeInOutCubic(clamp(elapsed / transSec, 0, 1));
      const targetFocusX = lerp(0.5, actorX, 0.75);
      const targetFocusY = lerp(0.5, actorY, 0.55);
      camX = lerp(camX, targetFocusX, blend);
      camY = lerp(camY, targetFocusY, blend);
      camZoom = lerp(camZoom, focusZoom, blend);
    }
  }

  return {
    camera: {
      x: clamp(camX, 0.05, 0.95),
      y: clamp(camY, 0.05, 0.95),
      zoom: clamp(camZoom, 0.5, 3.0),
      cameraId: targetCam.id,
      label: targetCam.label,
    },
    lightingMood,
    mediaSwitches,
    layerPatches,
  };
}

/**
 * 将场景图层归一化坐标 (x, y) 经 2.5D 相机与视差系数投影为逻辑画布像素坐标。
 */
export function projectLayerToScreen(
  transform: ResolvedTransform,
  camera: ResolvedCamera,
  canvasWidth: number,
  canvasHeight: number,
  isBackdrop = false,
): { screenX: number; screenY: number; scaleMultiplier: number } {
  if (isBackdrop) {
    const p = clamp(transform.parallax, 0, 1);
    const zoom = 1 + (camera.zoom - 1) * (0.25 + 0.75 * p);
    const dx = (0.5 - camera.x) * canvasWidth * p * zoom;
    const dy = (0.5 - camera.y) * canvasHeight * p * zoom;
    // 背景略微超扫，确保视差平移不露出黑边
    const overscan = p > 0 ? 1 + p * 0.14 : 1;
    return {
      screenX: canvasWidth * 0.5 + dx,
      screenY: canvasHeight * 0.5 + dy,
      scaleMultiplier: Math.max(1, zoom) * overscan,
    };
  }

  // 参考景深平面在 parallax=0.18，确保演员与大屏的机位预设对准精准，同时前景道具产生更强视差
  const depthFactor = clamp(1 + (transform.parallax - 0.18) * 0.85, 0.65, 1.38);
  const effectiveZoom = 1 + (camera.zoom - 1) * depthFactor;
  const screenX = canvasWidth * 0.5 + (transform.x - camera.x) * canvasWidth * effectiveZoom;
  const screenY = canvasHeight * 0.5 + (transform.y - camera.y) * canvasHeight * effectiveZoom;
  return {
    screenX,
    screenY,
    scaleMultiplier: effectiveZoom,
  };
}
