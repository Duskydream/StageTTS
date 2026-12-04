import * as PIXI from "pixi.js";
import { buildVisemeTrack } from "../../lib/visemes";
import type { ActorLayer, AvatarConfig, StageLayer } from "../../types/script";
import type { AvatarActionCue } from "../../types/stage";
import { projectLayerToScreen } from "../cameraMath";
import {
  type StageNode,
  type StageNodeDiagnostics,
  type StageNodeRuntimeContext,
  clamp,
  deterministicBlink,
  hashString,
  lerpTrack,
  resolveLayerTransform,
  resolveLayerVisible,
} from "../types";
import { StudioFallbackAvatar, drawActorShadow, resolveActorAvatar } from "./actorUtils";

const CORE_SCRIPT = "/live2d/live2dcubismcore.min.js";

type Live2DModule = typeof import("pixi-live2d-display-lipsyncpatch/cubism4");

interface CubismCoreModel {
  _parameterIds?: string[];
  setParameterValueById: (id: string, value: number, weight?: number) => void;
  getParameterValueById?: (id: string) => number;
  getParameterIndex?: (id: string) => number;
  getParameterMinimumValue?: (index: number) => number;
  getParameterMaximumValue?: (index: number) => number;
}

interface Live2DModelInstance extends PIXI.DisplayObject {
  anchor: { set: (x: number, y?: number) => void };
  width: number;
  height: number;
  autoUpdate?: boolean;
  update?: (dtMs: number) => void;
  expression?: (name?: string) => void;
  motion?: (group: string, index?: number) => void;
  destroy: (options?: boolean | PIXI.IDestroyOptions) => void;
  internalModel?: {
    coreModel?: CubismCoreModel;
    eyeBlink?: unknown;
    _eyeBlink?: unknown;
    settings?: { groups?: Array<{ Name?: string; Ids?: string[] }> };
    motionManager?: {
      stopAllMotions?: () => void;
      groups?: Record<string, unknown>;
      definitions?: Record<string, unknown[]>;
      update?: (...args: unknown[]) => boolean;
      __originalUpdate?: (...args: unknown[]) => boolean;
    };
    expressionManager?: {
      definitions?: Array<{ Name?: string }>;
      resetExpression?: () => void;
    };
    on?: (event: string, cb: () => void) => void;
    off?: (event: string, cb: () => void) => void;
  };
  __stageBeforeUpdate?: () => void;
}

let coreScriptLoader: Promise<boolean> | null = null;
let live2dModuleLoader: Promise<Live2DModule | null> | null = null;

function loadCoreScript(): Promise<boolean> {
  if (coreScriptLoader) {
    return coreScriptLoader;
  }
  coreScriptLoader = new Promise<boolean>((resolve) => {
    if ((window as unknown as { Live2DCubismCore?: unknown }).Live2DCubismCore) {
      resolve(true);
      return;
    }
    const script = document.createElement("script");
    script.src = CORE_SCRIPT;
    script.async = false;
    script.onload = () =>
      resolve(Boolean((window as unknown as { Live2DCubismCore?: unknown }).Live2DCubismCore));
    script.onerror = () => resolve(false);
    document.head.appendChild(script);
  });
  return coreScriptLoader;
}

export async function loadLive2DModule(): Promise<Live2DModule | null> {
  if (!live2dModuleLoader) {
    live2dModuleLoader = (async () => {
      const coreReady = await loadCoreScript();
      if (!coreReady) {
        return null;
      }
      try {
        (window as unknown as { PIXI?: typeof PIXI }).PIXI = PIXI;
        return await import("pixi-live2d-display-lipsyncpatch/cubism4");
      } catch (err) {
        console.error("[stage] live2d module import failed", err);
        return null;
      }
    })();
  }
  return live2dModuleLoader;
}

const PARAM_ALIASES: Record<string, string[]> = {
  ParamArmLA: ["ParamArmL", "PARAM_ARM_L_A", "PARAM_ARM_L"],
  ParamArmRA: ["ParamArmR", "PARAM_ARM_R_A", "PARAM_ARM_R"],
  ParamHandL: ["PARAM_HAND_L", "ParamHandL_A"],
  ParamHandR: ["PARAM_HAND_R", "ParamHandR_A"],
  ParamEyeLOpen: ["PARAM_EYE_L_OPEN"],
  ParamEyeROpen: ["PARAM_EYE_R_OPEN"],
  ParamBrowLY: ["PARAM_BROW_L_Y"],
  ParamBrowRY: ["PARAM_BROW_R_Y"],
  ParamMouthOpenY: ["PARAM_MOUTH_OPEN_Y"],
  ParamMouthForm: ["PARAM_MOUTH_FORM"],
  ParamBodyAngleX: ["PARAM_BODY_ANGLE_X"],
  ParamBodyAngleZ: ["PARAM_BODY_ANGLE_Z"],
  ParamBreath: ["PARAM_BREATH"],
};

const ACTION_MOTION_CANDIDATES: Record<string, string[]> = {
  wave: ["Tap", "Flick", "Idle"],
  point: ["Tap", "Flick"],
  nod: ["Flick", "Tap"],
  shake_head: ["Flick"],
  laugh: ["Tap", "Idle"],
  cry: ["Flick", "Idle"],
  angry: ["Tap", "Flick"],
  sigh: ["Flick"],
  bow: ["Flick", "Tap"],
  tilt_left: ["Flick"],
  tilt_right: ["Flick"],
  look_left: ["Flick"],
  look_right: ["Flick"],
  surprised: ["Flick", "Tap"],
  think: ["Idle"],
  clap: ["Tap"],
  stretch: ["Idle", "Flick"],
  step_back: ["Flick"],
  turn_left: ["Flick"],
  turn_right: ["Flick"],
  breath: ["Idle"],
  idle: ["Idle"],
};

const EMOTION_EXPRESSION_CANDIDATES: Record<string, string[]> = {
  happy: ["Happy", "Smile", "f01", "Normal"],
  angry: ["Angry"],
  sad: ["Sad"],
  whisper: ["Normal"],
  neutral: ["Normal"],
};

function normalizeParamId(id: string): string {
  return id.replace(/_/g, "").toUpperCase();
}

function buildParamResolver(ids: string[]): (canonical: string) => string | null {
  const index = new Map<string, string>();
  for (const id of ids) {
    index.set(normalizeParamId(id), id);
  }
  return (canonical: string) => {
    const direct = index.get(normalizeParamId(canonical));
    if (direct) return direct;
    for (const alias of PARAM_ALIASES[canonical] ?? []) {
      const hit = index.get(normalizeParamId(alias));
      if (hit) return hit;
    }
    const wanted = normalizeParamId(canonical);
    for (const [key, id] of index) {
      if (key.startsWith(wanted)) return id;
    }
    const short = wanted.replace(/A$/, "");
    if (short !== wanted) {
      for (const [key, id] of index) {
        if (key.startsWith(short)) return id;
      }
    }
    return null;
  };
}

function pickCandidate(candidates: string[] | undefined, available: string[]): string | null {
  if (!candidates?.length || !available.length) return null;
  const lower = available.map((item) => item.toLowerCase());
  for (const candidate of candidates) {
    const idx = lower.indexOf(candidate.toLowerCase());
    if (idx >= 0) return available[idx];
  }
  return null;
}

function scaleToParameterRange(core: CubismCoreModel, id: string, value: number): number {
  let min: number | null = null;
  let max: number | null = null;
  try {
    const idx = core.getParameterIndex?.(id) ?? -1;
    if (idx >= 0) {
      const rawMin = core.getParameterMinimumValue?.(idx);
      const rawMax = core.getParameterMaximumValue?.(idx);
      if (typeof rawMin === "number" && Number.isFinite(rawMin)) min = rawMin;
      if (typeof rawMax === "number" && Number.isFinite(rawMax)) max = rawMax;
    }
  } catch {
    /* 使用启发式范围 */
  }
  if (min === null || max === null) {
    const upper = id.toUpperCase();
    if (upper.includes("ANGLE")) {
      min = -30;
      max = 30;
    } else if (upper.includes("BODY")) {
      min = -10;
      max = 10;
    } else {
      min = -1;
      max = 1;
    }
  }
  return value >= 0 ? value * max : value * Math.abs(min);
}

/**
 * 常驻多实例 Live2D 演员节点：
 * 按 layer.id + model_url 持久化 Live2DModel 实例，说话人切换时零销毁重载，
 * 支持确定性眨眼、中文音素口型、21 种动作曲线、聚焦放大与倾听压暗。
 */
export class Live2DActorNode implements StageNode {
  readonly layerId: string;
  readonly layerType = "actor" as const;
  readonly container = new PIXI.Container();

  private shadowGraphics = new PIXI.Graphics();
  private modelHolder = new PIXI.Container();
  private fallback = new StudioFallbackAvatar();
  private dimFilter = new PIXI.ColorMatrixFilter();

  private model: Live2DModelInstance | null = null;
  private modelNaturalW = 1;
  private modelNaturalH = 1;
  private loadedModelUrl = "";
  private loadingModelUrl = "";
  private loadPromise: Promise<void> | null = null;
  private loadGeneration = 0;
  private destroyed = false;

  private resolveParam: (canonical: string) => string | null = () => null;
  private lipSyncIds: string[] = [];
  private expressions: string[] = [];
  private motionGroups: string[] = [];
  private lastCueKey = "";
  private visemeCacheKey = "";
  private visemeTrack: Array<{ open: number; form: number }> | null = null;
  private mouthSmoothed = 0;
  private speakBlend = 0;
  private seed: number;

  private pendingFrame: {
    timeSec: number;
    speaking: boolean;
    cue: AvatarActionCue | null;
    mouth: number;
    avatar: AvatarConfig | null;
    forceAction: StageNodeRuntimeContext["forceAction"];
    mouthTest: boolean;
    isExportMode: boolean;
  } | null = null;

  private status = "占位形象";
  private detail = "";
  private currentSpeaker: string;

  constructor(layer: ActorLayer) {
    this.layerId = layer.id;
    this.currentSpeaker = layer.speaker;
    this.seed = hashString(layer.id);
    this.container.addChild(this.shadowGraphics, this.modelHolder, this.fallback.container);
    this.fallback.container.visible = true;
  }

  syncConfig(rawLayer: StageLayer, ctx: StageNodeRuntimeContext): void {
    const layer = rawLayer as ActorLayer;
    this.currentSpeaker = layer.speaker;
    const avatar = resolveActorAvatar(layer, ctx.script);
    const wantedUrl = avatar?.type === "live2d" ? (avatar.model_url || "").trim() : "";

    if (!wantedUrl) {
      if (this.model || this.loadedModelUrl) {
        this.disposeModel();
      }
      this.loadedModelUrl = "";
      this.loadingModelUrl = "";
      this.fallback.container.visible = true;
      this.status = "未绑定模型";
      this.detail = "";
      return;
    }

    if (wantedUrl !== this.loadedModelUrl && wantedUrl !== this.loadingModelUrl) {
      this.loadPromise = this.loadModel(wantedUrl);
    }
  }

  async waitReady(): Promise<void> {
    if (this.loadPromise) {
      await this.loadPromise.catch(() => undefined);
    }
  }

  private async loadModel(url: string): Promise<void> {
    this.loadingModelUrl = url;
    const gen = ++this.loadGeneration;
    this.status = "加载中";
    this.detail = url;

    try {
      const live2d = await loadLive2DModule();
      if (this.destroyed || gen !== this.loadGeneration) {
        return;
      }
      if (!live2d?.Live2DModel) {
        this.status = "运行时未就绪";
        this.detail = "检查 /live2d/live2dcubismcore.min.js";
        this.loadingModelUrl = "";
        return;
      }

      const rawModel = (await live2d.Live2DModel.from(url, {
        autoInteract: false,
      })) as unknown as Live2DModelInstance;
      if (this.destroyed || gen !== this.loadGeneration) {
        try {
          rawModel.destroy();
        } catch {
          /* 忽略 */
        }
        return;
      }

      this.disposeModel();
      rawModel.anchor.set(0.5, 0.5);
      rawModel.autoUpdate = false;
      this.modelNaturalW = Math.max(1, rawModel.width);
      this.modelNaturalH = Math.max(1, rawModel.height);

      // 关闭模型默认循环动作与原生眨眼，由 StageEngine 统一确定性驱动
      try {
        const manager = rawModel.internalModel?.motionManager;
        manager?.stopAllMotions?.();
        if (manager?.groups) {
          for (const key of Object.keys(manager.groups)) {
            delete manager.groups[key];
          }
        }
      } catch {
        /* 忽略 */
      }
      try {
        if (rawModel.internalModel) {
          rawModel.internalModel.eyeBlink = undefined;
          rawModel.internalModel._eyeBlink = undefined;
        }
      } catch {
        /* 忽略 */
      }

      const beforeUpdate = () => this.applyPendingParameters();
      rawModel.internalModel?.on?.("beforeModelUpdate", beforeUpdate);
      rawModel.__stageBeforeUpdate = beforeUpdate;

      const core = rawModel.internalModel?.coreModel;
      const paramIds: string[] = core?._parameterIds ? Array.from(core._parameterIds) : [];
      this.resolveParam = buildParamResolver(paramIds);

      try {
        const groups = rawModel.internalModel?.settings?.groups ?? [];
        const lip = groups.find((g) => g?.Name === "LipSync");
        this.lipSyncIds = Array.isArray(lip?.Ids) ? lip.Ids.filter(Boolean) : [];
      } catch {
        this.lipSyncIds = [];
      }

      try {
        this.motionGroups = Object.keys(rawModel.internalModel?.motionManager?.definitions ?? {});
        this.expressions = (rawModel.internalModel?.expressionManager?.definitions ?? [])
          .map((item) => item?.Name ?? "")
          .filter(Boolean);
      } catch {
        this.motionGroups = [];
        this.expressions = [];
      }

      this.model = rawModel;
      this.loadedModelUrl = url;
      this.loadingModelUrl = "";
      this.modelHolder.addChild(rawModel);
      this.fallback.container.visible = false;
      this.status = "Live2D 已加载";
      this.detail = `参数 ${paramIds.length}｜${Math.round(this.modelNaturalW)}×${Math.round(this.modelNaturalH)}`;
    } catch (err) {
      if (this.destroyed || gen !== this.loadGeneration) {
        return;
      }
      this.loadingModelUrl = "";
      this.status = "加载失败";
      this.detail = err instanceof Error ? err.message : "Live2D 加载异常";
      this.fallback.container.visible = true;
    }
  }

  private disposeModel(): void {
    const prev = this.model;
    this.model = null;
    if (!prev) return;
    try {
      if (prev.__stageBeforeUpdate) {
        prev.internalModel?.off?.("beforeModelUpdate", prev.__stageBeforeUpdate);
      }
    } catch {
      /* 忽略 */
    }
    try {
      this.modelHolder.removeChild(prev);
    } catch {
      /* 忽略 */
    }
    try {
      prev.destroy();
    } catch {
      /* 忽略 */
    }
  }

  triggerExpression(name: string): void {
    try {
      this.model?.expression?.(name);
    } catch {
      /* 忽略 */
    }
  }

  triggerMotion(group: string): void {
    try {
      this.model?.motion?.(group, 0);
    } catch {
      /* 忽略 */
    }
  }

  update(rawLayer: StageLayer, ctx: StageNodeRuntimeContext): void {
    const layer = rawLayer as ActorLayer;
    const patch = ctx.layerPatches.get(layer.id);
    const visible = resolveLayerVisible(layer, patch);
    const speaking = ctx.isWithinActiveCue && ctx.activeSpeaker === layer.speaker;

    if (!visible || (layer.enter_mode === "on_speak" && !speaking)) {
      this.container.visible = false;
      return;
    }
    this.container.visible = true;

    this.syncConfig(layer, ctx);

    const transform = resolveLayerTransform(layer.transform, patch);
    this.container.alpha = transform.opacity;

    // 更新说话高亮/放大平滑系数（导出模式用确定性瞬时/短步进过渡）
    const targetSpeak = speaking ? 1 : 0;
    const lerpRate = ctx.isExportMode ? 0.45 : clamp(ctx.deltaMs / 160, 0.08, 0.45);
    this.speakBlend += (targetSpeak - this.speakBlend) * lerpRate;

    const projected = projectLayerToScreen(
      transform,
      ctx.camera,
      ctx.canvasWidth,
      ctx.canvasHeight,
      false,
    );

    const boost = 1 + (layer.speaking_scale_boost - 1) * this.speakBlend;
    const breathScale = layer.idle_breath ? 1 + Math.sin(ctx.timeSec * 1.4 + this.seed) * 0.006 : 1;
    const finalScaleMult = transform.scale * projected.scaleMultiplier * boost * breathScale;

    this.container.position.set(projected.screenX, projected.screenY);
    this.container.rotation = (transform.rotation * Math.PI) / 180;

    // 供追光灯与自动跟随名牌读取角色实时屏幕锚点
    ctx.actorAnchors.set(layer.speaker, {
      layerId: layer.id,
      speaker: layer.speaker,
      screenX: projected.screenX,
      screenY: projected.screenY,
      normX: projected.screenX / Math.max(1, ctx.canvasWidth),
      normY: projected.screenY / Math.max(1, ctx.canvasHeight),
      speaking,
    });

    // 脚底/底部投影
    this.shadowGraphics.visible = layer.show_shadow;
    if (layer.show_shadow) {
      const shadowRx = ctx.canvasWidth * 0.11 * transform.scale * projected.scaleMultiplier;
      const shadowRy = shadowRx * 0.18;
      this.shadowGraphics.position.set(
        0,
        ctx.canvasHeight * 0.34 * transform.scale * projected.scaleMultiplier,
      );
      drawActorShadow(this.shadowGraphics, shadowRx, shadowRy);
    }

    // 非说话角色柔和压暗（多角色同台焦点层次）
    const brightness = 1 - (1 - layer.idle_dim) * (1 - this.speakBlend);
    if (brightness < 0.99) {
      this.dimFilter.reset();
      this.dimFilter.brightness(brightness, false);
      this.modelHolder.filters = [this.dimFilter];
      this.fallback.container.filters = [this.dimFilter];
    } else {
      this.modelHolder.filters = null;
      this.fallback.container.filters = null;
    }

    const actorCue = speaking ? ctx.activeCue : null;
    const rawMouth = ctx.mouthTest
      ? 0.5 + 0.5 * Math.sin(ctx.timeSec * 11)
      : speaking
        ? ctx.activeMouth
        : 0;
    const smoothing = ctx.isExportMode ? 0.6 : rawMouth > this.mouthSmoothed ? 0.55 : 0.24;
    this.mouthSmoothed += (rawMouth - this.mouthSmoothed) * smoothing;

    // 同步停用/启用模型自带动作
    const manager = this.model?.internalModel?.motionManager;
    if (manager) {
      if (ctx.motionsOff && !manager.__originalUpdate && manager.update) {
        manager.__originalUpdate = manager.update;
        manager.update = () => false;
      } else if (!ctx.motionsOff && manager.__originalUpdate) {
        manager.update = manager.__originalUpdate;
        manager.__originalUpdate = undefined;
      }
    }

    // 构建当前说话句的音素口型轨道
    if (actorCue?.mouth?.length) {
      const seg = ctx.script.segments.find((s) => s.id === actorCue.segment_id);
      const text = seg?.target_text ?? "";
      const key = `${String(actorCue.segment_id)}:${text.length}`;
      if (key !== this.visemeCacheKey) {
        this.visemeCacheKey = key;
        this.visemeTrack = text
          ? buildVisemeTrack(text, actorCue.mouth, actorCue.mouth_fps || 25)
          : null;
      }
    } else {
      this.visemeTrack = null;
      this.visemeCacheKey = "";
    }

    const avatar = resolveActorAvatar(layer, ctx.script);
    this.pendingFrame = {
      timeSec: ctx.timeSec,
      speaking,
      cue: actorCue,
      mouth: this.mouthSmoothed,
      avatar,
      forceAction: ctx.forceAction,
      mouthTest: ctx.mouthTest,
      isExportMode: ctx.isExportMode,
    };

    if (this.model) {
      // 按画布高度归一化适配 Live2D 模型尺寸
      const targetHeight = ctx.canvasHeight * 0.92;
      const baseScale = targetHeight / Math.max(1, this.modelNaturalH);
      const sx = baseScale * finalScaleMult * (transform.flip_x ? -1 : 1);
      const sy = baseScale * finalScaleMult;
      this.model.scale.set(sx, sy);

      // 句切换时触发一次模型自带表情/动作组
      if (actorCue) {
        const cueKey = `${String(actorCue.segment_id)}:${actorCue.action}:${actorCue.emotion}`;
        if (cueKey !== this.lastCueKey) {
          this.lastCueKey = cueKey;
          const customExp = avatar?.expression_overrides?.[actorCue.emotion];
          const expName =
            customExp ||
            pickCandidate(EMOTION_EXPRESSION_CANDIDATES[actorCue.emotion], this.expressions);
          try {
            if (expName) {
              this.model.expression?.(expName);
            } else {
              this.model.internalModel?.expressionManager?.resetExpression?.();
            }
          } catch {
            /* 忽略 */
          }
          const customMotion = actorCue.action
            ? avatar?.motion_overrides?.[actorCue.action]
            : undefined;
          const motionGroup =
            customMotion ||
            pickCandidate(ACTION_MOTION_CANDIDATES[actorCue.action ?? ""], this.motionGroups);
          if (motionGroup && !ctx.motionsOff) {
            try {
              this.model.motion?.(motionGroup, 0);
            } catch {
              /* 忽略 */
            }
          }
        }
      }

      this.applyPendingParameters();
      try {
        this.model.update?.(Math.max(1, Math.min(100, ctx.deltaMs)));
      } catch {
        /* 避免单帧更新异常中断整个舞台 */
      }
    } else {
      // 矢量占位形象同步动画
      const fallbackScale = (ctx.canvasHeight / 1080) * 1.15 * finalScaleMult;
      this.fallback.container.scale.set(fallbackScale * (transform.flip_x ? -1 : 1), fallbackScale);
      const character = ctx.script.characters[layer.speaker];
      this.fallback.update({
        displayName: character?.display_name ?? layer.name,
        accentHex: character?.color ?? "#a3a3a3",
        speaking,
        mouth: this.mouthSmoothed,
        blink: deterministicBlink(ctx.timeSec, this.seed),
        emotion: actorCue?.emotion ?? "neutral",
        statusHint: this.loadingModelUrl ? "加载 Live2D 中…" : undefined,
      });
    }
  }

  private applyPendingParameters(): void {
    const model = this.model;
    const core = model?.internalModel?.coreModel;
    const state = this.pendingFrame;
    if (!core || !state) {
      return;
    }

    const forced = state.forceAction;
    const forcedApplies = Boolean(
      forced &&
        (!forced.speaker || forced.speaker === this.currentSpeaker) &&
        state.timeSec >= forced.startedAtSec &&
        state.timeSec - forced.startedAtSec <= forced.duration,
    );

    if (forced && forcedApplies) {
      const progress = clamp(
        (state.timeSec - forced.startedAtSec) / Math.max(0.05, forced.duration),
        0,
        1,
      );
      for (const [name, track] of Object.entries(forced.params)) {
        const resolved = this.resolveParam(name);
        if (resolved) {
          try {
            core.setParameterValueById(
              resolved,
              scaleToParameterRange(core, resolved, lerpTrack(track, progress)),
              1,
            );
          } catch {
            /* 忽略 */
          }
        }
      }
    }

    const cue = forcedApplies ? null : state.cue;
    if (cue) {
      for (const [name, value] of Object.entries(cue.params)) {
        const resolved = this.resolveParam(name);
        if (resolved) {
          try {
            core.setParameterValueById(resolved, scaleToParameterRange(core, resolved, value), 1);
          } catch {
            /* 忽略 */
          }
        }
      }
      const progress = cue.action_duration
        ? clamp((state.timeSec - cue.start) / cue.action_duration, 0, 1)
        : 1;
      for (const [name, track] of Object.entries(cue.action_params)) {
        const resolved = this.resolveParam(name);
        if (resolved) {
          try {
            core.setParameterValueById(
              resolved,
              scaleToParameterRange(core, resolved, lerpTrack(track, progress)),
              1,
            );
          } catch {
            /* 忽略 */
          }
        }
      }
    } else if (!forcedApplies) {
      // 非发言角色保持柔和待机微动，避免僵硬定格
      const breathParam = this.resolveParam("ParamBreath");
      if (breathParam) {
        try {
          core.setParameterValueById(
            breathParam,
            0.5 + 0.5 * Math.sin(state.timeSec * 1.4 + this.seed),
            1,
          );
        } catch {
          /* 忽略 */
        }
      }
      const angleX = this.resolveParam("ParamAngleX");
      if (angleX) {
        try {
          core.setParameterValueById(
            angleX,
            scaleToParameterRange(core, angleX, Math.sin(state.timeSec * 0.5 + this.seed) * 0.06),
            1,
          );
        } catch {
          /* 忽略 */
        }
      }
    }

    // 确定性眨眼（动作显式控制眼睛时让位）
    const actionControlsEyes = Boolean(cue && "ParamEyeLOpen" in cue.action_params);
    const emotionEyeOpen = cue ? Number(cue.params.ParamEyeLOpen ?? 1) : 1;
    if (!actionControlsEyes) {
      const blinkVal = deterministicBlink(state.timeSec, this.seed);
      const openness = clamp(emotionEyeOpen * (1 - blinkVal), 0, 1);
      const openL = this.resolveParam("ParamEyeLOpen");
      const openR = this.resolveParam("ParamEyeROpen");
      try {
        if (openL) core.setParameterValueById(openL, openness, 1);
        if (openR) core.setParameterValueById(openR, openness, 1);
      } catch {
        /* 忽略 */
      }
    }

    // 口型与中文音素张合度
    const visemeFrame =
      this.visemeTrack && cue
        ? this.visemeTrack[
            clamp(
              Math.floor((state.timeSec - cue.start) * (cue.mouth_fps || 25)),
              0,
              this.visemeTrack.length - 1,
            )
          ]
        : null;

    const mouthVal = state.mouth;
    try {
      if (this.lipSyncIds.length > 0) {
        for (const id of this.lipSyncIds) {
          const idx = core.getParameterIndex?.(id) ?? -1;
          const maxVal = idx >= 0 ? (core.getParameterMaximumValue?.(idx) ?? 1) : 1;
          core.setParameterValueById(id, mouthVal * maxVal, 1);
        }
      } else {
        const mouthId = this.resolveParam("ParamMouthOpenY");
        if (mouthId) {
          core.setParameterValueById(mouthId, mouthVal * (visemeFrame ? visemeFrame.open : 1), 1);
        }
      }
    } catch {
      /* 忽略 */
    }

    const actionProvidesForm = Boolean(
      (cue && ("ParamMouthForm" in cue.action_params || "ParamMouthForm" in cue.params)) ||
        (forcedApplies && forced && "ParamMouthForm" in forced.params),
    );
    if (!actionProvidesForm) {
      const formId = this.resolveParam("ParamMouthForm");
      if (formId) {
        try {
          core.setParameterValueById(
            formId,
            visemeFrame ? visemeFrame.form : 0.15 + mouthVal * 0.35,
            1,
          );
        } catch {
          /* 忽略 */
        }
      }
    }
  }

  getDiagnostics(): StageNodeDiagnostics {
    return {
      layerId: this.layerId,
      layerType: this.layerType,
      status: this.status,
      detail: this.detail,
      expressions: this.expressions,
      motionGroups: this.motionGroups,
      speaker: this.currentSpeaker,
      avatarType: "live2d",
    };
  }

  destroy(): void {
    this.destroyed = true;
    this.disposeModel();
    this.fallback.destroy();
    this.container.destroy({ children: true });
  }
}
