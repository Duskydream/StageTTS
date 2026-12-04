import * as PIXI from "pixi.js";
import type {
  ActorLayer,
  BackdropLayer,
  HudLayer,
  LightingLayer,
  MediaScreenLayer,
  ProjectScript,
  PropLayer,
  StageConfig,
  StageLayer,
} from "../types/script";
import type { AvatarActionCue } from "../types/stage";
import { evaluateStageTimeline, projectLayerToScreen } from "./cameraMath";
import { BackdropNode } from "./nodes/BackdropNode";
import { HudCanvasNode } from "./nodes/HudCanvasNode";
import { LightingNode } from "./nodes/LightingNode";
import { Live2DActorNode, loadLive2DModule } from "./nodes/Live2DActorNode";
import { MediaScreenNode } from "./nodes/MediaScreenNode";
import { PropNode } from "./nodes/PropNode";
import { Sprite2DActorNode } from "./nodes/Sprite2DActorNode";
import { resolveActorAvatarType } from "./nodes/actorUtils";
import {
  type ActorRuntimeAnchor,
  type ForcedStageAction,
  type StageEngineDiagnostics,
  type StageFrameSummary,
  type StageNode,
  type StageNodeDiagnostics,
  type StageNodeRuntimeContext,
  clamp,
  resolveLayerTransform,
} from "./types";

const SPECTRUM_BANDS = 16;

function findCueAtTime(
  cues: AvatarActionCue[],
  timeSec: number,
): { cue: AvatarActionCue | null; isWithin: boolean } {
  if (!cues.length) {
    return { cue: null, isWithin: false };
  }
  const exact = cues.find((item) => timeSec >= item.start && timeSec <= item.end);
  if (exact) {
    return { cue: exact, isWithin: true };
  }
  let previous: AvatarActionCue | null = null;
  for (const item of cues) {
    if (item.start <= timeSec) {
      previous = item;
    } else {
      break;
    }
  }
  return { cue: previous ?? cues[0], isWithin: false };
}

function sampleMouthAt(cue: AvatarActionCue | null, timeSec: number, isWithin: boolean): number {
  if (!cue || !isWithin || !cue.mouth?.length || !cue.mouth_fps) {
    return 0;
  }
  const index = Math.floor((timeSec - cue.start) * cue.mouth_fps);
  if (index < 0 || index >= cue.mouth.length) {
    return 0;
  }
  return cue.mouth[index] ?? 0;
}

function sampleSpectrumAt(
  cue: AvatarActionCue | null,
  timeSec: number,
  isWithin: boolean,
  fallbackMouth: number,
): number[] {
  if (cue && isWithin && cue.spectrum?.length && cue.spectrum_fps) {
    const index = Math.floor((timeSec - cue.start) * cue.spectrum_fps);
    if (index >= 0 && index < cue.spectrum.length) {
      return cue.spectrum[index] ?? new Array<number>(SPECTRUM_BANDS).fill(0);
    }
  }
  if (fallbackMouth > 0.02) {
    // 频谱未拉取时的确定性兜底谐波分布
    const out: number[] = [];
    for (let i = 0; i < SPECTRUM_BANDS; i += 1) {
      const centerWeight = 1 - Math.abs(i / (SPECTRUM_BANDS - 1) - 0.5) * 1.15;
      const wave = 0.65 + 0.35 * Math.sin(timeSec * 14 + i * 0.9);
      out.push(clamp(fallbackMouth * centerWeight * wave, 0, 1));
    }
    return out;
  }
  return new Array<number>(SPECTRUM_BANDS).fill(0);
}

export interface StageEngineOptions {
  width?: number;
  height?: number;
  preserveDrawingBuffer?: boolean;
  resolution?: number;
}

/**
 * 2.5D 统一 PixiJS 7 舞台合成引擎：
 * - 按 stage.layers 有序构建多图层场景树，支持 Live2D + 2D 立绘多角色常驻同台不重载；
 * - 统一驱动 2.5D 相机视差、自动跟焦、演播大屏、道具、追光粒子与全 Canvas HUD；
 * - 暴露完全确定性的 `renderAt(timeSec, deltaMs)`，实时预览与 M3 离线 MP4 导出共用同一引擎。
 */
export class StageEngine {
  private app: PIXI.Application;
  private rootContainer = new PIXI.Container();
  private nodes = new Map<string, StageNode>();
  private nodeSubtypes = new Map<string, string>();

  private stageConfig: StageConfig | null = null;
  private script: ProjectScript | null = null;
  private cues: AvatarActionCue[] = [];
  private runtimeReady = false;

  private mouthTest = false;
  private motionsOff = false;
  private forceAction: ForcedStageAction | null = null;
  private destroyed = false;

  constructor(options: StageEngineOptions = {}) {
    const width = options.width ?? 1920;
    const height = options.height ?? 1080;
    this.app = new PIXI.Application({
      width,
      height,
      backgroundColor: 0x0d0d0d,
      backgroundAlpha: 1,
      antialias: true,
      autoStart: false,
      preserveDrawingBuffer: options.preserveDrawingBuffer ?? false,
      resolution: options.resolution ?? 1,
    });
    this.app.stage.addChild(this.rootContainer);
    void loadLive2DModule().then((mod) => {
      if (!this.destroyed) {
        this.runtimeReady = Boolean(mod?.Live2DModel);
      }
    });
  }

  mount(host: HTMLElement): void {
    const view = this.app.view as HTMLCanvasElement;
    view.style.width = "100%";
    view.style.height = "100%";
    view.style.display = "block";
    host.innerHTML = "";
    host.appendChild(view);
  }

  getCanvas(): HTMLCanvasElement {
    return this.app.view as HTMLCanvasElement;
  }

  /**
   * 离屏导出前等待 Live2D 模型与图片纹理加载就绪（带超时兜底，防止单个损坏资源阻塞导出）。
   */
  async waitUntilReady(timeoutMs = 8000): Promise<void> {
    if (this.destroyed || !this.stageConfig || !this.script) {
      return;
    }
    // 先跑一次静态帧触发各节点加载配置与纹理
    await this.renderAt(0, 16.67, { isPlaying: false, isExportMode: false });

    const waiters: Array<Promise<unknown>> = [];
    for (const node of this.nodes.values()) {
      if (node.waitReady) {
        waiters.push(node.waitReady());
      }
    }
    if (waiters.length > 0) {
      await Promise.race([
        Promise.allSettled(waiters),
        new Promise<void>((resolve) => {
          window.setTimeout(resolve, timeoutMs);
        }),
      ]);
    }
    // 给予浏览器微小缓冲完成已解码图片纹理上传
    await new Promise<void>((resolve) => {
      window.setTimeout(resolve, 120);
    });
  }

  setCues(cues: AvatarActionCue[]): void {
    this.cues = cues;
  }

  setDebugOptions(opts: {
    mouthTest?: boolean;
    motionsOff?: boolean;
    forceAction?: ForcedStageAction | null;
  }): void {
    if (opts.mouthTest !== undefined) {
      this.mouthTest = opts.mouthTest;
    }
    if (opts.motionsOff !== undefined) {
      this.motionsOff = opts.motionsOff;
    }
    if (opts.forceAction !== undefined) {
      this.forceAction = opts.forceAction;
    }
  }

  setStageConfig(stage: StageConfig, script: ProjectScript): void {
    this.stageConfig = stage;
    this.script = script;
    const targetW = Math.max(640, stage.width || 1920);
    const targetH = Math.max(640, stage.height || 1080);
    if (this.app.renderer.width !== targetW || this.app.renderer.height !== targetH) {
      this.app.renderer.resize(targetW, targetH);
    }
    this.reconcileNodes(stage, script);
  }

  private getNodeSubtype(layer: StageLayer, script: ProjectScript): string {
    if (layer.type === "actor") {
      return `actor:${resolveActorAvatarType(layer, script)}`;
    }
    return layer.type;
  }

  private createNode(layer: StageLayer, script: ProjectScript): StageNode {
    switch (layer.type) {
      case "backdrop":
        return new BackdropNode(layer as BackdropLayer);
      case "media_screen":
        return new MediaScreenNode(layer as MediaScreenLayer);
      case "actor":
        return resolveActorAvatarType(layer as ActorLayer, script) === "sprite_2d"
          ? new Sprite2DActorNode(layer as ActorLayer)
          : new Live2DActorNode(layer as ActorLayer);
      case "prop":
        return new PropNode(layer as PropLayer);
      case "lighting":
        return new LightingNode(layer as LightingLayer);
      case "hud":
        return new HudCanvasNode(layer as HudLayer);
    }
  }

  private reconcileNodes(stage: StageConfig, script: ProjectScript): void {
    const aliveIds = new Set<string>();
    for (const layer of stage.layers) {
      aliveIds.add(layer.id);
      const wantedSubtype = this.getNodeSubtype(layer, script);
      const existing = this.nodes.get(layer.id);
      const existingSubtype = this.nodeSubtypes.get(layer.id);
      if (!existing || existingSubtype !== wantedSubtype) {
        if (existing) {
          this.rootContainer.removeChild(existing.container);
          existing.destroy();
        }
        const created = this.createNode(layer, script);
        this.nodes.set(layer.id, created);
        this.nodeSubtypes.set(layer.id, wantedSubtype);
        this.rootContainer.addChild(created.container);
      }
    }

    // 清理已移除的图层节点，释放 WebGL 纹理与视频资源
    for (const [id, node] of this.nodes.entries()) {
      if (!aliveIds.has(id)) {
        this.rootContainer.removeChild(node.container);
        node.destroy();
        this.nodes.delete(id);
        this.nodeSubtypes.delete(id);
      }
    }

    // 按 stage.layers 顺序严格对齐 z-index
    stage.layers.forEach((layer, index) => {
      const node = this.nodes.get(layer.id);
      if (node && this.rootContainer.children.includes(node.container)) {
        this.rootContainer.setChildIndex(node.container, index);
      }
    });
  }

  async renderAt(
    timeSec: number,
    deltaMs = 16.67,
    options: { isPlaying?: boolean; isExportMode?: boolean } = {},
  ): Promise<StageFrameSummary | null> {
    if (this.destroyed || !this.stageConfig || !this.script) {
      return null;
    }

    const stage = this.stageConfig;
    const script = this.script;
    const isPlaying = options.isPlaying ?? false;
    const isExportMode = options.isExportMode ?? false;

    const { cue: activeCue, isWithin } = findCueAtTime(this.cues, timeSec);
    const activeSpeaker = isWithin && activeCue ? activeCue.speaker : null;
    const activeMouth = this.mouthTest
      ? 0.5 + 0.5 * Math.sin(timeSec * 11)
      : sampleMouthAt(activeCue, timeSec, isWithin);
    const activeSpectrum = sampleSpectrumAt(activeCue, timeSec, isWithin, activeMouth);

    const timelineEval = evaluateStageTimeline(stage, timeSec, activeCue, isWithin);
    const canvasWidth = this.app.renderer.width;
    const canvasHeight = this.app.renderer.height;

    // 预计算演员锚点，保证位于演员之前的灯光层也能准确追踪说话人
    const actorAnchors = new Map<string, ActorRuntimeAnchor>();
    for (const layer of stage.layers) {
      if (layer.type !== "actor") continue;
      const patch = timelineEval.layerPatches.get(layer.id);
      const transform = resolveLayerTransform(layer.transform, patch);
      const projected = projectLayerToScreen(
        transform,
        timelineEval.camera,
        canvasWidth,
        canvasHeight,
        false,
      );
      actorAnchors.set(layer.speaker, {
        layerId: layer.id,
        speaker: layer.speaker,
        screenX: projected.screenX,
        screenY: projected.screenY,
        normX: projected.screenX / Math.max(1, canvasWidth),
        normY: projected.screenY / Math.max(1, canvasHeight),
        speaking: isWithin && activeSpeaker === layer.speaker,
      });
    }

    const ctx: StageNodeRuntimeContext = {
      canvasWidth,
      canvasHeight,
      timeSec,
      deltaMs,
      isPlaying,
      isExportMode,
      script,
      stage,
      cues: this.cues,
      activeCue,
      isWithinActiveCue: isWithin,
      activeSpeaker,
      activeMouth,
      activeSpectrum,
      camera: timelineEval.camera,
      lightingMood: timelineEval.lightingMood,
      mediaSwitches: timelineEval.mediaSwitches,
      layerPatches: timelineEval.layerPatches,
      sourceVideoUrl: script.media.source_video ?? null,
      forceAction: this.forceAction,
      mouthTest: this.mouthTest,
      motionsOff: this.motionsOff,
      actorAnchors,
    };

    for (const layer of stage.layers) {
      const node = this.nodes.get(layer.id);
      if (!node) continue;
      await node.update(layer, ctx);
    }

    this.app.renderer.render(this.app.stage);

    return {
      timeSec,
      camera: timelineEval.camera,
      activeCue,
      activeSpeaker,
      activeMouth,
      lightingMood: timelineEval.lightingMood,
    };
  }

  triggerLive2DAction(
    speakerOrLayerId: string | null,
    opts: { expression?: string; motionGroup?: string },
  ): void {
    for (const node of this.nodes.values()) {
      if (!(node instanceof Live2DActorNode)) continue;
      const diag = node.getDiagnostics();
      if (
        !speakerOrLayerId ||
        node.layerId === speakerOrLayerId ||
        diag.speaker === speakerOrLayerId
      ) {
        if (opts.expression) node.triggerExpression(opts.expression);
        if (opts.motionGroup) node.triggerMotion(opts.motionGroup);
      }
    }
  }

  getDiagnostics(): StageEngineDiagnostics {
    const actorDiagnostics: StageNodeDiagnostics[] = [];
    let live2dCount = 0;
    for (const node of this.nodes.values()) {
      if (node.layerType === "actor" && node.getDiagnostics) {
        const diag = node.getDiagnostics();
        actorDiagnostics.push(diag);
        if (diag.avatarType === "live2d") {
          live2dCount += 1;
        }
      }
    }
    const warnings: string[] = [];
    if (live2dCount > 4) {
      warnings.push(
        `当前同台 Live2D 角色数达到 ${live2dCount} 个，建议不超过 4 个或将配角改为 2D 立绘以降低显存占用`,
      );
    }
    return {
      runtimeReady: this.runtimeReady,
      layerCount: this.nodes.size,
      actorDiagnostics,
      warnings,
    };
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    for (const node of this.nodes.values()) {
      node.destroy();
    }
    this.nodes.clear();
    this.nodeSubtypes.clear();
    try {
      this.app.destroy(true, { children: true, texture: false, baseTexture: false });
    } catch {
      /* 忽略销毁异常 */
    }
  }
}
