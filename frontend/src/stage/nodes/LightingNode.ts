import * as PIXI from "pixi.js";
import type { LightingLayer, StageLayer } from "../../types/script";
import {
  type LightingMood,
  type StageNode,
  type StageNodeDiagnostics,
  type StageNodeRuntimeContext,
  clamp,
  hashString,
  parseHexColor,
  resolveLayerTransform,
  resolveLayerVisible,
  seededHash,
} from "../types";

const MOOD_OVERLAYS: Record<
  LightingMood,
  { color: number; alpha: number; spotlightBoost: number }
> = {
  neutral: { color: 0xffffff, alpha: 0, spotlightBoost: 1 },
  warm: { color: 0xffb36b, alpha: 0.14, spotlightBoost: 1.15 },
  cool: { color: 0x6ba8ff, alpha: 0.14, spotlightBoost: 1.05 },
  dramatic: { color: 0x050608, alpha: 0.34, spotlightBoost: 1.45 },
  dim: { color: 0x08090c, alpha: 0.42, spotlightBoost: 0.7 },
};

const EMOTION_TINTS: Record<string, { color: number; alpha: number }> = {
  happy: { color: 0xffe4a8, alpha: 0.08 },
  angry: { color: 0xff5a5a, alpha: 0.1 },
  sad: { color: 0x6b93d6, alpha: 0.1 },
  whisper: { color: 0x9aa6bd, alpha: 0.06 },
  neutral: { color: 0xffffff, alpha: 0 },
};

export class LightingNode implements StageNode {
  readonly layerId: string;
  readonly layerType = "lighting" as const;
  readonly container = new PIXI.Container();

  private ambientGraphics = new PIXI.Graphics();
  private spotlightSprite = new PIXI.Sprite();
  private particleGraphics = new PIXI.Graphics();
  private spotlightCanvas: HTMLCanvasElement | null = null;
  private spotlightTexture: PIXI.Texture | null = null;
  private lastSpotlightColor = "";
  private spotX = 0.5;
  private spotY = 0.35;
  private seed: number;
  private status = "灯光就绪";

  constructor(layer: LightingLayer) {
    this.layerId = layer.id;
    this.seed = hashString(layer.id);
    this.spotX = layer.spotlight_x ?? 0.5;
    this.spotY = layer.spotlight_y ?? 0.35;
    this.spotlightSprite.anchor.set(0.5, 0.5);
    this.spotlightSprite.blendMode = PIXI.BLEND_MODES.SCREEN;
    this.container.addChild(this.ambientGraphics, this.spotlightSprite, this.particleGraphics);
  }

  syncConfig(rawLayer: StageLayer, _ctx: StageNodeRuntimeContext): void {
    const layer = rawLayer as LightingLayer;
    this.ensureSpotlightTexture(layer.spotlight_color || "#fff7e6");
  }

  update(rawLayer: StageLayer, ctx: StageNodeRuntimeContext): void {
    const layer = rawLayer as LightingLayer;
    const patch = ctx.layerPatches.get(layer.id);
    const visible = resolveLayerVisible(layer, patch);
    this.container.visible = visible;
    if (!visible) {
      return;
    }

    this.syncConfig(layer, ctx);
    const transform = resolveLayerTransform(layer.transform, patch);
    this.container.alpha = transform.opacity;

    const W = ctx.canvasWidth;
    const H = ctx.canvasHeight;

    // 1. 环境染色 + 灯光氛围 Cue + 情绪联动染色
    this.ambientGraphics.clear();
    if (layer.ambient_strength > 0.005) {
      this.ambientGraphics.beginFill(
        parseHexColor(layer.ambient_tint, 0xffffff),
        layer.ambient_strength,
      );
      this.ambientGraphics.drawRect(0, 0, W, H);
      this.ambientGraphics.endFill();
    }

    const moodSpec = ctx.lightingMood ? MOOD_OVERLAYS[ctx.lightingMood] : null;
    if (moodSpec && moodSpec.alpha > 0.005) {
      this.ambientGraphics.beginFill(moodSpec.color, moodSpec.alpha);
      this.ambientGraphics.drawRect(0, 0, W, H);
      this.ambientGraphics.endFill();
    }

    if (layer.follow_emotion && ctx.activeCue) {
      const emo = EMOTION_TINTS[ctx.activeCue.emotion];
      if (emo && emo.alpha > 0.005) {
        this.ambientGraphics.beginFill(emo.color, emo.alpha);
        this.ambientGraphics.drawRect(0, 0, W, H);
        this.ambientGraphics.endFill();
      }
    }

    // 2. 追光灯（可平滑跟踪当前发言角色）
    this.spotlightSprite.visible = layer.spotlight_enabled && layer.spotlight_intensity > 0.005;
    if (this.spotlightSprite.visible) {
      let targetX = layer.spotlight_x;
      let targetY = layer.spotlight_y;
      if (layer.spotlight_follow_speaker && ctx.activeSpeaker) {
        const anchor = ctx.actorAnchors.get(ctx.activeSpeaker);
        if (anchor) {
          targetX = anchor.normX;
          targetY = clamp(anchor.normY - 0.14, 0.12, 0.72);
        }
      }

      if (ctx.isExportMode) {
        this.spotX = targetX;
        this.spotY = targetY;
      } else {
        const smooth = clamp(ctx.deltaMs / 180, 0.06, 0.35);
        this.spotX += (targetX - this.spotX) * smooth;
        this.spotY += (targetY - this.spotY) * smooth;
      }

      const radiusPx = Math.max(W, H) * layer.spotlight_radius;
      const boost = moodSpec?.spotlightBoost ?? 1;
      this.spotlightSprite.position.set(this.spotX * W, this.spotY * H);
      this.spotlightSprite.width = radiusPx * 2;
      this.spotlightSprite.height = radiusPx * 2;
      this.spotlightSprite.alpha = clamp(layer.spotlight_intensity * boost, 0, 1);
    }

    // 3. 确定性氛围粒子池（按 seed + timeSec 闭式计算，实时预览与导出完全一致）
    this.particleGraphics.clear();
    if (layer.particles !== "none" && layer.particle_density > 0.01) {
      const count = Math.round(14 + layer.particle_density * 44);
      const t = ctx.timeSec;
      for (let i = 0; i < count; i += 1) {
        const s = this.seed + i * 19.37;
        const baseX = seededHash(s + 1);
        const baseY = seededHash(s + 2);
        const speed = 0.014 + seededHash(s + 3) * 0.032;
        const driftAmp = 0.012 + seededHash(s + 4) * 0.024;
        const phase = seededHash(s + 5) * Math.PI * 2;
        const sizeNorm = seededHash(s + 6);

        const normX = (((baseX + Math.sin(t * 0.65 + phase) * driftAmp) % 1) + 1) % 1;
        const normY = layer.particles === "stars" ? baseY : (((baseY - t * speed) % 1) + 1) % 1;

        const px = normX * W;
        const py = normY * H;

        if (layer.particles === "bokeh") {
          const r = (10 + sizeNorm * 28) * (H / 1080);
          const alpha = (0.04 + 0.05 * Math.sin(t * 1.1 + phase)) * layer.particle_density;
          this.particleGraphics.beginFill(0xfff4e0, clamp(alpha, 0.01, 0.14));
          this.particleGraphics.drawCircle(px, py, r);
          this.particleGraphics.endFill();
        } else if (layer.particles === "stars") {
          const r = (1.5 + sizeNorm * 2.5) * (H / 1080);
          const twinkle = 0.25 + 0.75 * (0.5 + 0.5 * Math.sin(t * (1.8 + sizeNorm * 2.5) + phase));
          this.particleGraphics.beginFill(0xf4f4f5, clamp(twinkle * 0.45, 0.05, 0.55));
          this.particleGraphics.drawCircle(px, py, r);
          this.particleGraphics.endFill();
        } else {
          // dust
          const r = (1.6 + sizeNorm * 3.2) * (H / 1080);
          const alpha =
            (0.12 + 0.14 * Math.sin(t * 1.3 + phase)) *
            clamp(layer.particle_density + 0.25, 0.2, 1);
          this.particleGraphics.beginFill(0xfff7e6, clamp(alpha, 0.04, 0.34));
          this.particleGraphics.drawCircle(px, py, r);
          this.particleGraphics.endFill();
        }
      }
    }

    this.status = ctx.lightingMood ? `灯光 (${ctx.lightingMood})` : "灯光就绪";
  }

  private ensureSpotlightTexture(colorHex: string): void {
    if (colorHex === this.lastSpotlightColor && this.spotlightTexture) {
      return;
    }
    this.lastSpotlightColor = colorHex;
    const size = 256;
    if (!this.spotlightCanvas) {
      this.spotlightCanvas = document.createElement("canvas");
      this.spotlightCanvas.width = size;
      this.spotlightCanvas.height = size;
    }
    const ctx2d = this.spotlightCanvas.getContext("2d");
    if (!ctx2d) {
      return;
    }
    const hexNum = parseHexColor(colorHex, 0xfff7e6);
    const r = (hexNum >> 16) & 0xff;
    const g = (hexNum >> 8) & 0xff;
    const b = hexNum & 0xff;
    ctx2d.clearRect(0, 0, size, size);
    const grad = ctx2d.createRadialGradient(
      size * 0.5,
      size * 0.5,
      size * 0.04,
      size * 0.5,
      size * 0.5,
      size * 0.5,
    );
    grad.addColorStop(0, `rgba(${r},${g},${b},1)`);
    grad.addColorStop(0.45, `rgba(${r},${g},${b},0.42)`);
    grad.addColorStop(1, `rgba(${r},${g},${b},0)`);
    ctx2d.fillStyle = grad;
    ctx2d.fillRect(0, 0, size, size);

    if (!this.spotlightTexture) {
      this.spotlightTexture = PIXI.Texture.from(this.spotlightCanvas);
      this.spotlightSprite.texture = this.spotlightTexture;
    } else {
      this.spotlightTexture.update();
    }
  }

  getDiagnostics(): StageNodeDiagnostics {
    return {
      layerId: this.layerId,
      layerType: this.layerType,
      status: this.status,
    };
  }

  destroy(): void {
    this.spotlightTexture?.destroy(true);
    this.container.destroy({ children: true });
  }
}
