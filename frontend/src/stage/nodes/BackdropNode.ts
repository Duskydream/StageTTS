import * as PIXI from "pixi.js";
import type { BackdropLayer, StageLayer } from "../../types/script";
import { projectLayerToScreen } from "../cameraMath";
import {
  type StageNode,
  type StageNodeDiagnostics,
  type StageNodeRuntimeContext,
  clamp,
  resolveLayerTransform,
  resolveLayerVisible,
} from "../types";
import {
  type ManagedVideoSource,
  createManagedVideo,
  destroyManagedVideo,
  fitSpriteToBox,
  loadImageTexture,
  syncManagedVideo,
} from "./mediaUtils";

export class BackdropNode implements StageNode {
  readonly layerId: string;
  readonly layerType = "backdrop" as const;
  readonly container = new PIXI.Container();

  private contentSprite = new PIXI.Sprite();
  private vignetteSprite = new PIXI.Sprite();
  private gradientCanvas: HTMLCanvasElement | null = null;
  private gradientTexture: PIXI.Texture | null = null;
  private vignetteCanvas: HTMLCanvasElement | null = null;
  private vignetteTexture: PIXI.Texture | null = null;
  private imageTexture: PIXI.Texture | null = null;
  private videoSource: ManagedVideoSource | null = null;
  private blurFilter = new PIXI.BlurFilter();
  private colorFilter = new PIXI.ColorMatrixFilter();

  private lastSourceKey = "";
  private lastGradientKey = "";
  private lastVignetteKey = "";
  private status = "就绪";

  constructor(layer: BackdropLayer) {
    this.layerId = layer.id;
    this.contentSprite.anchor.set(0.5, 0.5);
    this.vignetteSprite.anchor.set(0.5, 0.5);
    this.container.addChild(this.contentSprite, this.vignetteSprite);
  }

  syncConfig(rawLayer: StageLayer, ctx: StageNodeRuntimeContext): void {
    const layer = rawLayer as BackdropLayer;
    const effectiveUrl =
      layer.kind === "source_video"
        ? (ctx.sourceVideoUrl ?? layer.asset_url ?? "")
        : (layer.asset_url ?? "");
    const sourceKey = `${layer.kind}|${effectiveUrl}`;

    if (sourceKey !== this.lastSourceKey) {
      this.lastSourceKey = sourceKey;
      this.releaseMediaResources();

      if ((layer.kind === "video" || layer.kind === "source_video") && effectiveUrl) {
        this.videoSource = createManagedVideo(effectiveUrl, layer.kind === "video");
        this.contentSprite.texture = this.videoSource.texture;
        this.status = "视频背景";
      } else if (layer.kind === "image" && effectiveUrl) {
        this.imageTexture = loadImageTexture(effectiveUrl);
        this.contentSprite.texture = this.imageTexture;
        this.status = "图片背景";
      } else {
        this.status = layer.kind === "chroma_key" ? "绿幕抠像" : "渐变背景";
      }
    }

    if (
      layer.kind === "color" ||
      layer.kind === "gradient" ||
      layer.kind === "chroma_key" ||
      !effectiveUrl
    ) {
      this.ensureGradientTexture(layer);
      this.contentSprite.texture = this.gradientTexture ?? PIXI.Texture.WHITE;
    }

    this.ensureVignetteTexture(layer.vignette);
  }

  async update(rawLayer: StageLayer, ctx: StageNodeRuntimeContext): Promise<void> {
    const layer = rawLayer as BackdropLayer;
    const patch = ctx.layerPatches.get(layer.id);
    const visible = resolveLayerVisible(layer, patch);
    this.container.visible = visible;
    if (!visible) {
      return;
    }

    this.syncConfig(layer, ctx);

    const transform = resolveLayerTransform(layer.transform, patch);
    this.container.alpha = transform.opacity;

    if (this.videoSource) {
      await syncManagedVideo(this.videoSource, ctx.timeSec, {
        isPlaying: ctx.isPlaying,
        isExportMode: ctx.isExportMode,
        loop: layer.kind === "video",
      });
    }

    const projected = projectLayerToScreen(
      transform,
      ctx.camera,
      ctx.canvasWidth,
      ctx.canvasHeight,
      true,
    );

    const boxW = ctx.canvasWidth * projected.scaleMultiplier * transform.scale;
    const boxH = ctx.canvasHeight * projected.scaleMultiplier * transform.scale;
    this.contentSprite.position.set(projected.screenX, projected.screenY);
    this.contentSprite.rotation = (transform.rotation * Math.PI) / 180;
    fitSpriteToBox(this.contentSprite, boxW, boxH, layer.fit, transform.flip_x);

    // 应用滤镜（仅在偏离默认值时挂载，节省 WebGL 后处理开销）
    const activeFilters: PIXI.Filter[] = [];
    if (layer.blur > 0.1) {
      this.blurFilter.blur = layer.blur;
      this.blurFilter.quality = 3;
      activeFilters.push(this.blurFilter);
    }
    const needsColor =
      Math.abs(layer.brightness - 1) > 0.01 ||
      Math.abs(layer.contrast - 1) > 0.01 ||
      Math.abs(layer.saturate - 1) > 0.01;
    if (needsColor) {
      this.colorFilter.reset();
      if (Math.abs(layer.brightness - 1) > 0.01) {
        this.colorFilter.brightness(layer.brightness, false);
      }
      if (Math.abs(layer.contrast - 1) > 0.01) {
        this.colorFilter.contrast(layer.contrast - 1, true);
      }
      if (Math.abs(layer.saturate - 1) > 0.01) {
        this.colorFilter.saturate(layer.saturate - 1, true);
      }
      activeFilters.push(this.colorFilter);
    }
    this.contentSprite.filters = activeFilters.length ? activeFilters : null;

    // 暗角叠层固定铺满逻辑画布
    this.vignetteSprite.visible = layer.vignette > 0.01 && layer.kind !== "chroma_key";
    if (this.vignetteSprite.visible) {
      this.vignetteSprite.position.set(ctx.canvasWidth * 0.5, ctx.canvasHeight * 0.5);
      this.vignetteSprite.width = ctx.canvasWidth;
      this.vignetteSprite.height = ctx.canvasHeight;
    }
  }

  private ensureGradientTexture(layer: BackdropLayer): void {
    const colorA = layer.kind === "chroma_key" ? layer.color || "#00B140" : layer.color;
    const colorB = layer.kind === "gradient" ? layer.gradient_end : colorA;
    const angle = layer.gradient_angle ?? 180;
    const key = `${layer.kind}|${colorA}|${colorB}|${angle}`;
    if (key === this.lastGradientKey && this.gradientTexture) {
      return;
    }
    this.lastGradientKey = key;

    const w = 256;
    const h = 256;
    if (!this.gradientCanvas) {
      this.gradientCanvas = document.createElement("canvas");
      this.gradientCanvas.width = w;
      this.gradientCanvas.height = h;
    }
    const ctx2d = this.gradientCanvas.getContext("2d");
    if (!ctx2d) {
      return;
    }
    if (layer.kind === "gradient") {
      const rad = ((angle - 90) * Math.PI) / 180;
      const cx = w * 0.5;
      const cy = h * 0.5;
      const r = Math.hypot(cx, cy);
      const grad = ctx2d.createLinearGradient(
        cx - Math.cos(rad) * r,
        cy - Math.sin(rad) * r,
        cx + Math.cos(rad) * r,
        cy + Math.sin(rad) * r,
      );
      grad.addColorStop(0, colorA || "#0d1119");
      grad.addColorStop(1, colorB || "#07090d");
      ctx2d.fillStyle = grad;
      ctx2d.fillRect(0, 0, w, h);
    } else {
      ctx2d.fillStyle = colorA || "#0d1119";
      ctx2d.fillRect(0, 0, w, h);
    }

    if (!this.gradientTexture) {
      this.gradientTexture = PIXI.Texture.from(this.gradientCanvas);
    } else {
      this.gradientTexture.update();
    }
  }

  private ensureVignetteTexture(strength: number): void {
    const safe = clamp(strength, 0, 1);
    const key = safe.toFixed(2);
    if (key === this.lastVignetteKey && this.vignetteTexture) {
      return;
    }
    this.lastVignetteKey = key;
    const size = 256;
    if (!this.vignetteCanvas) {
      this.vignetteCanvas = document.createElement("canvas");
      this.vignetteCanvas.width = size;
      this.vignetteCanvas.height = size;
    }
    const ctx2d = this.vignetteCanvas.getContext("2d");
    if (!ctx2d) {
      return;
    }
    ctx2d.clearRect(0, 0, size, size);
    if (safe > 0.01) {
      const grad = ctx2d.createRadialGradient(
        size * 0.5,
        size * 0.48,
        size * 0.24,
        size * 0.5,
        size * 0.5,
        size * 0.72,
      );
      grad.addColorStop(0, "rgba(0,0,0,0)");
      grad.addColorStop(1, `rgba(0,0,0,${(safe * 0.85).toFixed(3)})`);
      ctx2d.fillStyle = grad;
      ctx2d.fillRect(0, 0, size, size);
    }
    if (!this.vignetteTexture) {
      this.vignetteTexture = PIXI.Texture.from(this.vignetteCanvas);
      this.vignetteSprite.texture = this.vignetteTexture;
    } else {
      this.vignetteTexture.update();
    }
  }

  private releaseMediaResources(): void {
    if (this.videoSource) {
      destroyManagedVideo(this.videoSource);
      this.videoSource = null;
    }
    this.imageTexture = null;
  }

  getDiagnostics(): StageNodeDiagnostics {
    return {
      layerId: this.layerId,
      layerType: this.layerType,
      status: this.status,
    };
  }

  destroy(): void {
    this.releaseMediaResources();
    this.gradientTexture?.destroy(true);
    this.vignetteTexture?.destroy(true);
    this.container.destroy({ children: true });
  }
}
