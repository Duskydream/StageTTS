import * as PIXI from "pixi.js";
import type { MediaScreenLayer, ScreenMediaItem, StageLayer } from "../../types/script";
import { projectLayerToScreen } from "../cameraMath";
import {
  type StageNode,
  type StageNodeDiagnostics,
  type StageNodeRuntimeContext,
  parseHexColor,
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

export class MediaScreenNode implements StageNode {
  readonly layerId: string;
  readonly layerType = "media_screen" as const;
  readonly container = new PIXI.Container();

  private shadowGraphics = new PIXI.Graphics();
  private screenBg = new PIXI.Graphics();
  private contentMask = new PIXI.Graphics();
  private mediaGroup = new PIXI.Container();
  private currentSprite = new PIXI.Sprite();
  private previousSprite = new PIXI.Sprite();
  private frameGraphics = new PIXI.Graphics();
  private placeholderText: PIXI.Text;

  private videoSources = new Map<string, ManagedVideoSource>();
  private imageTextures = new Map<string, PIXI.Texture>();
  private lastGeometryKey = "";
  private activeSourceUrl = "";
  private status = "等待素材";

  constructor(layer: MediaScreenLayer) {
    this.layerId = layer.id;
    this.currentSprite.anchor.set(0.5, 0.5);
    this.previousSprite.anchor.set(0.5, 0.5);
    this.previousSprite.visible = false;

    this.mediaGroup.addChild(this.previousSprite, this.currentSprite);
    this.mediaGroup.mask = this.contentMask;

    this.placeholderText = new PIXI.Text("演播大屏 · 拖入讲解图片/视频或启用原片同步", {
      fontFamily: "Noto Sans CJK SC, Microsoft YaHei, sans-serif",
      fontSize: 22,
      fill: 0x737373,
      align: "center",
    });
    this.placeholderText.anchor.set(0.5, 0.5);

    this.container.addChild(
      this.shadowGraphics,
      this.screenBg,
      this.mediaGroup,
      this.contentMask,
      this.placeholderText,
      this.frameGraphics,
    );
  }

  syncConfig(_rawLayer: StageLayer, _ctx: StageNodeRuntimeContext): void {
    // 媒体资源在 update 时按当前激活项按需加载并缓存
  }

  async update(rawLayer: StageLayer, ctx: StageNodeRuntimeContext): Promise<void> {
    const layer = rawLayer as MediaScreenLayer;
    const patch = ctx.layerPatches.get(layer.id);
    const visible = resolveLayerVisible(layer, patch);
    this.container.visible = visible;
    if (!visible) {
      return;
    }

    const transform = resolveLayerTransform(layer.transform, patch);
    this.container.alpha = transform.opacity;

    const projected = projectLayerToScreen(
      transform,
      ctx.camera,
      ctx.canvasWidth,
      ctx.canvasHeight,
      false,
    );
    const boxW =
      (transform.width ?? 0.64) * ctx.canvasWidth * transform.scale * projected.scaleMultiplier;
    const boxH =
      (transform.height ?? 0.64) * ctx.canvasHeight * transform.scale * projected.scaleMultiplier;

    this.container.position.set(projected.screenX, projected.screenY);
    this.container.rotation = (transform.rotation * Math.PI) / 180;

    this.ensureFrameGeometry(layer, boxW, boxH);

    // 解析当前展示素材（支持原视频同步或媒体列表 + 时间轴 media_switch 转场）
    const switchState = ctx.mediaSwitches.get(layer.id);
    let currentMedia: { url: string; kind: "image" | "video"; loop: boolean } | null = null;
    let prevMedia: { url: string; kind: "image" | "video"; loop: boolean } | null = null;

    if (layer.source_mode === "source_video" && ctx.sourceVideoUrl) {
      currentMedia = { url: ctx.sourceVideoUrl, kind: "video", loop: false };
      this.status = "原视频同步";
    } else if (layer.items.length > 0) {
      const activeId = switchState?.itemId ?? layer.active_item_id ?? layer.items[0].id;
      const found = this.findItem(layer.items, activeId) ?? layer.items[0];
      currentMedia = { url: found.asset_url, kind: found.kind, loop: found.kind === "video" };
      this.status = found.label;

      if (switchState?.previousItemId && switchState.progress < 1 && layer.transition !== "cut") {
        const prevItem = this.findItem(layer.items, switchState.previousItemId);
        if (prevItem) {
          prevMedia = {
            url: prevItem.asset_url,
            kind: prevItem.kind,
            loop: prevItem.kind === "video",
          };
        }
      }
    } else if (ctx.sourceVideoUrl && layer.source_mode === "media_list") {
      this.status = "空列表";
    } else {
      this.status = "等待素材";
    }

    if (!currentMedia) {
      this.currentSprite.visible = false;
      this.previousSprite.visible = false;
      this.placeholderText.visible = true;
      this.placeholderText.style.fontSize = Math.max(16, Math.min(28, Math.round(boxW * 0.022)));
      return;
    }

    this.placeholderText.visible = false;
    this.activeSourceUrl = currentMedia.url;

    const currentTex = await this.resolveMediaTexture(currentMedia, ctx);
    this.currentSprite.visible = true;
    this.currentSprite.texture = currentTex;
    fitSpriteToBox(this.currentSprite, boxW, boxH, layer.fit, transform.flip_x);

    if (prevMedia && switchState && switchState.progress < 1) {
      const prevTex = await this.resolveMediaTexture(prevMedia, ctx);
      this.previousSprite.visible = true;
      this.previousSprite.texture = prevTex;
      fitSpriteToBox(this.previousSprite, boxW, boxH, layer.fit, transform.flip_x);

      if (layer.transition === "slide_left") {
        this.previousSprite.alpha = 1;
        this.currentSprite.alpha = 1;
        this.previousSprite.position.set(-boxW * switchState.progress, 0);
        this.currentSprite.position.set(boxW * (1 - switchState.progress), 0);
      } else {
        // fade
        this.previousSprite.position.set(0, 0);
        this.currentSprite.position.set(0, 0);
        this.previousSprite.alpha = 1 - switchState.progress;
        this.currentSprite.alpha = switchState.progress;
      }
    } else {
      this.previousSprite.visible = false;
      this.currentSprite.position.set(0, 0);
      this.currentSprite.alpha = 1;
    }
  }

  private findItem(
    items: ScreenMediaItem[],
    id: string | null | undefined,
  ): ScreenMediaItem | null {
    if (!id) return null;
    return items.find((item) => item.id === id) ?? null;
  }

  private async resolveMediaTexture(
    media: { url: string; kind: "image" | "video"; loop: boolean },
    ctx: StageNodeRuntimeContext,
  ): Promise<PIXI.Texture> {
    if (media.kind === "video") {
      let source = this.videoSources.get(media.url);
      if (!source) {
        source = createManagedVideo(media.url, media.loop);
        this.videoSources.set(media.url, source);
      }
      await syncManagedVideo(source, ctx.timeSec, {
        isPlaying: ctx.isPlaying,
        isExportMode: ctx.isExportMode,
        loop: media.loop,
      });
      return source.texture;
    }

    let tex = this.imageTextures.get(media.url);
    if (!tex) {
      tex = loadImageTexture(media.url);
      this.imageTextures.set(media.url, tex);
    }
    return tex;
  }

  private ensureFrameGeometry(layer: MediaScreenLayer, boxW: number, boxH: number): void {
    const key = [
      Math.round(boxW),
      Math.round(boxH),
      layer.frame_style,
      layer.border_radius,
      layer.border_color,
      layer.border_width,
      layer.shadow ? 1 : 0,
    ].join("|");
    if (key === this.lastGeometryKey) {
      return;
    }
    this.lastGeometryKey = key;

    const halfW = boxW * 0.5;
    const halfH = boxH * 0.5;
    const radius =
      layer.frame_style === "none" ? 0 : Math.min(layer.border_radius, Math.min(halfW, halfH));

    this.shadowGraphics.clear();
    if (layer.shadow && layer.frame_style !== "none") {
      this.shadowGraphics.beginFill(0x000000, 0.42);
      this.shadowGraphics.drawRoundedRect(-halfW + 10, -halfH + 14, boxW, boxH, radius + 4);
      this.shadowGraphics.endFill();
    }

    this.screenBg.clear();
    this.screenBg.beginFill(0x111214, 0.96);
    this.screenBg.drawRoundedRect(-halfW, -halfH, boxW, boxH, radius);
    this.screenBg.endFill();

    this.contentMask.clear();
    this.contentMask.beginFill(0xffffff);
    this.contentMask.drawRoundedRect(-halfW, -halfH, boxW, boxH, radius);
    this.contentMask.endFill();

    this.frameGraphics.clear();
    const strokeColor = parseHexColor(layer.border_color, 0x383838);
    if (layer.frame_style === "monitor") {
      const bezel = Math.max(2, layer.border_width);
      this.frameGraphics.lineStyle(bezel + 4, 0x1b1b1d, 1);
      this.frameGraphics.drawRoundedRect(-halfW - 2, -halfH - 2, boxW + 4, boxH + 4, radius + 2);
      this.frameGraphics.lineStyle(bezel, strokeColor, 0.95);
      this.frameGraphics.drawRoundedRect(-halfW, -halfH, boxW, boxH, radius);
      // 演播室显示器底部状态灯
      this.frameGraphics.lineStyle(0);
      this.frameGraphics.beginFill(0xd4d4d8, 0.45);
      this.frameGraphics.drawRoundedRect(-22, halfH - 5, 44, 3, 1.5);
      this.frameGraphics.endFill();
    } else if (layer.frame_style === "cinema") {
      this.frameGraphics.lineStyle(Math.max(1.5, layer.border_width), strokeColor, 0.85);
      this.frameGraphics.drawRoundedRect(-halfW, -halfH, boxW, boxH, Math.min(4, radius));
      this.frameGraphics.lineStyle(1, 0xffffff, 0.12);
      this.frameGraphics.drawRoundedRect(
        -halfW + 6,
        -halfH + 6,
        boxW - 12,
        boxH - 12,
        Math.min(2, radius),
      );
    } else if (layer.frame_style === "card" && layer.border_width > 0) {
      this.frameGraphics.lineStyle(layer.border_width, strokeColor, 0.9);
      this.frameGraphics.drawRoundedRect(-halfW, -halfH, boxW, boxH, radius);
    }
  }

  getDiagnostics(): StageNodeDiagnostics {
    return {
      layerId: this.layerId,
      layerType: this.layerType,
      status: this.status,
      detail: this.activeSourceUrl || undefined,
    };
  }

  destroy(): void {
    for (const src of this.videoSources.values()) {
      destroyManagedVideo(src);
    }
    this.videoSources.clear();
    this.imageTextures.clear();
    this.container.destroy({ children: true });
  }
}
