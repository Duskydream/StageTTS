import * as PIXI from "pixi.js";
import type { PropLayer, StageLayer } from "../../types/script";
import { projectLayerToScreen } from "../cameraMath";
import {
  type StageNode,
  type StageNodeDiagnostics,
  type StageNodeRuntimeContext,
  hashString,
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

export class PropNode implements StageNode {
  readonly layerId: string;
  readonly layerType = "prop" as const;
  readonly container = new PIXI.Container();

  private sprite = new PIXI.Sprite();
  private videoSource: ManagedVideoSource | null = null;
  private lastSourceKey = "";
  private seed: number;
  private status = "就绪";

  constructor(layer: PropLayer) {
    this.layerId = layer.id;
    this.seed = hashString(layer.id);
    this.sprite.anchor.set(0.5, 0.5);
    this.container.addChild(this.sprite);
  }

  syncConfig(rawLayer: StageLayer, _ctx: StageNodeRuntimeContext): void {
    const layer = rawLayer as PropLayer;
    const key = `${layer.kind}|${layer.asset_url}`;
    if (key === this.lastSourceKey) {
      return;
    }
    this.lastSourceKey = key;
    if (this.videoSource) {
      destroyManagedVideo(this.videoSource);
      this.videoSource = null;
    }
    if (!layer.asset_url) {
      this.sprite.visible = false;
      this.status = "空道具";
      return;
    }
    this.sprite.visible = true;
    if (layer.kind === "video") {
      this.videoSource = createManagedVideo(layer.asset_url, true);
      this.sprite.texture = this.videoSource.texture;
      this.status = "视频道具";
    } else {
      this.sprite.texture = loadImageTexture(layer.asset_url);
      this.status = layer.kind === "builtin_svg" ? "内置道具" : "图片道具";
    }
  }

  async update(rawLayer: StageLayer, ctx: StageNodeRuntimeContext): Promise<void> {
    const layer = rawLayer as PropLayer;
    const patch = ctx.layerPatches.get(layer.id);
    const visible = resolveLayerVisible(layer, patch);
    this.container.visible = visible;
    if (!visible) {
      return;
    }

    this.syncConfig(layer, ctx);

    if (this.videoSource) {
      await syncManagedVideo(this.videoSource, ctx.timeSec, {
        isPlaying: ctx.isPlaying,
        isExportMode: ctx.isExportMode,
        loop: true,
      });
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

    let floatDy = 0;
    let pulseScale = 1;
    if (layer.idle_motion === "float") {
      floatDy = Math.sin(ctx.timeSec * 1.8 + this.seed) * 8;
    } else if (layer.idle_motion === "pulse") {
      pulseScale = 1 + Math.sin(ctx.timeSec * 2.4 + this.seed) * 0.03;
    }

    this.container.position.set(projected.screenX, projected.screenY + floatDy);
    this.container.rotation = (transform.rotation * Math.PI) / 180;

    const boxW =
      (transform.width ?? 0.25) *
      ctx.canvasWidth *
      transform.scale *
      projected.scaleMultiplier *
      pulseScale;
    const boxH =
      (transform.height ?? 0.25) *
      ctx.canvasHeight *
      transform.scale *
      projected.scaleMultiplier *
      pulseScale;

    if (this.sprite.texture.width > 1 && this.sprite.texture.height > 1) {
      fitSpriteToBox(this.sprite, boxW, boxH, layer.fit, transform.flip_x);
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
    if (this.videoSource) {
      destroyManagedVideo(this.videoSource);
      this.videoSource = null;
    }
    this.container.destroy({ children: true });
  }
}
