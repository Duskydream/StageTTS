import * as PIXI from "pixi.js";
import type {
  ActorLayer,
  SpriteEmotionFrames,
  SpritePackConfig,
  StageLayer,
} from "../../types/script";
import { projectLayerToScreen } from "../cameraMath";
import {
  type StageNode,
  type StageNodeDiagnostics,
  type StageNodeRuntimeContext,
  clamp,
  deterministicBlink,
  hashString,
  resolveLayerTransform,
  resolveLayerVisible,
} from "../types";
import {
  StudioFallbackAvatar,
  drawActorShadow,
  evaluate2DActionPose,
  resolveActorAvatar,
} from "./actorUtils";
import { loadImageTexture } from "./mediaUtils";

/**
 * 2D 立绘 / PNGTuber 演员节点：
 * - 单图零门槛模式：仅提供 neutral.idle_closed 1 张透明 PNG，自动驱动呼吸 + 说话弹跳 + 21 种 2D 弹簧动作；
 * - 完整状态包模式：按情绪 × 闭嘴/张嘴 × 眨眼无缝切换预缓存纹理，零闪烁且完全确定性。
 */
export class Sprite2DActorNode implements StageNode {
  readonly layerId: string;
  readonly layerType = "actor" as const;
  readonly container = new PIXI.Container();

  private shadowGraphics = new PIXI.Graphics();
  private spriteHolder = new PIXI.Container();
  private sprite = new PIXI.Sprite();
  private fallback = new StudioFallbackAvatar();
  private dimFilter = new PIXI.ColorMatrixFilter();

  private textureCache = new Map<string, PIXI.Texture>();
  private lastPackSignature = "";
  private speakBlend = 0;
  private seed: number;
  private currentSpeaker: string;
  private status = "2D 立绘";
  private detail = "";

  constructor(layer: ActorLayer) {
    this.layerId = layer.id;
    this.currentSpeaker = layer.speaker;
    this.seed = hashString(layer.id);
    this.sprite.anchor.set(0.5, 0.5);
    this.spriteHolder.addChild(this.sprite);
    this.container.addChild(this.shadowGraphics, this.spriteHolder, this.fallback.container);
    this.fallback.container.visible = false;
  }

  syncConfig(rawLayer: StageLayer, ctx: StageNodeRuntimeContext): void {
    const layer = rawLayer as ActorLayer;
    this.currentSpeaker = layer.speaker;
    const avatar = resolveActorAvatar(layer, ctx.script);
    const pack = avatar?.sprite_pack ?? null;
    const signature = pack ? JSON.stringify(pack.emotions) : "";
    if (signature === this.lastPackSignature) {
      return;
    }
    this.lastPackSignature = signature;

    if (!pack) {
      this.status = "未绑定立绘";
      this.detail = "";
      return;
    }

    const urls = new Set<string>();
    for (const frames of Object.values(pack.emotions)) {
      if (frames.idle_closed) urls.add(frames.idle_closed);
      if (frames.idle_open) urls.add(frames.idle_open);
      if (frames.blink_closed) urls.add(frames.blink_closed);
      if (frames.blink_open) urls.add(frames.blink_open);
    }
    for (const url of urls) {
      if (!this.textureCache.has(url)) {
        this.textureCache.set(url, loadImageTexture(url));
      }
    }
    const emotionCount = Object.keys(pack.emotions).length;
    this.status = "2D 立绘就绪";
    this.detail = `${emotionCount} 组情绪｜${urls.size} 张帧图`;
  }

  private pickFrameUrl(
    pack: SpritePackConfig,
    emotion: string,
    isMouthOpen: boolean,
    isBlinking: boolean,
  ): string | null {
    const frames: SpriteEmotionFrames | undefined =
      pack.emotions[emotion] ?? pack.emotions.neutral ?? Object.values(pack.emotions)[0];
    if (!frames) {
      return null;
    }
    if (isMouthOpen && isBlinking) {
      return frames.blink_open || frames.idle_open || frames.blink_closed || frames.idle_closed;
    }
    if (isMouthOpen) {
      return frames.idle_open || frames.idle_closed;
    }
    if (isBlinking) {
      return frames.blink_closed || frames.idle_closed;
    }
    return frames.idle_closed;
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

    const actorCue = speaking ? ctx.activeCue : null;
    const mouthVal = ctx.mouthTest
      ? 0.5 + 0.5 * Math.sin(ctx.timeSec * 11)
      : speaking
        ? ctx.activeMouth
        : 0;
    const avatar = resolveActorAvatar(layer, ctx.script);
    const pack = avatar?.sprite_pack ?? null;

    // 21 种标准动作弹簧曲线（含手动调试触发动作）
    let actionId: string | null = actorCue?.action ?? null;
    let actionProgress = 1;
    if (
      ctx.forceAction &&
      (!ctx.forceAction.speaker || ctx.forceAction.speaker === layer.speaker) &&
      ctx.timeSec >= ctx.forceAction.startedAtSec &&
      ctx.timeSec - ctx.forceAction.startedAtSec <= ctx.forceAction.duration
    ) {
      actionId = ctx.forceAction.actionId;
      actionProgress = clamp(
        (ctx.timeSec - ctx.forceAction.startedAtSec) / Math.max(0.05, ctx.forceAction.duration),
        0,
        1,
      );
    } else if (actorCue && actorCue.action_duration > 0) {
      actionProgress = clamp((ctx.timeSec - actorCue.start) / actorCue.action_duration, 0, 1);
    }

    const pose = evaluate2DActionPose(actionId, actionProgress);
    const talkBounce =
      speaking && pack && mouthVal > pack.mouth_threshold * 0.75
        ? -Math.abs(Math.sin(ctx.timeSec * 16 + this.seed)) *
          (pack.talk_bounce ?? 0.015) *
          ctx.canvasHeight *
          clamp(mouthVal * 1.4, 0.3, 1.2)
        : 0;

    const breathScale = layer.idle_breath ? 1 + Math.sin(ctx.timeSec * 1.6 + this.seed) * 0.008 : 1;
    const boost = 1 + (layer.speaking_scale_boost - 1) * this.speakBlend;
    const finalScaleMult = transform.scale * projected.scaleMultiplier * boost * breathScale;

    const screenX = projected.screenX + pose.dxRatio * ctx.canvasWidth * projected.scaleMultiplier;
    const screenY =
      projected.screenY + pose.dyRatio * ctx.canvasHeight * projected.scaleMultiplier + talkBounce;

    this.container.position.set(screenX, screenY);
    this.container.rotation = ((transform.rotation + pose.rotDeg) * Math.PI) / 180;

    ctx.actorAnchors.set(layer.speaker, {
      layerId: layer.id,
      speaker: layer.speaker,
      screenX,
      screenY,
      normX: screenX / Math.max(1, ctx.canvasWidth),
      normY: screenY / Math.max(1, ctx.canvasHeight),
      speaking,
    });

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

    const brightness = 1 - (1 - layer.idle_dim) * (1 - this.speakBlend);
    if (brightness < 0.99) {
      this.dimFilter.reset();
      this.dimFilter.brightness(brightness, false);
      this.spriteHolder.filters = [this.dimFilter];
      this.fallback.container.filters = [this.dimFilter];
    } else {
      this.spriteHolder.filters = null;
      this.fallback.container.filters = null;
    }

    const blinkVal = deterministicBlink(ctx.timeSec, this.seed);
    const frameUrl = pack
      ? this.pickFrameUrl(
          pack,
          actorCue?.emotion ?? "neutral",
          mouthVal >= (pack.mouth_threshold ?? 0.12),
          blinkVal > 0.5,
        )
      : null;

    if (frameUrl) {
      let tex = this.textureCache.get(frameUrl);
      if (!tex) {
        tex = loadImageTexture(frameUrl);
        this.textureCache.set(frameUrl, tex);
      }
      this.sprite.texture = tex;
      this.spriteHolder.visible = true;
      this.fallback.container.visible = false;

      if (tex.width > 1 && tex.height > 1) {
        const targetH = ctx.canvasHeight * 0.78;
        const baseScale = targetH / tex.height;
        // 单图模式无 idle_open 时，说话口型触发轻微纵向弹性缩放增加说话感
        const singleFrameMouthSquash =
          pack &&
          !(
            pack.emotions[actorCue?.emotion ?? "neutral"]?.idle_open ||
            pack.emotions.neutral?.idle_open
          )
            ? 1 + mouthVal * 0.025
            : 1;
        this.sprite.scale.set(
          baseScale * finalScaleMult * pose.scaleX * (transform.flip_x ? -1 : 1),
          baseScale * finalScaleMult * pose.scaleY * singleFrameMouthSquash,
        );
      }
    } else {
      this.spriteHolder.visible = false;
      this.fallback.container.visible = true;
      const fallbackScale = (ctx.canvasHeight / 1080) * 1.15 * finalScaleMult;
      this.fallback.container.scale.set(
        fallbackScale * pose.scaleX * (transform.flip_x ? -1 : 1),
        fallbackScale * pose.scaleY,
      );
      const character = ctx.script.characters[layer.speaker];
      this.fallback.update({
        displayName: character?.display_name ?? layer.name,
        accentHex: character?.color ?? "#a3a3a3",
        speaking,
        mouth: mouthVal,
        blink: blinkVal,
        emotion: actorCue?.emotion ?? "neutral",
      });
    }
  }

  getDiagnostics(): StageNodeDiagnostics {
    return {
      layerId: this.layerId,
      layerType: this.layerType,
      status: this.status,
      detail: this.detail,
      speaker: this.currentSpeaker,
      avatarType: "sprite_2d",
    };
  }

  destroy(): void {
    this.textureCache.clear();
    this.fallback.destroy();
    this.container.destroy({ children: true });
  }
}
