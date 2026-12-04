import * as PIXI from "pixi.js";
import type {
  BadgeHudConfig,
  HudLayer,
  NameplateHudConfig,
  StageLayer,
  SubtitleHudConfig,
  VisualizerHudConfig,
} from "../../types/script";
import {
  type StageNode,
  type StageNodeDiagnostics,
  type StageNodeRuntimeContext,
  clamp,
  parseHexColor,
  resolveLayerTransform,
  resolveLayerVisible,
} from "../types";

const DEFAULT_SUBTITLE_HUD: SubtitleHudConfig = {
  enabled: true,
  mode: "target",
  x: 0.5,
  y: 0.89,
  max_width: 0.78,
  font_family: "Noto Sans CJK SC, Microsoft YaHei, PingFang SC, sans-serif",
  font_size: 38,
  secondary_font_size: 24,
  color: "#F5F5F5",
  secondary_color: "#C4C4C4",
  outline_color: "#000000",
  outline_width: 4,
  bg_color: "#0B0D12",
  bg_opacity: 0.68,
  border_radius: 8,
  padding_x: 24,
  padding_y: 12,
  align: "center",
  show_speaker_prefix: false,
};

const DEFAULT_NAMEPLATE_HUD: NameplateHudConfig = {
  enabled: true,
  style: "broadcast_bar",
  placement: "auto_actor",
  x: 0.08,
  y: 0.82,
  font_size: 24,
};

const DEFAULT_VISUALIZER_HUD: VisualizerHudConfig = {
  enabled: false,
  style: "bars",
  x: 0.5,
  y: 0.96,
  width: 0.36,
  height: 0.05,
  color_mode: "speaker",
  custom_color: "#E4E4E4",
  opacity: 0.8,
};

const DEFAULT_BADGE_HUD: BadgeHudConfig = {
  show_ai_compliance: true,
  ai_badge_position: "top_right",
  logo_url: null,
  logo_x: 0.07,
  logo_y: 0.08,
  logo_scale: 0.12,
};

function resolveHudSections(layer: HudLayer): {
  subtitle: SubtitleHudConfig;
  nameplate: NameplateHudConfig;
  visualizer: VisualizerHudConfig;
  badge: BadgeHudConfig;
} {
  return {
    subtitle: layer.subtitle ?? DEFAULT_SUBTITLE_HUD,
    nameplate: layer.nameplate ?? DEFAULT_NAMEPLATE_HUD,
    visualizer: layer.visualizer ?? DEFAULT_VISUALIZER_HUD,
    badge: layer.badge ?? DEFAULT_BADGE_HUD,
  };
}

function hexToRgba(hex: string, alpha: number): string {
  const num = parseHexColor(hex, 0x0b0d12);
  const r = (num >> 16) & 0xff;
  const g = (num >> 8) & 0xff;
  const b = num & 0xff;
  return `rgba(${r}, ${g}, ${b}, ${clamp(alpha, 0, 1).toFixed(3)})`;
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  const radius = Math.max(0, Math.min(r, w * 0.5, h * 0.5));
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
}

function wrapTextLines(
  ctx: CanvasRenderingContext2D,
  text: string,
  maxWidth: number,
  maxLines = 3,
): string[] {
  const normalized = text.replace(/\s+/g, " ").trim();
  if (!normalized) {
    return [];
  }
  const lines: string[] = [];
  let current = "";
  for (const ch of normalized) {
    const candidate = current + ch;
    if (ctx.measureText(candidate).width > maxWidth && current.length > 0) {
      lines.push(current.trim());
      current = ch === " " ? "" : ch;
      if (lines.length >= maxLines - 1) {
        break;
      }
    } else {
      current = candidate;
    }
  }
  if (current.trim()) {
    const consumedLen = lines.join("").length;
    const remaining = normalized.slice(consumedLen).trim();
    if (lines.length >= maxLines - 1 && remaining.length > current.length) {
      let clipped = current.trim();
      while (clipped.length > 1 && ctx.measureText(`${clipped}…`).width > maxWidth) {
        clipped = clipped.slice(0, -1);
      }
      lines.push(`${clipped}…`);
    } else {
      lines.push(current.trim());
    }
  }
  return lines;
}

/**
 * 统一 Canvas 顶层 HUD 渲染节点：
 * 将自定义字幕、角色名牌、确定性 16 频段频谱、台标与「AI 合成语音」合规水印全部绘入
 * 同分辨率 Canvas2D 纹理并贴入 Pixi 顶层，保证实时预览与离线 MP4 导出 100% 像素级一致。
 */
export class HudCanvasNode implements StageNode {
  readonly layerId: string;
  readonly layerType = "hud" as const;
  readonly container = new PIXI.Container();

  private canvas: HTMLCanvasElement;
  private ctx2d: CanvasRenderingContext2D | null;
  private texture: PIXI.Texture;
  private sprite: PIXI.Sprite;

  private logoImage: HTMLImageElement | null = null;
  private logoUrl = "";
  private logoReady = false;
  private lastDrawSignature = "";

  constructor(layer: HudLayer) {
    this.layerId = layer.id;
    this.canvas = document.createElement("canvas");
    this.canvas.width = 1920;
    this.canvas.height = 1080;
    this.ctx2d = this.canvas.getContext("2d");
    this.texture = PIXI.Texture.from(this.canvas);
    this.sprite = new PIXI.Sprite(this.texture);
    this.container.addChild(this.sprite);
  }

  syncConfig(rawLayer: StageLayer, _ctx: StageNodeRuntimeContext): void {
    const layer = rawLayer as HudLayer;
    const { badge } = resolveHudSections(layer);
    const nextLogo = badge.logo_url?.trim() ?? "";
    if (nextLogo !== this.logoUrl) {
      this.logoUrl = nextLogo;
      this.logoReady = false;
      this.logoImage = null;
      if (nextLogo) {
        const img = new Image();
        img.crossOrigin = "anonymous";
        img.onload = () => {
          if (this.logoUrl === nextLogo) {
            this.logoReady = true;
            this.lastDrawSignature = "";
          }
        };
        img.onerror = () => {
          if (this.logoUrl === nextLogo) {
            this.logoReady = false;
          }
        };
        img.src = nextLogo;
        this.logoImage = img;
      }
    }
  }

  update(rawLayer: StageLayer, ctx: StageNodeRuntimeContext): void {
    const layer = rawLayer as HudLayer;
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
    if (this.canvas.width !== W || this.canvas.height !== H) {
      this.canvas.width = W;
      this.canvas.height = H;
      this.lastDrawSignature = "";
    }
    this.sprite.width = W;
    this.sprite.height = H;

    const seg =
      ctx.isWithinActiveCue && ctx.activeCue
        ? (ctx.script.segments.find((s) => s.id === ctx.activeCue?.segment_id) ?? null)
        : null;
    const speakerKey = ctx.isWithinActiveCue ? ctx.activeSpeaker : null;
    const speakerChar = speakerKey ? ctx.script.characters[speakerKey] : null;
    const speakerName = speakerChar?.display_name ?? speakerKey ?? "";
    const speakerColor = speakerChar?.color ?? "#a3a3a3";
    const actorAnchor = speakerKey ? ctx.actorAnchors.get(speakerKey) : null;

    const hud = resolveHudSections(layer);
    const spectrumSig = hud.visualizer.enabled
      ? ctx.activeSpectrum.map((v) => Math.round(v * 100)).join(",")
      : "";
    const drawSignature = [
      W,
      H,
      seg?.id ?? "",
      seg?.target_text ?? "",
      seg?.orig_text ?? "",
      speakerName,
      speakerColor,
      actorAnchor ? `${Math.round(actorAnchor.screenX)}:${Math.round(actorAnchor.screenY)}` : "",
      spectrumSig,
      this.logoReady ? this.logoUrl : "",
      JSON.stringify(hud.subtitle),
      JSON.stringify(hud.nameplate),
      JSON.stringify(hud.visualizer),
      JSON.stringify(hud.badge),
    ].join("|");

    if (drawSignature === this.lastDrawSignature) {
      return;
    }
    this.lastDrawSignature = drawSignature;

    const g = this.ctx2d;
    if (!g) {
      return;
    }
    g.clearRect(0, 0, W, H);
    const scaleFactor = H / 1080;

    // 1. 确定性 16 频段音频频谱
    if (hud.visualizer.enabled) {
      this.drawVisualizer(g, hud.visualizer, ctx, W, H, speakerColor);
    }

    // 2. 角色名牌
    if (hud.nameplate.enabled && speakerName) {
      this.drawNameplate(
        g,
        hud.nameplate,
        hud.subtitle.font_family,
        W,
        H,
        scaleFactor,
        speakerName,
        speakerColor,
        actorAnchor?.screenX ?? null,
      );
    }

    // 3. 自定义字幕（单语 / 双语 / 描边 / 半透明圆角底框）
    if (hud.subtitle.enabled && seg) {
      this.drawSubtitle(
        g,
        hud.subtitle,
        W,
        H,
        scaleFactor,
        seg.target_text ?? "",
        seg.orig_text ?? "",
        speakerName,
      );
    }

    // 4. 台标 Logo 与「AI 合成语音」合规标识
    this.drawBadges(g, hud.badge, hud.subtitle.font_family, W, H, scaleFactor);

    this.texture.update();
  }

  private drawSubtitle(
    g: CanvasRenderingContext2D,
    cfg: SubtitleHudConfig,
    W: number,
    H: number,
    scaleFactor: number,
    targetText: string,
    sourceText: string,
    speakerName: string,
  ): void {
    const prefix = cfg.show_speaker_prefix && speakerName ? `${speakerName}：` : "";
    let primary = "";
    let secondary = "";
    if (cfg.mode === "source") {
      primary = sourceText ? `${prefix}${sourceText}` : "";
    } else if (cfg.mode === "bilingual") {
      primary = targetText ? `${prefix}${targetText}` : sourceText ? `${prefix}${sourceText}` : "";
      secondary = targetText && sourceText && sourceText !== targetText ? sourceText : "";
    } else {
      primary = targetText ? `${prefix}${targetText}` : sourceText ? `${prefix}${sourceText}` : "";
    }
    if (!primary && !secondary) {
      return;
    }

    const fontSize = Math.round(cfg.font_size * scaleFactor);
    const secondarySize = Math.round(cfg.secondary_font_size * scaleFactor);
    const padX = Math.round(cfg.padding_x * scaleFactor);
    const padY = Math.round(cfg.padding_y * scaleFactor);
    const maxBoxW = Math.max(200, W * cfg.max_width);
    const maxTextW = Math.max(120, maxBoxW - padX * 2);

    g.font = `600 ${fontSize}px ${cfg.font_family}`;
    const primaryLines = primary ? wrapTextLines(g, primary, maxTextW, 2) : [];

    g.font = `500 ${secondarySize}px ${cfg.font_family}`;
    const secondaryLines = secondary ? wrapTextLines(g, secondary, maxTextW, 2) : [];

    if (!primaryLines.length && !secondaryLines.length) {
      return;
    }

    let contentW = 0;
    g.font = `600 ${fontSize}px ${cfg.font_family}`;
    for (const line of primaryLines) {
      contentW = Math.max(contentW, g.measureText(line).width);
    }
    g.font = `500 ${secondarySize}px ${cfg.font_family}`;
    for (const line of secondaryLines) {
      contentW = Math.max(contentW, g.measureText(line).width);
    }

    const lineGapPrimary = Math.round(fontSize * 1.32);
    const lineGapSecondary = Math.round(secondarySize * 1.34);
    const groupGap = primaryLines.length && secondaryLines.length ? Math.round(8 * scaleFactor) : 0;
    const contentH =
      primaryLines.length * lineGapPrimary + groupGap + secondaryLines.length * lineGapSecondary;

    const boxW = Math.min(maxBoxW, contentW + padX * 2);
    const boxH = contentH + padY * 2;
    const centerX = cfg.x * W;
    const centerY = cfg.y * H;
    const boxX = clamp(centerX - boxW * 0.5, 16 * scaleFactor, W - boxW - 16 * scaleFactor);
    const boxY = clamp(centerY - boxH * 0.5, 16 * scaleFactor, H - boxH - 16 * scaleFactor);

    if (cfg.bg_opacity > 0.01) {
      g.save();
      drawRoundedRect(g, boxX, boxY, boxW, boxH, cfg.border_radius * scaleFactor);
      g.fillStyle = hexToRgba(cfg.bg_color, cfg.bg_opacity);
      g.fill();
      g.strokeStyle = "rgba(255,255,255,0.08)";
      g.lineWidth = Math.max(1, scaleFactor);
      g.stroke();
      g.restore();
    }

    const textAnchorX =
      cfg.align === "left"
        ? boxX + padX
        : cfg.align === "right"
          ? boxX + boxW - padX
          : boxX + boxW * 0.5;

    g.save();
    g.textAlign = cfg.align;
    g.textBaseline = "middle";
    g.lineJoin = "round";

    let cursorY = boxY + padY + lineGapPrimary * 0.5;
    g.font = `600 ${fontSize}px ${cfg.font_family}`;
    for (const line of primaryLines) {
      if (cfg.outline_width > 0.1) {
        g.strokeStyle = cfg.outline_color;
        g.lineWidth = cfg.outline_width * scaleFactor * 1.6;
        g.strokeText(line, textAnchorX, cursorY);
      }
      g.fillStyle = cfg.color;
      g.fillText(line, textAnchorX, cursorY);
      cursorY += lineGapPrimary;
    }

    if (secondaryLines.length) {
      cursorY += groupGap - lineGapPrimary * 0.5 + lineGapSecondary * 0.5;
      g.font = `500 ${secondarySize}px ${cfg.font_family}`;
      for (const line of secondaryLines) {
        if (cfg.outline_width > 0.1) {
          g.strokeStyle = cfg.outline_color;
          g.lineWidth = Math.max(1, cfg.outline_width * scaleFactor * 1.15);
          g.strokeText(line, textAnchorX, cursorY);
        }
        g.fillStyle = cfg.secondary_color;
        g.fillText(line, textAnchorX, cursorY);
        cursorY += lineGapSecondary;
      }
    }
    g.restore();
  }

  private drawNameplate(
    g: CanvasRenderingContext2D,
    cfg: NameplateHudConfig,
    fontFamily: string,
    W: number,
    H: number,
    scaleFactor: number,
    speakerName: string,
    speakerColor: string,
    actorScreenX: number | null,
  ): void {
    const fontSize = Math.round(cfg.font_size * scaleFactor);
    g.save();
    g.font = `600 ${fontSize}px ${fontFamily}`;
    const textW = g.measureText(speakerName).width;
    const padX = Math.round(18 * scaleFactor);
    const padY = Math.round(8 * scaleFactor);
    const boxW = textW + padX * 2 + (cfg.style === "broadcast_bar" ? 10 * scaleFactor : 0);
    const boxH = fontSize + padY * 2;

    let x = cfg.x * W;
    let y = cfg.y * H;
    if (cfg.placement === "auto_actor" && actorScreenX !== null) {
      x = clamp(actorScreenX - boxW * 0.5, 24 * scaleFactor, W - boxW - 24 * scaleFactor);
      y = clamp(H * 0.77 - boxH * 0.5, 24 * scaleFactor, H - boxH - 24 * scaleFactor);
    } else if (cfg.placement === "top_left") {
      x = 32 * scaleFactor;
      y = 32 * scaleFactor;
    } else if (cfg.placement === "bottom_left") {
      x = clamp(cfg.x * W, 24 * scaleFactor, W - boxW - 24 * scaleFactor);
      y = clamp(cfg.y * H - boxH * 0.5, 24 * scaleFactor, H - boxH - 24 * scaleFactor);
    }

    const radius = cfg.style === "pill_tag" ? boxH * 0.5 : 5 * scaleFactor;
    drawRoundedRect(g, x, y, boxW, boxH, radius);
    g.fillStyle = cfg.style === "minimal" ? "rgba(14,14,16,0.58)" : "rgba(18,18,21,0.84)";
    g.fill();
    g.strokeStyle = "rgba(255,255,255,0.12)";
    g.lineWidth = Math.max(1, scaleFactor);
    g.stroke();

    if (cfg.style === "broadcast_bar") {
      drawRoundedRect(g, x, y, 5 * scaleFactor, boxH, 2 * scaleFactor);
      g.fillStyle = speakerColor;
      g.fill();
    } else if (cfg.style === "pill_tag") {
      g.beginPath();
      g.arc(x + 14 * scaleFactor, y + boxH * 0.5, 4.5 * scaleFactor, 0, Math.PI * 2);
      g.fillStyle = speakerColor;
      g.fill();
    }

    g.fillStyle = "#F4F4F5";
    g.textAlign = "left";
    g.textBaseline = "middle";
    const textOffsetX =
      cfg.style === "broadcast_bar"
        ? 16 * scaleFactor
        : cfg.style === "pill_tag"
          ? 26 * scaleFactor
          : padX;
    g.fillText(speakerName, x + textOffsetX, y + boxH * 0.5 + 1);
    g.restore();
  }

  private drawVisualizer(
    g: CanvasRenderingContext2D,
    cfg: VisualizerHudConfig,
    ctx: StageNodeRuntimeContext,
    W: number,
    H: number,
    speakerColor: string,
  ): void {
    const bands =
      ctx.activeSpectrum.length > 0 ? ctx.activeSpectrum : new Array<number>(16).fill(0);
    const barCount = bands.length;
    const areaW = cfg.width * W;
    const areaH = cfg.height * H;
    const startX = cfg.x * W - areaW * 0.5;
    const centerY = cfg.y * H;
    const baseColor = cfg.color_mode === "speaker" ? speakerColor : cfg.custom_color;

    g.save();
    g.globalAlpha = clamp(cfg.opacity, 0.1, 1);

    if (cfg.style === "wave") {
      g.strokeStyle = baseColor;
      g.lineWidth = Math.max(2, (H / 1080) * 3);
      g.beginPath();
      for (let i = 0; i < barCount; i += 1) {
        const ratio = i / Math.max(1, barCount - 1);
        const x = startX + ratio * areaW;
        const amp = clamp(bands[i] ?? 0, 0, 1) * areaH * 0.5;
        const sign = i % 2 === 0 ? -1 : 1;
        const y = centerY + sign * amp;
        if (i === 0) g.moveTo(x, y);
        else g.lineTo(x, y);
      }
      g.stroke();
    } else {
      const gap = Math.max(3, areaW / (barCount * 3.5));
      const barW = Math.max(3, (areaW - gap * (barCount - 1)) / barCount);
      g.fillStyle = baseColor;
      for (let i = 0; i < barCount; i += 1) {
        const energy = clamp(bands[i] ?? 0, 0, 1);
        const barH = Math.max(3, energy * areaH);
        const x = startX + i * (barW + gap);
        const y = centerY - barH * 0.5;
        drawRoundedRect(g, x, y, barW, barH, barW * 0.45);
        g.fill();
      }
    }
    g.restore();
  }

  private drawBadges(
    g: CanvasRenderingContext2D,
    cfg: BadgeHudConfig,
    fontFamily: string,
    W: number,
    H: number,
    scaleFactor: number,
  ): void {
    if (this.logoReady && this.logoImage && this.logoImage.naturalWidth > 0) {
      const targetW = W * clamp(cfg.logo_scale, 0.02, 0.5);
      const ratio = this.logoImage.naturalHeight / this.logoImage.naturalWidth;
      const targetH = targetW * ratio;
      const lx = cfg.logo_x * W - targetW * 0.5;
      const ly = cfg.logo_y * H - targetH * 0.5;
      g.save();
      g.globalAlpha = 0.92;
      g.drawImage(this.logoImage, lx, ly, targetW, targetH);
      g.restore();
    }

    if (cfg.show_ai_compliance) {
      const label = "AI 合成语音";
      const fontSize = Math.round(16 * scaleFactor);
      g.save();
      g.font = `500 ${fontSize}px ${fontFamily}`;
      const textW = g.measureText(label).width;
      const padX = Math.round(12 * scaleFactor);
      const padY = Math.round(6 * scaleFactor);
      const boxW = textW + padX * 2;
      const boxH = fontSize + padY * 2;
      const margin = Math.round(24 * scaleFactor);

      let bx = W - boxW - margin;
      let by = margin;
      if (cfg.ai_badge_position === "top_left") {
        bx = margin;
        by = margin;
      } else if (cfg.ai_badge_position === "bottom_right") {
        bx = W - boxW - margin;
        by = H - boxH - margin;
      }

      drawRoundedRect(g, bx, by, boxW, boxH, 4 * scaleFactor);
      g.fillStyle = "rgba(18, 18, 20, 0.56)";
      g.fill();
      g.strokeStyle = "rgba(255, 255, 255, 0.14)";
      g.lineWidth = Math.max(1, scaleFactor);
      g.stroke();

      g.fillStyle = "rgba(228, 228, 231, 0.78)";
      g.textAlign = "center";
      g.textBaseline = "middle";
      g.fillText(label, bx + boxW * 0.5, by + boxH * 0.5 + 0.5);
      g.restore();
    }
  }

  getDiagnostics(): StageNodeDiagnostics {
    return {
      layerId: this.layerId,
      layerType: this.layerType,
      status: "Canvas HUD",
    };
  }

  destroy(): void {
    this.texture.destroy(true);
    this.container.destroy({ children: true });
  }
}
