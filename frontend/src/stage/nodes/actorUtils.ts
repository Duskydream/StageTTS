import * as PIXI from "pixi.js";
import type { ActorLayer, AvatarConfig, ProjectScript } from "../../types/script";
import { clamp, lerpTrack, parseHexColor } from "../types";

export interface Sprite2DActionPose {
  dxRatio: number;
  dyRatio: number;
  rotDeg: number;
  scaleX: number;
  scaleY: number;
}

const NEUTRAL_POSE: Sprite2DActionPose = {
  dxRatio: 0,
  dyRatio: 0,
  rotDeg: 0,
  scaleX: 1,
  scaleY: 1,
};

interface Action2DTracks {
  dx?: Array<[number, number]>;
  dy?: Array<[number, number]>;
  rot?: Array<[number, number]>;
  sx?: Array<[number, number]>;
  sy?: Array<[number, number]>;
}

/**
 * 将后端 avatar_actions.py 的 21 个标准动作统一映射到 2D 立绘弹簧位移/旋转/缩放曲线，
 * 让单张透明 PNG 立绘也具备完整演出表现力。
 */
const ACTION_2D_TRACKS: Record<string, Action2DTracks> = {
  idle: {
    dy: [
      [0, 0],
      [0.5, -0.006],
      [1, 0],
    ],
  },
  nod: {
    dy: [
      [0, 0],
      [0.24, 0.028],
      [0.5, -0.006],
      [0.75, 0.02],
      [1, 0],
    ],
    sy: [
      [0, 1],
      [0.24, 0.96],
      [0.5, 1.01],
      [0.75, 0.97],
      [1, 1],
    ],
  },
  shake_head: {
    dx: [
      [0, 0],
      [0.22, -0.026],
      [0.5, 0.026],
      [0.76, -0.016],
      [1, 0],
    ],
    rot: [
      [0, 0],
      [0.22, -4.5],
      [0.5, 4.5],
      [0.76, -2.5],
      [1, 0],
    ],
  },
  wave: {
    rot: [
      [0, 0],
      [0.2, 6],
      [0.45, -5],
      [0.7, 6],
      [1, 0],
    ],
    dy: [
      [0, 0],
      [0.25, -0.02],
      [0.65, -0.015],
      [1, 0],
    ],
  },
  point: {
    dx: [
      [0, 0],
      [0.25, 0.032],
      [0.8, 0.028],
      [1, 0],
    ],
    rot: [
      [0, 0],
      [0.25, 4.0],
      [0.8, 3.5],
      [1, 0],
    ],
    sx: [
      [0, 1],
      [0.25, 1.03],
      [1, 1],
    ],
    sy: [
      [0, 1],
      [0.25, 1.03],
      [1, 1],
    ],
  },
  laugh: {
    dy: [
      [0, 0],
      [0.18, -0.026],
      [0.36, 0.008],
      [0.54, -0.022],
      [0.72, 0.006],
      [1, 0],
    ],
    sy: [
      [0, 1],
      [0.18, 1.04],
      [0.36, 0.97],
      [0.54, 1.03],
      [1, 1],
    ],
  },
  cry: {
    dy: [
      [0, 0],
      [0.3, 0.025],
      [0.65, 0.03],
      [1, 0],
    ],
    rot: [
      [0, 0],
      [0.25, -2.2],
      [0.55, 2.2],
      [0.8, -1.5],
      [1, 0],
    ],
    sy: [
      [0, 1],
      [0.35, 0.96],
      [1, 1],
    ],
  },
  angry: {
    dx: [
      [0, 0],
      [0.15, -0.018],
      [0.3, 0.018],
      [0.45, -0.014],
      [0.6, 0.012],
      [1, 0],
    ],
    sx: [
      [0, 1],
      [0.2, 1.06],
      [0.7, 1.04],
      [1, 1],
    ],
    sy: [
      [0, 1],
      [0.2, 1.05],
      [0.7, 1.03],
      [1, 1],
    ],
  },
  sigh: {
    dy: [
      [0, 0],
      [0.25, -0.01],
      [0.65, 0.026],
      [1, 0],
    ],
    sy: [
      [0, 1],
      [0.25, 1.02],
      [0.65, 0.95],
      [1, 1],
    ],
  },
  turn_left: {
    dx: [
      [0, 0],
      [0.5, -0.032],
      [1, -0.02],
    ],
    rot: [
      [0, 0],
      [0.5, -4],
      [1, -2.5],
    ],
  },
  turn_right: {
    dx: [
      [0, 0],
      [0.5, 0.032],
      [1, 0.02],
    ],
    rot: [
      [0, 0],
      [0.5, 4],
      [1, 2.5],
    ],
  },
  step_back: {
    sx: [
      [0, 1],
      [0.25, 0.91],
      [0.8, 0.93],
      [1, 1],
    ],
    sy: [
      [0, 1],
      [0.25, 0.91],
      [0.8, 0.93],
      [1, 1],
    ],
    dy: [
      [0, 0],
      [0.25, -0.018],
      [1, 0],
    ],
  },
  bow: {
    dy: [
      [0, 0],
      [0.35, 0.055],
      [0.72, 0.05],
      [1, 0],
    ],
    rot: [
      [0, 0],
      [0.35, 7],
      [0.72, 6.5],
      [1, 0],
    ],
    sy: [
      [0, 1],
      [0.35, 0.92],
      [0.72, 0.93],
      [1, 1],
    ],
  },
  tilt_left: {
    rot: [
      [0, 0],
      [0.35, -7.5],
      [0.8, -6.5],
      [1, 0],
    ],
  },
  tilt_right: {
    rot: [
      [0, 0],
      [0.35, 7.5],
      [0.8, 6.5],
      [1, 0],
    ],
  },
  look_left: {
    dx: [
      [0, 0],
      [0.35, -0.022],
      [0.8, -0.018],
      [1, 0],
    ],
    rot: [
      [0, 0],
      [0.35, -3],
      [1, 0],
    ],
  },
  look_right: {
    dx: [
      [0, 0],
      [0.35, 0.022],
      [0.8, 0.018],
      [1, 0],
    ],
    rot: [
      [0, 0],
      [0.35, 3],
      [1, 0],
    ],
  },
  surprised: {
    dy: [
      [0, 0],
      [0.16, -0.042],
      [0.45, -0.012],
      [1, 0],
    ],
    sx: [
      [0, 1],
      [0.16, 1.07],
      [0.5, 1.02],
      [1, 1],
    ],
    sy: [
      [0, 1],
      [0.16, 1.09],
      [0.5, 1.03],
      [1, 1],
    ],
  },
  think: {
    rot: [
      [0, 0],
      [0.3, -5],
      [0.85, -4.5],
      [1, 0],
    ],
    dy: [
      [0, 0],
      [0.3, -0.01],
      [1, 0],
    ],
  },
  clap: {
    dy: [
      [0, 0],
      [0.2, -0.018],
      [0.35, 0.004],
      [0.5, -0.018],
      [0.65, 0.004],
      [0.8, -0.016],
      [1, 0],
    ],
    sx: [
      [0, 1],
      [0.2, 1.03],
      [0.35, 0.98],
      [0.5, 1.03],
      [0.65, 0.98],
      [0.8, 1.03],
      [1, 1],
    ],
  },
  stretch: {
    dy: [
      [0, 0],
      [0.4, -0.032],
      [0.75, -0.028],
      [1, 0],
    ],
    sy: [
      [0, 1],
      [0.4, 1.08],
      [0.75, 1.06],
      [1, 1],
    ],
    sx: [
      [0, 1],
      [0.4, 0.96],
      [0.75, 0.97],
      [1, 1],
    ],
  },
  breath: {
    dy: [
      [0, 0],
      [0.5, -0.014],
      [1, 0],
    ],
    sy: [
      [0, 1],
      [0.5, 1.025],
      [1, 1],
    ],
  },
};

export function evaluate2DActionPose(
  actionId: string | null | undefined,
  progress: number,
): Sprite2DActionPose {
  if (!actionId) {
    return NEUTRAL_POSE;
  }
  const spec = ACTION_2D_TRACKS[actionId];
  if (!spec) {
    return NEUTRAL_POSE;
  }
  const p = clamp(progress, 0, 1);
  return {
    dxRatio: spec.dx ? lerpTrack(spec.dx, p) : 0,
    dyRatio: spec.dy ? lerpTrack(spec.dy, p) : 0,
    rotDeg: spec.rot ? lerpTrack(spec.rot, p) : 0,
    scaleX: spec.sx ? lerpTrack(spec.sx, p) : 1,
    scaleY: spec.sy ? lerpTrack(spec.sy, p) : 1,
  };
}

export function resolveActorAvatar(layer: ActorLayer, script: ProjectScript): AvatarConfig | null {
  return layer.avatar_override ?? script.characters[layer.speaker]?.avatar ?? null;
}

export function resolveActorAvatarType(
  layer: ActorLayer,
  script: ProjectScript,
): "live2d" | "sprite_2d" {
  const avatar = resolveActorAvatar(layer, script);
  if (avatar?.type === "sprite_2d" && avatar.sprite_pack) {
    return "sprite_2d";
  }
  return "live2d";
}

/**
 * 轻量矢量占位形象：在角色尚未配置 Live2D 或 2D 立绘（或资源加载中/失败）时呈现，
 * 仍能实时响应说话口型、眨眼、情绪与高亮聚焦，保证多人同台开箱即用。
 */
export class StudioFallbackAvatar {
  readonly container = new PIXI.Container();
  private bodyGraphics = new PIXI.Graphics();
  private faceGraphics = new PIXI.Graphics();
  private labelText: PIXI.Text;
  private lastBodyKey = "";

  constructor() {
    this.labelText = new PIXI.Text("", {
      fontFamily: "Noto Sans CJK SC, Microsoft YaHei, sans-serif",
      fontSize: 22,
      fontWeight: "600",
      fill: 0xe5e5e5,
      align: "center",
    });
    this.labelText.anchor.set(0.5, 0.5);
    this.labelText.position.set(0, 178);
    this.container.addChild(this.bodyGraphics, this.faceGraphics, this.labelText);
  }

  update(params: {
    displayName: string;
    accentHex: string;
    speaking: boolean;
    mouth: number;
    blink: number;
    emotion: string;
    statusHint?: string;
  }): void {
    const accent = parseHexColor(params.accentHex, 0x737373);
    const bodyKey = `${params.accentHex}|${params.speaking ? 1 : 0}`;
    if (bodyKey !== this.lastBodyKey) {
      this.lastBodyKey = bodyKey;
      this.bodyGraphics.clear();
      // 柔和半身剪影
      this.bodyGraphics.beginFill(0x1b1b1e, 0.94);
      this.bodyGraphics.lineStyle(params.speaking ? 3 : 2, accent, params.speaking ? 0.9 : 0.45);
      this.bodyGraphics.drawRoundedRect(-118, 56, 236, 178, 64);
      this.bodyGraphics.endFill();

      // 头部圆盘
      this.bodyGraphics.beginFill(0x212124, 0.98);
      this.bodyGraphics.lineStyle(params.speaking ? 3.5 : 2, accent, params.speaking ? 0.95 : 0.55);
      this.bodyGraphics.drawCircle(0, -34, 96);
      this.bodyGraphics.endFill();
    }

    const eyeScaleY = clamp(1 - params.blink * 0.92, 0.08, 1);
    const eyeH = 16 * eyeScaleY;
    const mouthH = 5 + clamp(params.mouth, 0, 1) * 32;
    const mouthW = 36 + clamp(params.mouth, 0, 1) * 16;

    this.faceGraphics.clear();
    // 眉毛根据情绪微调角度
    const browTilt =
      params.emotion === "angry"
        ? 6
        : params.emotion === "sad"
          ? -6
          : params.emotion === "happy"
            ? -2
            : 0;
    this.faceGraphics.lineStyle(4, 0xd4d4d8, 0.8);
    this.faceGraphics.moveTo(-46, -66 - browTilt * 0.5);
    this.faceGraphics.lineTo(-18, -66 + browTilt);
    this.faceGraphics.moveTo(18, -66 + browTilt);
    this.faceGraphics.lineTo(46, -66 - browTilt * 0.5);

    // 眼睛
    this.faceGraphics.lineStyle(0);
    this.faceGraphics.beginFill(0xf4f4f5, 0.92);
    this.faceGraphics.drawEllipse(-32, -40, 11, Math.max(2, eyeH));
    this.faceGraphics.drawEllipse(32, -40, 11, Math.max(2, eyeH));
    this.faceGraphics.endFill();

    // 嘴巴
    this.faceGraphics.beginFill(params.speaking ? accent : 0xa3a3a3, params.speaking ? 0.9 : 0.72);
    this.faceGraphics.drawRoundedRect(
      -mouthW * 0.5,
      4 - mouthH * 0.35,
      mouthW,
      mouthH,
      mouthH * 0.45,
    );
    this.faceGraphics.endFill();

    const text = params.statusHint
      ? `${params.displayName}\n${params.statusHint}`
      : params.displayName;
    if (this.labelText.text !== text) {
      this.labelText.text = text;
    }
  }

  destroy(): void {
    this.container.destroy({ children: true });
  }
}

export function drawActorShadow(graphics: PIXI.Graphics, rx: number, ry: number): void {
  graphics.clear();
  graphics.beginFill(0x000000, 0.36);
  graphics.drawEllipse(0, 0, rx, ry);
  graphics.endFill();
}
