import * as PIXI from "pixi.js";

export interface ManagedVideoSource {
  url: string;
  video: HTMLVideoElement;
  texture: PIXI.Texture;
  destroyed: boolean;
}

export function createManagedVideo(url: string, loop: boolean): ManagedVideoSource {
  const video = document.createElement("video");
  video.crossOrigin = "anonymous";
  video.src = url;
  video.muted = true;
  video.playsInline = true;
  video.loop = loop;
  video.preload = "auto";
  video.load();

  const texture = PIXI.Texture.from(video, {
    resourceOptions: { autoPlay: false, updateFPS: 0 },
  });
  return { url, video, texture, destroyed: false };
}

export function destroyManagedVideo(source: ManagedVideoSource | null): void {
  if (!source || source.destroyed) {
    return;
  }
  source.destroyed = true;
  try {
    source.video.pause();
    source.video.removeAttribute("src");
    source.video.load();
  } catch {
    /* 忽略清理异常 */
  }
  try {
    source.texture.destroy(true);
  } catch {
    /* 忽略纹理销毁异常 */
  }
}

export async function syncManagedVideo(
  source: ManagedVideoSource,
  timeSec: number,
  options: { isPlaying: boolean; isExportMode: boolean; loop: boolean },
): Promise<void> {
  const { video, texture } = source;
  if (source.destroyed) {
    return;
  }
  video.loop = options.loop;
  const duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 0;
  const targetTime =
    duration > 0
      ? options.loop
        ? ((timeSec % duration) + duration) % duration
        : Math.max(0, Math.min(duration - 0.02, timeSec))
      : Math.max(0, timeSec);

  if (options.isExportMode) {
    video.pause();
    if (video.readyState < 2) {
      await waitForVideoEvent(video, "loadeddata", 3000);
    }
    if (Math.abs(video.currentTime - targetTime) > 0.015) {
      await seekVideoWithTimeout(video, targetTime, 3000);
    }
    if (video.readyState >= 2) {
      texture.baseTexture.update();
    }
    return;
  }

  if (options.isPlaying) {
    if (video.paused && video.readyState >= 2) {
      video.play().catch(() => undefined);
    }
    if (video.readyState >= 2 && Math.abs(video.currentTime - targetTime) > 0.35) {
      try {
        video.currentTime = targetTime;
      } catch {
        /* 忽略尚未就绪的 seek */
      }
    }
  } else {
    if (!video.paused) {
      video.pause();
    }
    if (video.readyState >= 1 && Math.abs(video.currentTime - targetTime) > 0.08) {
      try {
        video.currentTime = targetTime;
      } catch {
        /* 忽略尚未就绪的 seek */
      }
    }
  }

  if (video.readyState >= 2) {
    texture.baseTexture.update();
  }
}

function waitForVideoEvent(
  video: HTMLVideoElement,
  eventName: string,
  timeoutMs: number,
): Promise<void> {
  return new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      window.clearTimeout(timer);
      video.removeEventListener(eventName, finish);
      video.removeEventListener("error", finish);
      resolve();
    };
    const timer = window.setTimeout(finish, timeoutMs);
    video.addEventListener(eventName, finish, { once: true });
    video.addEventListener("error", finish, { once: true });
  });
}

function seekVideoWithTimeout(
  video: HTMLVideoElement,
  targetTime: number,
  timeoutMs: number,
): Promise<void> {
  return new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      window.clearTimeout(timer);
      video.removeEventListener("seeked", finish);
      video.removeEventListener("error", finish);
      resolve();
    };
    const timer = window.setTimeout(finish, timeoutMs);
    video.addEventListener("seeked", finish, { once: true });
    video.addEventListener("error", finish, { once: true });
    try {
      video.currentTime = targetTime;
    } catch {
      finish();
    }
  });
}

export function fitSpriteToBox(
  sprite: PIXI.Sprite,
  boxWidth: number,
  boxHeight: number,
  fit: "cover" | "contain" | "stretch",
  flipX = false,
): void {
  const texW = Math.max(1, sprite.texture.width);
  const texH = Math.max(1, sprite.texture.height);
  if (fit === "stretch") {
    sprite.scale.set((boxWidth / texW) * (flipX ? -1 : 1), boxHeight / texH);
    return;
  }
  const scale =
    fit === "cover"
      ? Math.max(boxWidth / texW, boxHeight / texH)
      : Math.min(boxWidth / texW, boxHeight / texH);
  sprite.scale.set(scale * (flipX ? -1 : 1), scale);
}

export function loadImageTexture(url: string): PIXI.Texture {
  return PIXI.Texture.from(url, {
    resourceOptions: { crossorigin: "anonymous" },
  });
}
