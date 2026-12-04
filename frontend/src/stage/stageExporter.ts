import { fetchAvatarCues } from "../services/avatarApi";
import type {
  ProjectScript,
  RenderResponse,
  StageConfig,
  SubtitleBurnMode,
  SubtitleLayout,
} from "../types/script";
import { StageEngine } from "./StageEngine";
import { cloneStageConfig } from "./stageTemplates";

export type StageExportResolution = "720p" | "1080p";
export type StageExportFps = 25 | 30 | 60;

export interface StageExportProgress {
  phase: "preparing" | "rendering" | "encoding" | "complete";
  renderedFrames: number;
  totalFrames: number;
  percent: number;
  etaSeconds: number | null;
  message: string;
}

export interface StageExportOptions {
  script: ProjectScript;
  stage: StageConfig;
  resolution: StageExportResolution;
  fps: StageExportFps;
  rangeStart?: number | null;
  rangeEnd?: number | null;
  outputFilename?: string | null;
  outputDir?: string | null;
  autoDucking?: boolean;
  burnWatermark?: boolean;
  burnSubtitles?: SubtitleBurnMode;
  exportAssSidecar?: SubtitleLayout | null;
  includeHud?: boolean;
  jpegQuality?: number;
  signal?: AbortSignal;
  onProgress?: (progress: StageExportProgress) => void;
}

export function resolveExportDimensions(
  aspectRatio: StageConfig["aspect_ratio"],
  resolution: StageExportResolution,
): { width: number; height: number } {
  const is720 = resolution === "720p";
  if (aspectRatio === "9:16") {
    return is720 ? { width: 720, height: 1280 } : { width: 1080, height: 1920 };
  }
  if (aspectRatio === "1:1") {
    return is720 ? { width: 720, height: 720 } : { width: 1080, height: 1080 };
  }
  return is720 ? { width: 1280, height: 720 } : { width: 1920, height: 1080 };
}

function canvasToJpegBuffer(canvas: HTMLCanvasElement, quality: number): Promise<ArrayBuffer> {
  return new Promise<ArrayBuffer>((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (!blob) {
          reject(new Error("画布帧编码 JPEG 失败"));
          return;
        }
        blob.arrayBuffer().then(resolve, reject);
      },
      "image/jpeg",
      quality,
    );
  });
}

function buildWsUrl(projectId: string): string {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/api/ws/projects/${encodeURIComponent(projectId)}/stage/render`;
}

type ServerMessage =
  | {
      type: "ready";
      total_frames: number;
      range_start: number;
      range_end: number;
      duration: number;
      fps: number;
      width: number;
      height: number;
      ack_every: number;
    }
  | { type: "ack"; received: number; total_frames: number }
  | { type: "encoding" }
  | { type: "complete"; result: RenderResponse }
  | { type: "cancelled" }
  | { type: "error"; detail?: string };

class AsyncWsClient {
  private ws: WebSocket;
  private queue: ServerMessage[] = [];
  private waiters: Array<{
    resolve: (msg: ServerMessage) => void;
    reject: (err: Error) => void;
  }> = [];
  private closedError: Error | null = null;

  constructor(url: string) {
    this.ws = new WebSocket(url);
    this.ws.binaryType = "arraybuffer";
    this.ws.onmessage = (event) => {
      if (typeof event.data !== "string") return;
      try {
        const parsed = JSON.parse(event.data) as ServerMessage;
        const waiter = this.waiters.shift();
        if (waiter) {
          waiter.resolve(parsed);
        } else {
          this.queue.push(parsed);
        }
      } catch {
        /* 忽略异常消息 */
      }
    };
    this.ws.onerror = () => {
      this.failAll(new Error("虚拟舞台导出 WebSocket 连接异常，请确认后端服务正在运行"));
    };
    this.ws.onclose = () => {
      this.failAll(new Error("虚拟舞台导出连接已关闭"));
    };
  }

  private failAll(err: Error): void {
    if (!this.closedError) {
      this.closedError = err;
    }
    while (this.waiters.length > 0) {
      const waiter = this.waiters.shift();
      waiter?.reject(this.closedError);
    }
  }

  waitOpen(signal?: AbortSignal): Promise<void> {
    if (this.ws.readyState === WebSocket.OPEN) {
      return Promise.resolve();
    }
    return new Promise<void>((resolve, reject) => {
      const onAbort = () => {
        cleanup();
        reject(new DOMException("导出已取消", "AbortError"));
      };
      const onOpen = () => {
        cleanup();
        resolve();
      };
      const onErr = () => {
        cleanup();
        reject(new Error("无法连接到后端虚拟舞台导出通道（WebSocket）"));
      };
      const cleanup = () => {
        this.ws.removeEventListener("open", onOpen);
        this.ws.removeEventListener("error", onErr);
        signal?.removeEventListener("abort", onAbort);
      };
      this.ws.addEventListener("open", onOpen, { once: true });
      this.ws.addEventListener("error", onErr, { once: true });
      signal?.addEventListener("abort", onAbort, { once: true });
    });
  }

  sendJson(payload: Record<string, unknown>): void {
    if (this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(payload));
    }
  }

  sendBinary(buffer: ArrayBuffer): void {
    if (this.ws.readyState !== WebSocket.OPEN) {
      throw new Error("WebSocket 连接未就绪，无法发送视频帧");
    }
    this.ws.send(buffer);
  }

  nextMessage(signal?: AbortSignal): Promise<ServerMessage> {
    if (signal?.aborted) {
      return Promise.reject(new DOMException("导出已取消", "AbortError"));
    }
    const buffered = this.queue.shift();
    if (buffered) {
      return Promise.resolve(buffered);
    }
    if (this.closedError) {
      return Promise.reject(this.closedError);
    }
    return new Promise<ServerMessage>((resolve, reject) => {
      const entry = {
        resolve: (msg: ServerMessage) => {
          signal?.removeEventListener("abort", onAbort);
          resolve(msg);
        },
        reject: (err: Error) => {
          signal?.removeEventListener("abort", onAbort);
          reject(err);
        },
      };
      const onAbort = () => {
        const idx = this.waiters.indexOf(entry);
        if (idx >= 0) this.waiters.splice(idx, 1);
        reject(new DOMException("导出已取消", "AbortError"));
      };
      signal?.addEventListener("abort", onAbort, { once: true });
      this.waiters.push(entry);
    });
  }

  close(): void {
    try {
      if (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING) {
        this.ws.close();
      }
    } catch {
      /* 忽略关闭异常 */
    }
  }
}

/**
 * 离屏确定性逐帧导出调度器：
 * 1. 拉取对应导出帧率的确定性口型与 16 频段频谱包络；
 * 2. 创建离屏高分 StageEngine，等待模型/纹理就绪；
 * 3. 与后端建立 WebSocket 握手（后端预先构建四轨混音轨并启动 FFmpeg image2pipe）；
 * 4. 以固定步长 deltaMs = 1000/fps 逐帧渲染并按每 8 帧 ACK 背压发流，最终返回标准 RenderResponse。
 */
export async function exportVirtualStageMp4(options: StageExportOptions): Promise<RenderResponse> {
  const { script, stage, resolution, fps, signal, onProgress } = options;
  const includeHud = options.includeHud ?? true;
  const jpegQuality = options.jpegQuality ?? 0.94;

  const dims = resolveExportDimensions(stage.aspect_ratio, resolution);
  const report = (progress: StageExportProgress) => {
    onProgress?.(progress);
  };

  report({
    phase: "preparing",
    renderedFrames: 0,
    totalFrames: 0,
    percent: 2,
    etaSeconds: null,
    message: "正在拉取口型与 16 频段频谱时间轴…",
  });

  if (signal?.aborted) {
    throw new DOMException("导出已取消", "AbortError");
  }

  const cuesRes = await fetchAvatarCues(script.project_id, {
    includeMouth: true,
    includeSpectrum: true,
    fps,
  });

  if (signal?.aborted) {
    throw new DOMException("导出已取消", "AbortError");
  }

  const exportStage = cloneStageConfig(stage);
  exportStage.width = dims.width;
  exportStage.height = dims.height;
  if (!includeHud) {
    exportStage.layers = exportStage.layers.map((layer) =>
      layer.type === "hud" ? { ...layer, visible: false } : layer,
    );
  }

  report({
    phase: "preparing",
    renderedFrames: 0,
    totalFrames: 0,
    percent: 5,
    etaSeconds: null,
    message: "正在初始化离屏 2.5D 渲染引擎并预加载资产…",
  });

  const engine = new StageEngine({
    width: dims.width,
    height: dims.height,
    preserveDrawingBuffer: true,
    resolution: 1,
  });
  const ws = new AsyncWsClient(buildWsUrl(script.project_id));

  try {
    engine.setStageConfig(exportStage, script);
    engine.setCues(cuesRes.cues ?? []);
    await engine.waitUntilReady(8000);

    if (signal?.aborted) {
      throw new DOMException("导出已取消", "AbortError");
    }

    report({
      phase: "preparing",
      renderedFrames: 0,
      totalFrames: 0,
      percent: 8,
      etaSeconds: null,
      message: "正在构建四轨混音音频与 FFmpeg 编码管线…",
    });

    await ws.waitOpen(signal);
    ws.sendJson({
      width: dims.width,
      height: dims.height,
      fps,
      range_start: options.rangeStart ?? null,
      range_end: options.rangeEnd ?? null,
      output_filename: options.outputFilename?.trim() || null,
      output_dir: options.outputDir?.trim() || null,
      auto_ducking: options.autoDucking ?? script.media.auto_ducking,
      auto_fit_overflow: true,
      burn_watermark: options.burnWatermark ?? false,
      burn_subtitles: options.burnSubtitles ?? "none",
      export_ass_sidecar: options.exportAssSidecar ?? null,
      include_hud: includeHud,
    });

    const firstMsg = await ws.nextMessage(signal);
    if (firstMsg.type === "error") {
      throw new Error(firstMsg.detail || "后端初始化虚拟舞台导出失败");
    }
    if (firstMsg.type !== "ready") {
      throw new Error("未收到后端导出就绪握手消息");
    }

    const totalFrames = firstMsg.total_frames;
    const rangeStart = firstMsg.range_start;
    const ackEvery = Math.max(1, firstMsg.ack_every || 8);
    const deltaMs = 1000 / fps;
    const canvas = engine.getCanvas();
    const renderStartTs = performance.now();

    for (let frame = 0; frame < totalFrames; frame += 1) {
      if (signal?.aborted) {
        ws.sendJson({ type: "cancel" });
        throw new DOMException("导出已取消", "AbortError");
      }

      const timeSec = rangeStart + frame / fps;
      await engine.renderAt(timeSec, deltaMs, { isPlaying: false, isExportMode: true });
      const jpegBuf = await canvasToJpegBuffer(canvas, jpegQuality);
      ws.sendBinary(jpegBuf);

      const sentCount = frame + 1;
      if (sentCount % ackEvery === 0) {
        const ackMsg = await ws.nextMessage(signal);
        if (ackMsg.type === "error") {
          throw new Error(ackMsg.detail || "后端帧流编码异常");
        }
        if (ackMsg.type === "cancelled") {
          throw new DOMException("导出已取消", "AbortError");
        }
      }

      if (sentCount === 1 || sentCount % 4 === 0 || sentCount === totalFrames) {
        const elapsedSec = Math.max(0.05, (performance.now() - renderStartTs) / 1000);
        const fpsRate = sentCount / elapsedSec;
        const remainingFrames = Math.max(0, totalFrames - sentCount);
        const etaSeconds = fpsRate > 0.1 ? remainingFrames / fpsRate : null;
        const percent = Math.min(95, 10 + Math.round((sentCount / totalFrames) * 85));
        report({
          phase: "rendering",
          renderedFrames: sentCount,
          totalFrames,
          percent,
          etaSeconds,
          message: `逐帧渲染中 ${sentCount} / ${totalFrames} 帧（${fpsRate.toFixed(1)} fps）`,
        });
      }
    }

    report({
      phase: "encoding",
      renderedFrames: totalFrames,
      totalFrames,
      percent: 97,
      etaSeconds: null,
      message: "所有画面帧已发送，正在完成 MP4 音画合流封装…",
    });

    ws.sendJson({ type: "finish" });

    while (true) {
      const msg = await ws.nextMessage(signal);
      if (msg.type === "encoding" || msg.type === "ack") {
        continue;
      }
      if (msg.type === "error") {
        throw new Error(msg.detail || "FFmpeg 封装 MP4 失败");
      }
      if (msg.type === "cancelled") {
        throw new DOMException("导出已取消", "AbortError");
      }
      if (msg.type === "complete") {
        report({
          phase: "complete",
          renderedFrames: totalFrames,
          totalFrames,
          percent: 100,
          etaSeconds: 0,
          message: "虚拟舞台 MP4 导出完成",
        });
        return msg.result;
      }
    }
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      ws.sendJson({ type: "cancel" });
    }
    throw err;
  } finally {
    ws.close();
    engine.destroy();
  }
}
