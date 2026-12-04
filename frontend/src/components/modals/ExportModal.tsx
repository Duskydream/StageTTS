import { CheckCircle2, Download, ExternalLink, FolderOpen, Square, X } from "lucide-react";
import type React from "react";
import { useEffect, useRef, useState } from "react";
import {
  ApiError,
  type ExportDirsResponse,
  fetchExportDirs,
  getSubtitlesUrl,
  renderVideo,
} from "../../services/api";
import {
  type StageExportFps,
  type StageExportProgress,
  type StageExportResolution,
  exportVirtualStageMp4,
  resolveExportDimensions,
} from "../../stage/stageExporter";
import { createDefaultStageForProject } from "../../stage/stageTemplates";
import { getCacheBustedUrl, useProjectStore } from "../../store/useProjectStore";
import { useWorkflowStore } from "../../store/useWorkflowStore";
import type {
  HudLayer,
  RenderResponse,
  StemVolumes,
  SubtitleBurnMode,
  SubtitleLayout,
} from "../../types/script";

interface ExportModalProps {
  open: boolean;
  onClose: () => void;
  onExportSuccess?: (message: string) => void;
}

interface SaveFilePickerWindow {
  showSaveFilePicker?: (options?: {
    suggestedName?: string;
    types?: Array<{ description?: string; accept: Record<string, string[]> }>;
  }) => Promise<{
    createWritable: () => Promise<
      {
        write: (data: Blob) => Promise<void>;
        close: () => Promise<void>;
        abort?: () => Promise<void>;
      } & WritableStream<Uint8Array>
    >;
  }>;
}

type SidecarOption = "none" | SubtitleLayout;
type ExportSourceMode = "source_video" | "stage_mp4" | "audio_wav";

function defaultFilename(projectId: string, sourceMode: ExportSourceMode): string {
  if (sourceMode === "audio_wav") return `${projectId}_dubbed.wav`;
  if (sourceMode === "stage_mp4") return `${projectId}_stage.mp4`;
  return `${projectId}_dubbed.mp4`;
}

function formatEta(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds)) return "计算中";
  const rounded = Math.max(0, Math.round(seconds));
  if (rounded < 60) return `剩余 ${rounded}s`;
  const mins = Math.floor(rounded / 60);
  const rem = rounded % 60;
  return `剩余 ${mins}m ${rem}s`;
}

export const ExportModal: React.FC<ExportModalProps> = ({ open, onClose, onExportSuccess }) => {
  const script = useProjectStore((s) => s.script);
  const previewMode = useProjectStore((s) => s.previewMode);
  const backendStatus = useProjectStore((s) => s.backendStatus);
  const exportRange = useProjectStore((s) => s.exportRange);
  const storeExporting = useProjectStore((s) => s.isExporting);
  const isDirty = useProjectStore((s) => s.isDirty);
  const setIsPlaying = useProjectStore((s) => s.setIsPlaying);
  const saveProjectScript = useProjectStore((s) => s.saveProjectScript);
  const updateBgmVolume = useProjectStore((s) => s.updateBgmVolume);
  const updateStemVolume = useProjectStore((s) => s.updateStemVolume);
  const updateAutoDucking = useProjectStore((s) => s.updateAutoDucking);

  const pipelineConfig = useWorkflowStore((s) => s.pipelineConfig);
  const updatePipelineConfig = useWorkflowStore((s) => s.updatePipelineConfig);
  const appendLog = useWorkflowStore((s) => s.appendLog);

  const hasSourceVideo = Boolean(script?.media.source_video);
  const projectId = script?.project_id ?? "";

  const [exportSource, setExportSource] = useState<ExportSourceMode>("source_video");
  const [stageResolution, setStageResolution] = useState<StageExportResolution>("1080p");
  const [stageFps, setStageFps] = useState<StageExportFps>(30);
  const [includeHud, setIncludeHud] = useState(true);
  const [stageBurnSubtitles, setStageBurnSubtitles] = useState<SubtitleBurnMode>("none");
  const [stageProgress, setStageProgress] = useState<StageExportProgress | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);

  const [filename, setFilename] = useState("");
  const [outputDir, setOutputDir] = useState("");
  const [sidecar, setSidecar] = useState<SidecarOption>("none");
  const [dirOptions, setDirOptions] = useState<ExportDirsResponse | null>(null);
  const [localExporting, setLocalExporting] = useState(false);
  const isExporting = localExporting || storeExporting;
  const [useExportRange, setUseExportRange] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<RenderResponse | null>(null);
  const [exportStamp, setExportStamp] = useState<number>(0);
  const backdropDownRef = useRef(false);

  // 打开弹窗时自动决定默认导出画面来源（纯音频项目与舞台模式直接默认导出 2.5D 虚拟舞台 MP4）
  useEffect(() => {
    if (!open || !projectId) {
      return;
    }
    setIsPlaying(false);
    setErrorMsg(null);
    setResult(null);
    setStageProgress(null);
    setUseExportRange(Boolean(exportRange));

    const defaultMode: ExportSourceMode =
      previewMode === "stage" || script?.mode === "virtual_stage" || !hasSourceVideo
        ? "stage_mp4"
        : "source_video";
    setExportSource(defaultMode);
    setStageBurnSubtitles("none");
    setFilename(defaultFilename(projectId, defaultMode));
  }, [open, projectId, hasSourceVideo, previewMode, script?.mode, exportRange, setIsPlaying]);

  useEffect(() => {
    if (!open || !projectId || backendStatus !== "online") {
      return;
    }
    void fetchExportDirs()
      .then((data) => setDirOptions(data))
      .catch(() => setDirOptions(null));
  }, [open, projectId, backendStatus]);

  useEffect(() => {
    if (!open) {
      return;
    }
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !isExporting) {
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, isExporting, onClose]);

  if (!open || !script) {
    return null;
  }

  const effectiveStage = script.stage ?? createDefaultStageForProject(script);
  const hudLayer = effectiveStage.layers.find((l): l is HudLayer => l.type === "hud");
  const hasStageCanvasSubtitle = Boolean(
    includeHud && hudLayer?.visible && (hudLayer.subtitle?.enabled ?? true),
  );
  const hasStageAiBadge = Boolean(
    includeHud && hudLayer?.visible && (hudLayer.badge?.show_ai_compliance ?? true),
  );
  const stageDims = resolveExportDimensions(effectiveStage.aspect_ratio, stageResolution);

  const stems = script.media.cinematic_stems;
  const stemVolumes = script.media.stem_volumes ?? { singing: 1, music: 1, effects: 1 };
  const autoDucking = script.media.auto_ducking ?? true;
  const isRanged = Boolean(useExportRange && exportRange);
  const isStageMp4 = exportSource === "stage_mp4";
  const isAudioWav = exportSource === "audio_wav";
  const needsReencode =
    pipelineConfig.burnSubtitles !== "none" || pipelineConfig.burnWatermark || isRanged;

  const handleSelectExportSource = (next: ExportSourceMode) => {
    setExportSource(next);
    setFilename((prev) => {
      const trimmed = prev.trim();
      if (!trimmed || trimmed.startsWith(`${script.project_id}_`)) {
        return defaultFilename(script.project_id, next);
      }
      const wantedExt = next === "audio_wav" ? ".wav" : ".mp4";
      return trimmed.replace(/\.(mp4|wav)$/i, "") + wantedExt;
    });
  };

  const handleCancelStageExport = () => {
    abortControllerRef.current?.abort();
  };

  const handleSaveAs = async (url: string, suggestedName: string) => {
    const picker = (window as unknown as SaveFilePickerWindow).showSaveFilePicker;
    if (picker) {
      let writable:
        | ({
            write: (data: Blob) => Promise<void>;
            close: () => Promise<void>;
            abort?: () => Promise<void>;
          } & WritableStream<Uint8Array>)
        | null = null;
      try {
        const isWav = suggestedName.endsWith(".wav");
        const handle = await picker({
          suggestedName,
          types: [
            {
              description: isWav ? "WAV 音频" : "MP4 视频",
              accept: isWav ? { "audio/wav": [".wav"] } : { "video/mp4": [".mp4"] },
            },
          ],
        });
        const resp = await fetch(url);
        if (!resp.ok) {
          throw new Error("读取导出文件失败");
        }
        writable = await handle.createWritable();
        if (resp.body) {
          await resp.body.pipeTo(writable);
        } else {
          const blob = await resp.blob();
          await writable.write(blob);
          await writable.close();
        }
        return;
      } catch (err) {
        if (writable?.abort) {
          await writable.abort().catch(() => {});
        }
        if (err instanceof DOMException && err.name === "AbortError") {
          return;
        }
        setErrorMsg(err instanceof Error ? err.message : "另存为写入失败，请检查磁盘空间或权限");
        return;
      }
    }
    const link = document.createElement("a");
    link.href = url;
    link.download = suggestedName;
    document.body.appendChild(link);
    link.click();
    link.remove();
  };

  const handleConfirmExport = async () => {
    if (localExporting || useProjectStore.getState().isExporting) {
      return;
    }
    if (backendStatus === "offline") {
      setErrorMsg("当前处于离线预览模式，请连接后端后再导出成片。");
      return;
    }
    setLocalExporting(true);
    useProjectStore.setState({ isExporting: true });
    setErrorMsg(null);
    setResult(null);
    setStageProgress(null);

    try {
      if (isDirty) {
        await saveProjectScript();
        const afterSave = useProjectStore.getState();
        if (afterSave.backendStatus === "offline") {
          setErrorMsg("后端暂不可达，已切换至离线模式，无法导出成片。");
          return;
        }
        if (afterSave.error || afterSave.isDirty) {
          setErrorMsg(afterSave.error ?? "请先保存当前修改后再导出");
          return;
        }
      }

      const latestScript = useProjectStore.getState().script ?? script;
      let res: RenderResponse;

      if (isStageMp4) {
        const controller = new AbortController();
        abortControllerRef.current = controller;
        const latestStage = latestScript.stage ?? createDefaultStageForProject(latestScript);
        res = await exportVirtualStageMp4({
          script: latestScript,
          stage: latestStage,
          resolution: stageResolution,
          fps: stageFps,
          rangeStart: isRanged && exportRange ? exportRange.start : null,
          rangeEnd: isRanged && exportRange ? exportRange.end : null,
          outputFilename: filename.trim() || null,
          outputDir: outputDir.trim() || null,
          autoDucking,
          burnWatermark: hasStageAiBadge ? false : pipelineConfig.burnWatermark,
          burnSubtitles: hasStageCanvasSubtitle ? "none" : stageBurnSubtitles,
          exportAssSidecar: sidecar === "none" ? null : sidecar,
          includeHud,
          signal: controller.signal,
          onProgress: (progress) => setStageProgress(progress),
        });
      } else {
        res = await renderVideo(latestScript.project_id, {
          burn_watermark: isAudioWav ? false : pipelineConfig.burnWatermark,
          burn_subtitles: isAudioWav ? "none" : pipelineConfig.burnSubtitles,
          export_ass_sidecar: sidecar === "none" ? null : sidecar,
          auto_ducking: autoDucking,
          output_filename: filename.trim() || null,
          output_dir: outputDir.trim() || null,
          range_start: isRanged && exportRange ? exportRange.start : null,
          range_end: isRanged && exportRange ? exportRange.end : null,
        });
      }

      useProjectStore.setState((state) =>
        state.script?.project_id === res.project_id
          ? {
              script: {
                ...state.script,
                media: { ...state.script.media, output_video: res.output_video },
              },
              mediaVersion: Date.now(),
            }
          : state,
      );
      setExportStamp(Date.now());
      setResult(res);
      appendLog(
        "env_backend",
        `导出成功: ${res.saved_path || res.output_video}${res.subtitle_saved_path ? ` + ${res.subtitle_saved_path}` : ""}`,
        "success",
      );
      onExportSuccess?.(
        isStageMp4
          ? isRanged
            ? "已导出虚拟舞台选区 MP4"
            : "已导出虚拟舞台 MP4"
          : isRanged
            ? "已导出选区"
            : "已导出成片",
      );
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        setErrorMsg("已取消虚拟舞台 MP4 导出，后台进程与临时文件已回收。");
        appendLog("env_backend", "用户已取消虚拟舞台 MP4 导出", "warn");
      } else {
        const msg =
          err instanceof ApiError
            ? err.message
            : err instanceof Error
              ? err.message
              : "导出失败，请检查日志";
        setErrorMsg(msg);
        appendLog("env_backend", msg, "error");
      }
    } finally {
      abortControllerRef.current = null;
      setLocalExporting(false);
      useProjectStore.setState({ isExporting: false });
    }
  };

  const stemControls: Array<{ key: keyof StemVolumes; label: string }> = [
    { key: "singing", label: "歌声" },
    { key: "music", label: "音乐" },
    { key: "effects", label: "音效" },
  ];

  const burnOptions: Array<{ id: SubtitleBurnMode; label: string }> = [
    { id: "none", label: "不烧录" },
    { id: "source", label: "识别原文" },
    { id: "target", label: "单语译文" },
    { id: "bilingual", label: "双语对照" },
  ];

  const sidecarOptions: Array<{ id: SidecarOption; label: string }> = [
    { id: "none", label: "不导出" },
    { id: "source", label: "原文 .ass" },
    { id: "target", label: "单语 .ass" },
    { id: "bilingual", label: "双语 .ass" },
  ];

  return (
    <div
      onPointerDown={(e) => {
        backdropDownRef.current = e.target === e.currentTarget;
      }}
      onClick={(e) => {
        const shouldClose = backdropDownRef.current && e.target === e.currentTarget;
        backdropDownRef.current = false;
        if (shouldClose && !isExporting) {
          onClose();
        }
      }}
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 text-[12px]"
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="export-modal-title"
        className="flex max-h-[90vh] w-full max-w-lg flex-col overflow-hidden rounded-[4px] border border-white/[0.1] bg-[#222222]"
      >
        {/* 标题栏 */}
        <div className="flex h-9 shrink-0 items-center justify-between border-b border-white/[0.06] bg-[#1C1C1C] px-3.5">
          <span id="export-modal-title" className="text-[13px] font-medium text-primary">
            导出成片与字幕设置
          </span>
          <button
            type="button"
            disabled={isExporting}
            onClick={onClose}
            aria-label="关闭导出窗口"
            className="flex h-6 w-6 items-center justify-center rounded-[4px] text-secondary transition-colors hover:bg-[#333333] hover:text-primary disabled:opacity-40"
          >
            <X className="h-3.5 w-3.5" strokeWidth={1.5} />
          </button>
        </div>

        {/* 主体内容 */}
        <div className="flex-1 space-y-4 overflow-y-auto p-4">
          {/* 0. 画面来源选择 */}
          <section className="space-y-2">
            <div className="text-[11px] font-medium uppercase tracking-wider text-muted">
              1 · 导出画面来源与格式
            </div>
            <div className="grid h-7 grid-cols-3 gap-0.5 rounded-[4px] bg-[#181818] p-0.5">
              <button
                type="button"
                disabled={isExporting || !hasSourceVideo}
                onClick={() => handleSelectExportSource("source_video")}
                title={hasSourceVideo ? "使用原视频画面与配音混音封装" : "当前项目无源视频文件"}
                className={`rounded-[3px] text-[11px] transition-colors disabled:opacity-35 ${
                  exportSource === "source_video"
                    ? "bg-[#333333] font-medium text-[#FFFFFF]"
                    : "text-secondary hover:text-primary"
                }`}
              >
                原视频画面
              </button>
              <button
                type="button"
                disabled={isExporting}
                onClick={() => handleSelectExportSource("stage_mp4")}
                className={`rounded-[3px] text-[11px] transition-colors ${
                  exportSource === "stage_mp4"
                    ? "bg-[#333333] font-medium text-[#FFFFFF]"
                    : "text-secondary hover:text-primary"
                }`}
              >
                虚拟舞台 MP4
              </button>
              <button
                type="button"
                disabled={isExporting || hasSourceVideo}
                onClick={() => handleSelectExportSource("audio_wav")}
                title={
                  hasSourceVideo
                    ? "带源视频项目请使用前两项导出 MP4"
                    : "仅混音导出无画面的立体声 WAV"
                }
                className={`rounded-[3px] text-[11px] transition-colors disabled:opacity-35 ${
                  exportSource === "audio_wav"
                    ? "bg-[#333333] font-medium text-[#FFFFFF]"
                    : "text-secondary hover:text-primary"
                }`}
              >
                纯音频 WAV
              </button>
            </div>

            {isStageMp4 && (
              <div className="space-y-2 rounded-[3px] border border-white/[0.06] bg-[#181818] p-2.5">
                <div className="grid grid-cols-2 gap-2">
                  <div className="space-y-1">
                    <span className="block text-[10px] text-secondary">
                      分辨率（{effectiveStage.aspect_ratio} ·{" "}
                      <span className="font-mono tabular-nums">
                        {stageDims.width}×{stageDims.height}
                      </span>
                      ）
                    </span>
                    <div className="grid h-6 grid-cols-2 gap-0.5 rounded-[3px] bg-[#141414] p-0.5">
                      {(["720p", "1080p"] as const).map((resOpt) => (
                        <button
                          key={resOpt}
                          type="button"
                          disabled={isExporting}
                          onClick={() => setStageResolution(resOpt)}
                          className={`rounded-[2px] font-mono text-[10px] transition-colors ${
                            stageResolution === resOpt
                              ? "bg-[#333333] font-medium text-primary"
                              : "text-secondary hover:text-primary"
                          }`}
                        >
                          {resOpt}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="space-y-1">
                    <span className="block text-[10px] text-secondary">确定性帧率</span>
                    <div className="grid h-6 grid-cols-3 gap-0.5 rounded-[3px] bg-[#141414] p-0.5">
                      {([25, 30, 60] as const).map((fpsOpt) => (
                        <button
                          key={fpsOpt}
                          type="button"
                          disabled={isExporting}
                          onClick={() => setStageFps(fpsOpt)}
                          className={`rounded-[2px] font-mono text-[10px] transition-colors ${
                            stageFps === fpsOpt
                              ? "bg-[#333333] font-medium text-primary"
                              : "text-secondary hover:text-primary"
                          }`}
                        >
                          {fpsOpt}fps
                        </button>
                      ))}
                    </div>
                  </div>
                </div>

                <label className="flex cursor-pointer items-center justify-between gap-2 text-[11px] text-primary">
                  <span>渲染舞台内置 HUD（自定义字幕 / 名牌 / 频谱 / 合规角标）</span>
                  <input
                    type="checkbox"
                    disabled={isExporting}
                    checked={includeHud}
                    onChange={(e) => setIncludeHud(e.target.checked)}
                    className="h-3.5 w-3.5"
                  />
                </label>

                <p className="text-[10px] text-muted">
                  确定性逐帧步进渲染并通过本地 WebSocket 喂流
                  FFmpeg（导出期间请保持当前浏览器页签打开）。
                </p>
              </div>
            )}
          </section>

          {/* 2. 输出位置与文件名 */}
          <section className="space-y-2.5 border-t border-dashed border-white/[0.08] pt-3">
            <div className="text-[11px] font-medium uppercase tracking-wider text-muted">
              2 · 输出文件与保存位置
            </div>
            {exportRange && (
              <div className="space-y-1">
                <span className="block text-[11px] text-secondary">导出时间范围</span>
                <div className="grid h-7 grid-cols-2 gap-0.5 rounded-[4px] bg-[#181818] p-0.5">
                  <button
                    type="button"
                    disabled={isExporting}
                    onClick={() => setUseExportRange(true)}
                    className={`rounded-[3px] font-mono text-[11px] transition-colors ${
                      useExportRange
                        ? "bg-[#333333] font-medium text-[#FFFFFF]"
                        : "text-secondary hover:text-primary"
                    }`}
                  >
                    选中区间 ({exportRange.start.toFixed(1)}s–{exportRange.end.toFixed(1)}s)
                  </button>
                  <button
                    type="button"
                    disabled={isExporting}
                    onClick={() => setUseExportRange(false)}
                    className={`rounded-[3px] text-[11px] transition-colors ${
                      !useExportRange
                        ? "bg-[#333333] font-medium text-[#FFFFFF]"
                        : "text-secondary hover:text-primary"
                    }`}
                  >
                    导出全片
                  </button>
                </div>
              </div>
            )}
            <div className="space-y-1">
              <label htmlFor="export-filename" className="block text-[11px] text-secondary">
                输出文件名
              </label>
              <input
                id="export-filename"
                type="text"
                disabled={isExporting}
                value={filename}
                onChange={(e) => setFilename(e.target.value)}
                placeholder={defaultFilename(script.project_id, exportSource)}
                className="h-7 w-full rounded-[4px] border border-white/[0.08] bg-[#181818] px-2.5 font-mono text-[12px] text-primary focus:border-white/25 focus:outline-none disabled:opacity-50"
              />
            </div>

            <div className="space-y-1.5">
              <label htmlFor="export-dir" className="block text-[11px] text-secondary">
                额外保存到本机目录（留空则仅保存在项目工作区）
              </label>
              <div className="flex items-center gap-1.5">
                <FolderOpen className="h-3.5 w-3.5 shrink-0 text-secondary" strokeWidth={1.5} />
                <input
                  id="export-dir"
                  type="text"
                  disabled={isExporting}
                  value={outputDir}
                  onChange={(e) => setOutputDir(e.target.value)}
                  placeholder={
                    dirOptions
                      ? `${dirOptions.workspace_dir}${dirOptions.workspace_dir.includes("\\") ? "\\" : "/"}${script.project_id}`
                      : "留空使用项目工作区，或点下方快捷目录 / 输入本机绝对路径"
                  }
                  className="h-7 min-w-0 flex-1 rounded-[4px] border border-white/[0.08] bg-[#181818] px-2.5 font-mono text-[11px] text-primary placeholder:text-muted focus:border-white/25 focus:outline-none disabled:opacity-50"
                />
              </div>
              <div className="flex flex-wrap gap-1.5 pt-0.5">
                <button
                  type="button"
                  disabled={isExporting}
                  onClick={() => setOutputDir("")}
                  className={`rounded-[3px] border px-2 py-0.5 text-[11px] transition-colors ${
                    outputDir.trim() === ""
                      ? "border-white/20 bg-[#333333] text-primary"
                      : "border-white/[0.08] bg-[#2A2A2A] text-secondary hover:text-primary"
                  }`}
                >
                  项目工作区
                </button>
                {dirOptions?.suggested_dirs.map((dir) => (
                  <button
                    key={dir.path}
                    type="button"
                    disabled={isExporting}
                    onClick={() => setOutputDir(dir.path)}
                    title={dir.path}
                    className={`rounded-[3px] border px-2 py-0.5 text-[11px] transition-colors ${
                      outputDir.trim() === dir.path
                        ? "border-white/20 bg-[#333333] text-primary"
                        : "border-white/[0.08] bg-[#2A2A2A] text-secondary hover:text-primary"
                    }`}
                  >
                    {dir.label}
                  </button>
                ))}
              </div>
            </div>
          </section>

          {/* 3. 字幕与画面编码 */}
          <section className="space-y-2.5 border-t border-dashed border-white/[0.08] pt-3">
            <div className="text-[11px] font-medium uppercase tracking-wider text-muted">
              3 · ASS 字幕与画面编码
            </div>

            {!isAudioWav && (!isStageMp4 || !hasStageCanvasSubtitle) && (
              <div className="space-y-1">
                <span className="block text-[11px] text-secondary">烧录 ASS 硬字幕到画面</span>
                <div className="grid h-7 grid-cols-4 gap-0.5 rounded-[4px] bg-[#181818] p-0.5">
                  {burnOptions.map((opt) => {
                    const currentVal = isStageMp4
                      ? stageBurnSubtitles
                      : pipelineConfig.burnSubtitles;
                    const active = currentVal === opt.id;
                    return (
                      <button
                        key={opt.id}
                        type="button"
                        disabled={isExporting}
                        onClick={() =>
                          isStageMp4
                            ? setStageBurnSubtitles(opt.id)
                            : updatePipelineConfig({ burnSubtitles: opt.id })
                        }
                        className={`rounded-[3px] text-[11px] transition-colors ${
                          active
                            ? "bg-[#333333] font-medium text-[#FFFFFF]"
                            : "text-secondary hover:text-primary"
                        }`}
                      >
                        {opt.label}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            {isStageMp4 && hasStageCanvasSubtitle && (
              <p className="rounded-[3px] bg-[#181818] px-2.5 py-1.5 text-[11px] text-secondary">
                已启用舞台 Canvas 字幕，自动去重不再重复烧录 FFmpeg ASS 硬字幕（仍可同步导出外挂
                .ass）。
              </p>
            )}

            <div className="space-y-1">
              <span className="block text-[11px] text-secondary">同步导出外挂 ASS 字幕文件</span>
              <div className="grid h-7 grid-cols-4 gap-0.5 rounded-[4px] bg-[#181818] p-0.5">
                {sidecarOptions.map((opt) => {
                  const active = sidecar === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      disabled={isExporting}
                      onClick={() => setSidecar(opt.id)}
                      className={`rounded-[3px] text-[11px] transition-colors ${
                        active
                          ? "bg-[#333333] font-medium text-[#FFFFFF]"
                          : "text-secondary hover:text-primary"
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </div>

            {!isAudioWav && (!isStageMp4 || !hasStageAiBadge) && (
              <label className="flex cursor-pointer items-center justify-between gap-2 pt-0.5 text-[11px] text-primary">
                <span>烧录“AI 合成语音”合规角标水印</span>
                <input
                  type="checkbox"
                  disabled={isExporting}
                  checked={pipelineConfig.burnWatermark}
                  onChange={(e) => updatePipelineConfig({ burnWatermark: e.target.checked })}
                  className="h-3.5 w-3.5"
                />
              </label>
            )}

            <p className="rounded-[3px] bg-[#181818] px-2.5 py-1.5 font-mono text-[11px] text-secondary">
              {isAudioWav
                ? "当前选择纯音频导出，将混音导出立体声 WAV。"
                : isStageMp4
                  ? `编码策略：2.5D 舞台 ${stageDims.width}×${stageDims.height} @ ${stageFps}fps → H.264 (NVENC/libx264) + 192k AAC。`
                  : needsReencode
                    ? "编码策略：单次重编码（自动启用硬件加速或 libx264），同时烧录已选滤镜。"
                    : "编码策略：视频流直拷贝 (-c:v copy)，秒级无损封装。"}
            </p>
          </section>

          {/* 4. 混音与四轨平衡 */}
          <section className="space-y-2 border-t border-dashed border-white/[0.08] pt-3">
            <div className="text-[11px] font-medium uppercase tracking-wider text-muted">
              4 · 混音与闪避参数
            </div>

            <div className="flex items-center gap-2 text-[11px]">
              <span className="w-16 shrink-0 text-secondary">伴奏主音量</span>
              <input
                aria-label="导出伴奏主音量"
                type="range"
                disabled={isExporting}
                min={0}
                max={2}
                step={0.05}
                value={script.media.bgm_volume}
                onChange={(e) => updateBgmVolume(Number(e.target.value))}
                className="min-w-0 flex-1"
              />
              <span className="w-10 shrink-0 text-right font-mono tabular-nums text-primary">
                {Math.round(script.media.bgm_volume * 100)}%
              </span>
            </div>

            {stems &&
              stemControls.map((item) => {
                const value = stemVolumes[item.key] ?? 1;
                return (
                  <div key={item.key} className="flex items-center gap-2 text-[11px]">
                    <span className="w-16 shrink-0 text-secondary">{item.label}轨</span>
                    <input
                      aria-label={`导出${item.label}轨音量`}
                      type="range"
                      disabled={isExporting}
                      min={0}
                      max={2}
                      step={0.05}
                      value={value}
                      onChange={(e) => updateStemVolume(item.key, Number(e.target.value))}
                      className="min-w-0 flex-1"
                    />
                    <span className="w-10 shrink-0 text-right font-mono tabular-nums text-secondary">
                      {Math.round(value * 100)}%
                    </span>
                  </div>
                );
              })}

            <label className="flex cursor-pointer items-center justify-between gap-2 pt-0.5 text-[11px] text-primary">
              <span>人声出现时自动闪避背景音乐</span>
              <input
                type="checkbox"
                disabled={isExporting}
                checked={autoDucking}
                onChange={(e) => updateAutoDucking(e.target.checked)}
                className="h-3.5 w-3.5"
              />
            </label>
          </section>

          {/* 虚拟舞台逐帧导出实时进度 */}
          {isExporting && isStageMp4 && stageProgress && (
            <div className="space-y-1.5 rounded-[4px] border border-white/[0.1] bg-[#181818] p-3">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-primary">{stageProgress.message}</span>
                <span className="font-mono tabular-nums text-secondary">
                  {stageProgress.percent}%
                  {stageProgress.etaSeconds !== null
                    ? ` · ${formatEta(stageProgress.etaSeconds)}`
                    : ""}
                </span>
              </div>
              <div className="h-1.5 overflow-hidden rounded-[2px] bg-[#2A2A2A]">
                <div
                  className="h-full bg-[#A3A3A3] transition-all duration-150"
                  style={{ width: `${stageProgress.percent}%` }}
                />
              </div>
            </div>
          )}

          {/* 错误与导出结果 */}
          {errorMsg && (
            <div className="rounded-[4px] border border-[#C95252]/40 bg-[#C95252]/10 px-3 py-2 text-[11px] text-status-error">
              {errorMsg}
            </div>
          )}

          {result && (
            <div className="space-y-2 rounded-[4px] border border-[#4FA882]/40 bg-[#181818] p-3">
              <div className="flex items-center gap-1.5 text-[12px] font-medium text-status-ready">
                <CheckCircle2 className="h-4 w-4" strokeWidth={1.5} />
                <span>导出完成（{result.duration.toFixed(1)}s）</span>
              </div>
              <div className="space-y-1 font-mono text-[11px] text-secondary">
                <div className="break-all">
                  成片路径：<span className="text-primary">{result.saved_path}</span>
                </div>
                {result.subtitle_saved_path && (
                  <div className="break-all">
                    字幕路径：<span className="text-primary">{result.subtitle_saved_path}</span>
                  </div>
                )}
              </div>
              <div className="flex flex-wrap gap-2 pt-1">
                <button
                  type="button"
                  onClick={() =>
                    void handleSaveAs(
                      getCacheBustedUrl(result.output_video, exportStamp) ?? result.output_video,
                      result.output_video.split("/").pop() || "output.mp4",
                    )
                  }
                  className="flex h-7 items-center gap-1.5 rounded-[4px] bg-[#3A6EA5] px-2.5 text-[11px] font-medium text-[#FFFFFF] hover:bg-[#467DB8]"
                >
                  <Download className="h-3.5 w-3.5" strokeWidth={1.5} />
                  <span>另存为 / 下载成片</span>
                </button>
                <a
                  href={getCacheBustedUrl(result.output_video, exportStamp) ?? result.output_video}
                  target="_blank"
                  rel="noreferrer"
                  className="flex h-7 items-center gap-1 rounded-[4px] border border-white/[0.08] bg-[#2C2C2C] px-2.5 text-[11px] text-primary hover:bg-[#363636]"
                >
                  <ExternalLink className="h-3 w-3" strokeWidth={1.5} />
                  <span>打开预览</span>
                </a>
                {result.subtitle_url ? (
                  <a
                    href={
                      getCacheBustedUrl(result.subtitle_url, exportStamp) ?? result.subtitle_url
                    }
                    download={result.subtitle_url.split("/").pop() || "subtitles.ass"}
                    className="flex h-7 items-center rounded-[4px] border border-white/[0.08] bg-[#2C2C2C] px-2.5 text-[11px] text-primary hover:bg-[#363636]"
                  >
                    下载同名字幕 (.ass)
                  </a>
                ) : (
                  <a
                    href={getSubtitlesUrl(script.project_id, "bilingual")}
                    download={`${script.project_id}_bilingual.ass`}
                    className="flex h-7 items-center rounded-[4px] border border-white/[0.08] bg-[#2C2C2C] px-2.5 text-[11px] text-primary hover:bg-[#363636]"
                  >
                    下载双语 ASS
                  </a>
                )}
              </div>
            </div>
          )}
        </div>

        {/* 底部按钮 */}
        <div className="flex shrink-0 items-center justify-end gap-2 border-t border-white/[0.06] bg-[#1C1C1C] px-4 py-2.5">
          {isExporting && isStageMp4 ? (
            <button
              type="button"
              onClick={handleCancelStageExport}
              className="flex h-7 items-center gap-1 rounded-[4px] border border-[#C95252]/50 bg-[#2C2C2C] px-3 text-[12px] text-[#E4E4E4] hover:bg-[#3A2222]"
            >
              <Square className="h-3 w-3" strokeWidth={1.6} />
              <span>取消导出</span>
            </button>
          ) : (
            <button
              type="button"
              disabled={isExporting}
              onClick={onClose}
              className="h-7 rounded-[4px] border border-white/[0.08] bg-[#2C2C2C] px-3 text-[12px] text-primary transition-colors hover:bg-[#363636] disabled:opacity-40"
            >
              {result ? "完成" : "取消"}
            </button>
          )}
          <button
            type="button"
            disabled={isExporting}
            onClick={() => void handleConfirmExport()}
            className="flex h-7 items-center gap-1.5 rounded-[4px] bg-[#3A6EA5] px-3.5 text-[12px] font-medium text-[#FFFFFF] transition-colors hover:bg-[#467DB8] disabled:opacity-50"
          >
            <Download className="h-3.5 w-3.5" strokeWidth={1.5} />
            <span>
              {isExporting
                ? isStageMp4
                  ? "逐帧渲染导出中..."
                  : "导出处理中..."
                : result
                  ? "重新导出"
                  : isStageMp4
                    ? "导出舞台 MP4"
                    : "开始导出"}
            </span>
          </button>
        </div>
      </div>
    </div>
  );
};
