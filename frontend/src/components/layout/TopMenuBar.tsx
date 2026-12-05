import { useQuery } from "@tanstack/react-query";
import {
  Clapperboard,
  Cpu,
  Download,
  Film,
  Keyboard,
  Loader2,
  Mic,
  Pencil,
  Play,
  Redo2,
  RefreshCw,
  Save,
  Settings,
  Undo2,
  Workflow,
  X,
} from "lucide-react";
import type React from "react";
import { useCallback, useEffect, useRef, useState } from "react";
import { type GpuDevice, checkHealth, fetchGpuStatus } from "../../services/api";
import { useProjectStore } from "../../store/useProjectStore";
import { useWorkflowStore } from "../../store/useWorkflowStore";
import { type WorkspacePreset, pipelineNodeHint, pipelineStartForNode } from "../../types/workflow";
import { SettingsPage } from "../SettingsPage";
import { ExportModal } from "../modals/ExportModal";
import { useShortcutsModal } from "../modals/ShortcutsModal";
import { PipelineRunControls } from "../workflow/PipelineRunControls";
import { RenameProjectControl } from "./RenameProjectControl";

const PRESET_OPTIONS: Array<{
  id: WorkspacePreset;
  label: string;
  icon: React.ReactNode;
}> = [
  {
    id: "editing",
    label: "剪辑",
    icon: <Film className="h-3.5 w-3.5" strokeWidth={1.5} />,
  },
  {
    id: "workflow",
    label: "节点流",
    icon: <Workflow className="h-3.5 w-3.5" strokeWidth={1.5} />,
  },
];

const STAGE_STATUS_LABELS: Record<string, string> = {
  parse: "解析中",
  translate: "翻译中",
  synthesize: "合成中",
  finetune: "微调中",
  qa: "质检中",
  segment: "重切中",
  export: "导出中",
  verify: "校验中",
  analyze: "分析中",
};

function formatGpuCompact(gpu: GpuDevice): string {
  return `${(gpu.used_mib / 1024).toFixed(1)}/${(gpu.total_mib / 1024).toFixed(1)}G`;
}

/**
 * 紧凑 36px Premiere 风格顶部主控栏（去文字冗余，图标 + 关键计数优先）。
 */
export const TopMenuBar: React.FC = () => {
  const script = useProjectStore((s) => s.script);
  const backendStatus = useProjectStore((s) => s.backendStatus);
  const gpuBusy = useProjectStore((s) => s.gpuBusy);
  const error = useProjectStore((s) => s.error);
  const lastSyncMessage = useProjectStore((s) => s.lastSyncMessage);
  const isDirty = useProjectStore((s) => s.isDirty);
  const isLoading = useProjectStore((s) => s.isLoading);
  const isSynthesizing = useProjectStore((s) => s.isSynthesizing);
  const isExporting = useProjectStore((s) => s.isExporting);
  const exportRange = useProjectStore((s) => s.exportRange);
  const previewMode = useProjectStore((s) => s.previewMode);
  const setPreviewMode = useProjectStore((s) => s.setPreviewMode);
  const canUndo = useProjectStore((s) => s.pastScripts.length > 0);
  const canRedo = useProjectStore((s) => s.futureScripts.length > 0);
  const initWorkspace = useProjectStore((s) => s.initWorkspace);
  const saveProjectScript = useProjectStore((s) => s.saveProjectScript);
  const synthesizeSegment = useProjectStore((s) => s.synthesizeSegment);
  const undo = useProjectStore((s) => s.undo);
  const redo = useProjectStore((s) => s.redo);
  const clearError = useProjectStore((s) => s.clearError);
  const clearSyncMessage = useProjectStore((s) => s.clearSyncMessage);
  const setGpuBusy = useProjectStore((s) => s.setGpuBusy);

  const workspacePreset = useWorkflowStore((s) => s.workspacePreset);
  const setWorkspacePreset = useWorkflowStore((s) => s.setWorkspacePreset);
  const setRightTab = useWorkflowStore((s) => s.setRightTab);
  const activityRunningStage = useWorkflowStore((s) => s.activityRunningStage);
  const isPipelineRunning = useWorkflowStore((s) => s.isPipelineRunning);
  const runPipeline = useWorkflowStore((s) => s.runPipeline);
  const selectedNodeId = useWorkflowStore((s) => s.selectedNodeId);
  const selectedTitle = useWorkflowStore(
    (s) => s.nodes.find((node) => node.id === s.selectedNodeId)?.data.title,
  );
  const startStep = pipelineStartForNode(selectedNodeId);
  const appendLog = useWorkflowStore((s) => s.appendLog);

  const [settingsOpen, setSettingsOpen] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const [actionToast, setActionToast] = useState<string | null>(null);
  const [renamingProject, setRenamingProject] = useState(false);
  const toastTimerRef = useRef<number | null>(null);

  const showToast = useCallback((msg: string, durationMs = 3500) => {
    setActionToast(msg);
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current);
    }
    toastTimerRef.current = window.setTimeout(() => {
      setActionToast(null);
      toastTimerRef.current = null;
    }, durationMs);
  }, []);

  useEffect(() => {
    return () => {
      if (toastTimerRef.current !== null) {
        window.clearTimeout(toastTimerRef.current);
      }
    };
  }, []);

  // 自动将 store 的操作提示（保存、撤销/重做、删除、重连等）以轻量 toast 呈现并自动消退
  useEffect(() => {
    if (!lastSyncMessage) {
      return;
    }
    showToast(lastSyncMessage, 3200);
    clearSyncMessage();
  }, [clearSyncMessage, lastSyncMessage, showToast]);

  const { data: gpuData } = useQuery({
    queryKey: ["gpu-status"],
    queryFn: ({ signal }) => fetchGpuStatus(signal),
    enabled: backendStatus === "online",
    refetchInterval: 3000,
    retry: false,
  });

  // 当后端启动探测时 gpuBusy 为 true，自动轮询 /api/health 直到 GPU 锁释放，避免永久卡死
  useQuery({
    queryKey: ["health-busy-watch"],
    queryFn: async () => {
      const res = await checkHealth();
      if (!res.busy && useProjectStore.getState().gpuBusy) {
        setGpuBusy(false);
      }
      return res;
    },
    enabled: backendStatus === "online" && gpuBusy,
    refetchInterval: 3000,
    staleTime: 0,
    gcTime: 0,
    retry: false,
  });

  const gpus = gpuData?.devices ?? [];
  const primaryGpu = gpus[0];
  const gpuTitle = gpus.length
    ? gpus.map((gpu) => `${gpu.name} · ${formatGpuCompact(gpu)}`).join("\n")
    : "显存监控不可用";

  const statusColor =
    backendStatus === "online"
      ? "bg-status-ready"
      : backendStatus === "connecting"
        ? "bg-secondary animate-pulse"
        : "bg-status-warning";

  const statusTitle =
    backendStatus === "online"
      ? "后端已连接"
      : backendStatus === "connecting"
        ? "连接中..."
        : "离线模式";

  const pendingCount = script
    ? script.segments.filter((seg) => !seg.keep_original && seg.status !== "ready").length
    : 0;

  const handleBatchSynthesize = async () => {
    if (!script || isSynthesizing || isExporting) {
      return;
    }
    showToast("配音中...", 60_000);
    const ids =
      pendingCount === 0
        ? script.segments.filter((seg) => !seg.keep_original).map((seg) => seg.id)
        : undefined;
    const res = await synthesizeSegment(ids);
    showToast(res.message, 4000);
    if (res.issues?.length) {
      res.issues.forEach((issue) => appendLog("env_tts", issue, "warn"));
    } else {
      appendLog("env_tts", res.message, res.simulated ? "warn" : "success");
    }
  };

  return (
    <header className="flex h-9 shrink-0 items-center justify-between bg-[#222222] px-3 text-[12px]">
      <div className="flex items-center gap-2">
        <div className="flex items-center gap-1.5 text-[13px] font-medium text-primary">
          <Clapperboard className="h-4 w-4 text-secondary" strokeWidth={1.5} />
          <span>StageTTS</span>
        </div>

        <span title={statusTitle} className={`h-1.5 w-1.5 shrink-0 rounded-full ${statusColor}`} />

        {backendStatus === "offline" && (
          <button
            type="button"
            onClick={() => void initWorkspace()}
            title="重新探测并连接后端服务"
            className="flex h-6 items-center gap-1 rounded-[4px] border border-status-warning/35 bg-status-warning/10 px-1.5 text-[11px] text-status-warning transition-colors hover:bg-status-warning/20"
          >
            <RefreshCw className="h-3 w-3" strokeWidth={1.5} />
            <span>重连</span>
          </button>
        )}

        {script && (
          <>
            {renamingProject ? (
              <RenameProjectControl
                projectId={script.project_id}
                onClose={() => setRenamingProject(false)}
                disabled={isLoading || isSynthesizing || isExporting || isPipelineRunning}
              />
            ) : (
              <button
                type="button"
                onClick={() => setRenamingProject(true)}
                disabled={isLoading || isSynthesizing || isExporting || isPipelineRunning}
                title="重命名项目（同时重命名项目文件夹）"
                aria-label="重命名项目"
                className="flex h-6 items-center gap-1.5 rounded-[4px] bg-white/[0.04] px-2 font-mono tabular-nums text-[11px] text-secondary transition-colors hover:bg-white/[0.08] hover:text-primary disabled:opacity-50"
              >
                {script.project_id}
                <Pencil className="h-3 w-3" strokeWidth={1.5} />
              </button>
            )}
            <button
              type="button"
              disabled={isLoading || isSynthesizing || isExporting || isPipelineRunning}
              onClick={() => void saveProjectScript()}
              title="保存 (Ctrl+S)"
              aria-label="保存"
              className="relative flex h-7 w-7 items-center justify-center rounded-[4px] border border-white/[0.08] bg-[#2C2C2C] text-primary transition-colors hover:bg-[#363636] disabled:opacity-50"
            >
              <Save className="h-3.5 w-3.5 text-secondary" strokeWidth={1.5} />
              {isDirty && (
                <span className="absolute right-1 top-1 h-1.5 w-1.5 rounded-full bg-status-warning" />
              )}
            </button>
            <div className="flex items-center gap-0.5 rounded-[4px] bg-[#181818] p-0.5">
              <button
                type="button"
                disabled={
                  !canUndo || isLoading || isSynthesizing || isExporting || isPipelineRunning
                }
                onClick={() => undo()}
                title="撤销 (Ctrl+Z)"
                aria-label="撤销"
                className="flex h-6 w-6 items-center justify-center rounded-[3px] text-secondary transition-colors hover:bg-[#333333] hover:text-primary disabled:opacity-35"
              >
                <Undo2 className="h-3.5 w-3.5" strokeWidth={1.5} />
              </button>
              <button
                type="button"
                disabled={
                  !canRedo || isLoading || isSynthesizing || isExporting || isPipelineRunning
                }
                onClick={() => redo()}
                title="重做 (Ctrl+Shift+Z)"
                aria-label="重做"
                className="flex h-6 w-6 items-center justify-center rounded-[3px] text-secondary transition-colors hover:bg-[#333333] hover:text-primary disabled:opacity-35"
              >
                <Redo2 className="h-3.5 w-3.5" strokeWidth={1.5} />
              </button>
            </div>
          </>
        )}
      </div>

      <div className="flex items-center gap-1.5">
        <nav
          aria-label="工作区模式"
          className="flex items-center gap-0.5 rounded-[4px] bg-[#181818] p-0.5"
        >
          {PRESET_OPTIONS.map((preset) => {
            const active = workspacePreset === preset.id;
            return (
              <button
                key={preset.id}
                type="button"
                onClick={() => setWorkspacePreset(preset.id)}
                className={`flex h-6 items-center gap-1.5 rounded-[3px] px-3 text-[12px] font-medium transition-colors ${
                  active ? "bg-[#333333] text-[#FFFFFF]" : "text-secondary hover:text-primary"
                }`}
              >
                {preset.icon}
                <span>{preset.label}</span>
              </button>
            );
          })}
        </nav>

        <button
          type="button"
          onClick={() => {
            if (workspacePreset !== "editing") {
              setWorkspacePreset("editing");
              setPreviewMode("stage");
              return;
            }
            setPreviewMode(previewMode === "stage" ? "video" : "stage");
          }}
          title={
            workspacePreset === "editing" && previewMode === "stage"
              ? "切换回视频预览"
              : "切换到虚拟舞台"
          }
          className={`flex h-6 items-center gap-1.5 rounded-[4px] px-2.5 text-[12px] font-medium transition-colors ${
            workspacePreset === "editing" && previewMode === "stage"
              ? "bg-[#333333] text-[#FFFFFF]"
              : "bg-[#1a1a1a] text-secondary hover:text-primary"
          }`}
        >
          <Clapperboard className="h-3.5 w-3.5" strokeWidth={1.5} />
          <span>虚拟舞台</span>
        </button>
      </div>

      <div className="flex items-center gap-1.5">
        {script && activityRunningStage && (
          <button
            type="button"
            onClick={() => {
              if (workspacePreset === "editing") {
                setRightTab("logs");
              }
            }}
            title="点击查看实时运行日志"
            className="flex h-6 shrink-0 items-center gap-1 rounded-[4px] border border-status-warning/35 bg-status-warning/10 px-2 text-[11px] text-status-warning transition-colors hover:bg-status-warning/20"
          >
            <Loader2 className="h-3 w-3 animate-spin" strokeWidth={1.6} />
            <span>{STAGE_STATUS_LABELS[activityRunningStage] ?? activityRunningStage}</span>
          </button>
        )}

        {script && error ? (
          <span
            role="alert"
            title={error}
            className="flex h-6 max-w-60 items-center gap-1 rounded-[4px] border border-status-error/40 bg-status-error/15 px-2 text-[11px] text-status-error"
          >
            <span className="truncate">{error}</span>
            <button
              type="button"
              aria-label="关闭错误提示"
              onClick={clearError}
              className="shrink-0 text-status-error/80 hover:text-status-error"
            >
              <X className="h-3 w-3" strokeWidth={1.6} />
            </button>
          </span>
        ) : (
          actionToast && (
            <span
              role="status"
              title={actionToast}
              className="flex h-6 max-w-56 truncate items-center rounded-[4px] bg-white/[0.06] px-2 text-[11px] text-primary"
            >
              {actionToast}
            </span>
          )
        )}

        <div
          title={gpuTitle}
          className="hidden h-7 items-center gap-1 whitespace-nowrap rounded-[4px] bg-white/[0.04] px-2 font-mono tabular-nums text-[11px] text-secondary sm:flex"
        >
          <Cpu className="h-3.5 w-3.5 text-secondary" strokeWidth={1.5} />
          <span>{primaryGpu ? formatGpuCompact(primaryGpu) : "--"}</span>
        </div>

        <button
          type="button"
          onClick={() => useShortcutsModal.getState().toggle()}
          title="快捷键与时间轴手势 (?)"
          aria-label="快捷键"
          className="flex h-7 w-7 items-center justify-center rounded-[4px] text-secondary hover:bg-white/5 hover:text-primary"
        >
          <Keyboard className="h-3.5 w-3.5" strokeWidth={1.5} />
        </button>

        <button
          type="button"
          onClick={() => setSettingsOpen(true)}
          title="设置"
          aria-label="设置"
          className="flex h-7 w-7 items-center justify-center rounded-[4px] text-secondary hover:bg-white/5 hover:text-primary"
        >
          <Settings className="h-3.5 w-3.5" strokeWidth={1.5} />
        </button>
        {settingsOpen && <SettingsPage onClose={() => setSettingsOpen(false)} />}

        {workspacePreset !== "workflow" && <PipelineRunControls />}

        {workspacePreset === "workflow" ? (
          <button
            type="button"
            disabled={isPipelineRunning || isExporting || !startStep}
            title={startStep ? `从「${selectedTitle}」运行` : pipelineNodeHint(selectedNodeId)}
            onClick={() => void runPipeline({ parseOnly: false })}
            className="flex h-7 items-center gap-1.5 whitespace-nowrap rounded-[4px] bg-[#3A6EA5] px-3 text-[12px] font-medium text-[#FFFFFF] transition-colors hover:bg-[#467DB8] disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" strokeWidth={1.5} />
            <span>{isPipelineRunning ? "运行中" : startStep ? "运行" : "选节点"}</span>
          </button>
        ) : (
          script && (
            <>
              {script.segments.length > 0 && (
                <button
                  type="button"
                  disabled={isSynthesizing || isExporting || isLoading || isPipelineRunning}
                  onClick={() => void handleBatchSynthesize()}
                  title="批量合成待配音片段"
                  className="flex h-7 items-center gap-1.5 whitespace-nowrap rounded-[4px] border border-white/[0.1] bg-[#2C2C2C] px-2.5 text-[12px] font-medium text-primary transition-colors hover:bg-[#363636] disabled:opacity-50"
                >
                  <Mic className="h-3.5 w-3.5 text-secondary" strokeWidth={1.5} />
                  <span>
                    {isSynthesizing
                      ? "配音中"
                      : pendingCount > 0
                        ? `配音 (${pendingCount})`
                        : "配音"}
                  </span>
                </button>
              )}
              <button
                type="button"
                disabled={
                  script.segments.length === 0 ||
                  isExporting ||
                  isSynthesizing ||
                  isLoading ||
                  isPipelineRunning
                }
                onClick={() => setExportOpen(true)}
                title={
                  script.segments.length === 0
                    ? "请先解析媒体或新增台词片段"
                    : exportRange
                      ? `打开导出设置（当前选区 ${exportRange.start.toFixed(1)}s–${exportRange.end.toFixed(1)}s）`
                      : "打开导出设置与成片渲染"
                }
                className="flex h-7 items-center gap-1.5 whitespace-nowrap rounded-[4px] bg-[#3A6EA5] px-2.5 text-[12px] font-medium text-[#FFFFFF] transition-colors hover:bg-[#467DB8] disabled:opacity-50"
              >
                <Download className="h-3.5 w-3.5" strokeWidth={1.5} />
                <span>{isExporting ? "导出中" : exportRange ? "导出选区" : "导出"}</span>
              </button>
              <ExportModal
                open={exportOpen}
                onClose={() => setExportOpen(false)}
                onExportSuccess={(msg) => showToast(msg, 4000)}
              />
            </>
          )
        )}
      </div>
    </header>
  );
};
