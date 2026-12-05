import type React from "react";
import { Suspense, lazy, useEffect } from "react";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { TimelinePR } from "./components/TimelinePR";
import { VideoPreview } from "./components/VideoPreview";
import { LeftIconRail } from "./components/layout/LeftIconRail";
import { ResizableSplit } from "./components/layout/ResizableSplit";
import { TopMenuBar } from "./components/layout/TopMenuBar";
import { WelcomeCanvas } from "./components/layout/WelcomeCanvas";
import { ConfirmDialogHost, confirmAction } from "./components/modals/ConfirmDialog";
import { ShortcutsModal, useShortcutsModal } from "./components/modals/ShortcutsModal";
import { AssetBinPanel } from "./components/panels/AssetBinPanel";
import { EditingRightPanel } from "./components/panels/EditingRightPanel";
import { PipelineLogsPanel } from "./components/panels/NodeInspectorPanel";
import { PipelineGraph } from "./components/workflow/PipelineGraph";
import { useProjectStore } from "./store/useProjectStore";
import { useWorkflowStore } from "./store/useWorkflowStore";

const VirtualStage = lazy(() =>
  import("./components/stage/VirtualStage").then((m) => ({ default: m.VirtualStage })),
);

export const App: React.FC = () => {
  const script = useProjectStore((s) => s.script);
  const isPlaying = useProjectStore((s) => s.isPlaying);
  const previewMode = useProjectStore((s) => s.previewMode);
  const initWorkspace = useProjectStore((s) => s.initWorkspace);
  const stepSegment = useProjectStore((s) => s.stepSegment);
  const setIsPlaying = useProjectStore((s) => s.setIsPlaying);

  const workspacePreset = useWorkflowStore((s) => s.workspacePreset);

  // 启动时仅探活后端与拉取项目列表，绝不自动载入样例
  useEffect(() => {
    void initWorkspace();
  }, [initWorkspace]);

  // 项目打开/切换时，从后端恢复统一活动时间线并保持 SSE 实时续传——
  // 关闭前端或退出项目后重新进来，仍能看到解析/翻译/合成/微调跑到哪了。
  const projectId = script?.project_id ?? null;
  const syncActivityFromBackend = useWorkflowStore((s) => s.syncActivityFromBackend);
  useEffect(() => {
    if (!projectId) return;
    let disposed = false;
    let cleanup: (() => void) | undefined;
    void syncActivityFromBackend(projectId).then((dispose) => {
      if (disposed) dispose();
      else cleanup = dispose;
    });
    return () => {
      disposed = true;
      cleanup?.();
    };
  }, [projectId, syncActivityFromBackend]);

  // 播放驱动循环（钳位 dt 避免切标签页回来瞬间跳飞）
  useEffect(() => {
    if (!isPlaying) {
      return;
    }
    let lastTs = performance.now();
    let rafId = 0;

    const tick = (now: number) => {
      const dt = Math.min(0.1, Math.max(0, (now - lastTs) / 1000));
      lastTs = now;
      const state = useProjectStore.getState();
      const segMaxEnd = state.script?.segments.reduce((acc, seg) => Math.max(acc, seg.end), 0) ?? 0;
      const duration = Math.max(state.script?.media.duration ?? 18.5, segMaxEnd);

      // 单句循环模式：到达选中片段末尾时无缝回弹到片段开头
      if (state.loopSegment && state.selectedSegmentId !== null && state.script) {
        const loopSeg = state.script.segments.find((seg) => seg.id === state.selectedSegmentId);
        if (loopSeg && loopSeg.end > loopSeg.start + 0.05) {
          const nextTime = state.currentTime + dt;
          if (nextTime >= loopSeg.end || nextTime < loopSeg.start) {
            state.setCurrentTime(loopSeg.start);
          } else {
            state.setCurrentTime(nextTime);
          }
          rafId = requestAnimationFrame(tick);
          return;
        }
      }

      const nextTime = state.currentTime + dt;
      if (nextTime >= duration) {
        state.setCurrentTime(0);
        state.setIsPlaying(false);
        return;
      }
      state.setCurrentTime(nextTime);
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying]);

  // 未保存编辑、导出或管线运行中时拦截浏览器刷新/关闭
  useEffect(() => {
    const onBeforeUnload = (e: BeforeUnloadEvent) => {
      const { isDirty, isExporting } = useProjectStore.getState();
      const running = useWorkflowStore.getState().isPipelineRunning;
      if (isDirty || isExporting || running) {
        e.preventDefault();
        e.returnValue = "";
      }
    };
    window.addEventListener("beforeunload", onBeforeUnload);
    return () => window.removeEventListener("beforeunload", onBeforeUnload);
  }, []);

  // 全局快捷键：Ctrl/Cmd+S 保存，Ctrl/Cmd+Z 撤销，Ctrl/Cmd+Shift+Z / Y 重做，
  // Space 播放/暂停，← / → 切换片段，A 原声对比，L 循环，B 分割，I / O 设选区，= / - 缩放，Delete 删除，? 速查
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName;
      const isEditingText =
        tag === "INPUT" ||
        tag === "TEXTAREA" ||
        tag === "SELECT" ||
        Boolean(target?.isContentEditable);

      const openModals = document.querySelectorAll("dialog[open], [aria-modal='true']");

      if (
        !isEditingText &&
        !(e.ctrlKey || e.metaKey || e.altKey) &&
        (e.key === "?" || (e.shiftKey && e.code === "Slash"))
      ) {
        if (e.repeat) return;
        const shortcutsOpen = useShortcutsModal.getState().open;
        if (openModals.length === 0 || (shortcutsOpen && openModals.length === 1)) {
          e.preventDefault();
          useShortcutsModal.getState().toggle();
        }
        return;
      }

      if (openModals.length > 0) {
        return;
      }

      const state = useProjectStore.getState();
      if (!state.script) {
        return;
      }
      const busy =
        state.isLoading ||
        state.isSynthesizing ||
        state.isExporting ||
        useWorkflowStore.getState().isPipelineRunning;
      const mod = e.ctrlKey || e.metaKey;
      const lowerKey = e.key.toLowerCase();
      if (mod && lowerKey === "s") {
        e.preventDefault();
        if (!busy) {
          void state.saveProjectScript();
        }
        return;
      }
      if (isEditingText) {
        return;
      }
      if (mod && lowerKey === "z") {
        e.preventDefault();
        if (busy) {
          return;
        }
        if (e.shiftKey) {
          state.redo();
        } else {
          state.undo();
        }
        return;
      }
      if (mod && !e.shiftKey && lowerKey === "y") {
        e.preventDefault();
        if (!busy) {
          state.redo();
        }
        return;
      }
      if (mod || e.altKey || useWorkflowStore.getState().workspacePreset !== "editing") {
        return;
      }

      if (e.code === "Space") {
        if (e.repeat) return;
        e.preventDefault();
        setIsPlaying(!state.isPlaying);
      } else if (e.code === "ArrowLeft") {
        e.preventDefault();
        stepSegment(-1);
      } else if (e.code === "ArrowRight") {
        e.preventDefault();
        stepSegment(1);
      } else if (lowerKey === "a") {
        if (e.repeat) return;
        e.preventDefault();
        state.togglePreviewOriginal();
      } else if (lowerKey === "l") {
        if (e.repeat) return;
        if (state.selectedSegmentId !== null) {
          e.preventDefault();
          state.toggleLoopSegment();
        }
      } else if (lowerKey === "b") {
        if (e.repeat) return;
        if (!busy && state.selectedSegmentId !== null) {
          e.preventDefault();
          state.splitSegment(state.selectedSegmentId, state.currentTime);
        }
      } else if (lowerKey === "i") {
        if (e.repeat) return;
        e.preventDefault();
        const segMax = state.script.segments.reduce((acc, seg) => Math.max(acc, seg.end), 0);
        const total = Math.max(1, state.script.media.duration ?? 30, segMax);
        const nextStart = state.currentTime;
        const nextEnd =
          state.dubbingRange && state.dubbingRange.end > nextStart + 0.2
            ? state.dubbingRange.end
            : Math.min(total, nextStart + 20);
        state.setDubbingRange({ start: nextStart, end: nextEnd });
      } else if (lowerKey === "o") {
        if (e.repeat) return;
        e.preventDefault();
        const nextEnd = state.currentTime;
        const nextStart =
          state.dubbingRange && state.dubbingRange.start < nextEnd - 0.2
            ? state.dubbingRange.start
            : Math.max(0, nextEnd - 20);
        state.setDubbingRange({ start: nextStart, end: Math.max(nextStart + 0.2, nextEnd) });
      } else if (e.key === "=" || e.key === "+") {
        e.preventDefault();
        state.setTimelineZoom(state.timelineZoom + (state.timelineZoom < 24 ? 4 : 15));
      } else if (e.key === "-") {
        e.preventDefault();
        state.setTimelineZoom(state.timelineZoom - (state.timelineZoom <= 24 ? 4 : 15));
      } else if (e.key === "Delete" || e.key === "Backspace") {
        if (e.repeat || busy) {
          return;
        }
        if (state.selectedSegmentIds.length > 1) {
          e.preventDefault();
          const targetProjectId = state.script.project_id;
          const idsToDelete = [...state.selectedSegmentIds];
          void confirmAction({
            title: `删除选中的 ${idsToDelete.length} 条片段？`,
            message: "删除后可通过 Ctrl+Z 撤销恢复。",
            confirmLabel: "删除所选",
            tone: "danger",
          }).then((ok) => {
            if (!ok) return;
            const latest = useProjectStore.getState();
            const stillBusy =
              latest.isLoading ||
              latest.isSynthesizing ||
              latest.isExporting ||
              useWorkflowStore.getState().isPipelineRunning;
            if (!stillBusy && latest.script?.project_id === targetProjectId) {
              latest.deleteSegments(idsToDelete);
            }
          });
        } else if (state.selectedSegmentId !== null) {
          e.preventDefault();
          state.deleteSegment(state.selectedSegmentId);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [setIsPlaying, stepSegment]);

  const renderMainBody = () => {
    if (workspacePreset === "workflow") {
      return (
        <ResizableSplit
          direction="horizontal"
          storageKey="split:workflow"
          initialSize={76}
          minSize={55}
          maxSize={88}
          className="h-full flex-1"
          first={<PipelineGraph />}
          second={<PipelineLogsPanel />}
        />
      );
    }

    if (!script) {
      return <WelcomeCanvas />;
    }

    const inStageMode = previewMode === "stage";
    return (
      <div className="flex min-h-0 flex-1 gap-[2px] overflow-hidden bg-[#121212]">
        <LeftIconRail />
        <AssetBinPanel />

        <div className="min-w-0 flex-1">
          <ResizableSplit
            direction="vertical"
            storageKey={inStageMode ? "split:stage-v" : "split:editing-v"}
            initialSize={inStageMode ? 68 : 65}
            minSize={inStageMode ? 50 : 46}
            maxSize={80}
            className="h-full"
            first={
              <ResizableSplit
                direction="horizontal"
                storageKey={inStageMode ? "split:stage-h" : "split:editing-h"}
                initialSize={inStageMode ? 74 : 63}
                minSize={inStageMode ? 55 : 45}
                maxSize={inStageMode ? 85 : 78}
                className="h-full"
                first={
                  previewMode === "stage" ? (
                    <ErrorBoundary
                      compact
                      title="虚拟舞台加载或渲染失败"
                      fallbackActionLabel="切回视频预览"
                      onFallbackAction={() => useProjectStore.getState().setPreviewMode("video")}
                    >
                      <Suspense
                        fallback={
                          <div className="flex h-full items-center justify-center bg-[#181818] text-[12px] text-secondary">
                            正在加载虚拟舞台...
                          </div>
                        }
                      >
                        <VirtualStage />
                      </Suspense>
                    </ErrorBoundary>
                  ) : (
                    <VideoPreview />
                  )
                }
                second={<EditingRightPanel />}
              />
            }
            second={<TimelinePR />}
          />
        </div>
      </div>
    );
  };

  return (
    <div className="flex h-screen flex-col gap-[2px] overflow-hidden bg-[#121212] text-primary">
      <TopMenuBar />
      <main className="flex min-h-0 flex-1 overflow-hidden">{renderMainBody()}</main>
      <ConfirmDialogHost />
      <ShortcutsModal />
    </div>
  );
};

export default App;
