import {
  AlertCircle,
  ChevronLeft,
  ChevronRight,
  GitMerge,
  Maximize2,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  Scissors,
  Trash2,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import type React from "react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";
import { reRefineProject } from "../services/api";
import {
  type SegmentFilterMode,
  getCacheBustedUrl,
  useProjectStore,
} from "../store/useProjectStore";
import { useThemeStore } from "../store/useThemeStore";
import { useWorkflowStore } from "../store/useWorkflowStore";
import type { EmotionType } from "../types/script";
import { isSegmentConfirmableReview, isSegmentNeedsReview } from "../utils/segmentReview";
import { normalizeSpeakerColor } from "../utils/speakerColor";
import { isSegmentOverflow, isSegmentTooShort } from "../utils/synthesisIssues";
import { DubbingRange } from "./DubbingRange";
import { confirmAction } from "./modals/ConfirmDialog";
import { BatchSelectionBar } from "./timeline/BatchSelectionBar";
import { ClipContextMenu } from "./timeline/ClipContextMenu";
import {
  StageCueInlineEditor,
  StageCueTrackHeader,
  StageCueTrackLane,
  createStageCueAtTime,
} from "./timeline/StageCueTrack";
import { TimelineOverviewBar } from "./timeline/TimelineOverviewBar";

type DragHUD =
  | {
      kind: "clip";
      segmentId: number;
      edge: "start" | "end" | "move";
      time: number;
      endTime?: number;
      duration: number;
      overlaps?: boolean;
      rolling?: boolean;
      snapTime?: number | null;
    }
  | {
      kind: "scrub";
      time: number;
    }
  | {
      kind: "range";
      start: number;
      end: number;
    };

function formatShortTime(sec: number): string {
  const safe = Math.max(0, sec);
  const mins = Math.floor(safe / 60);
  const secs = (safe % 60).toFixed(1).padStart(4, "0");
  return `${String(mins).padStart(2, "0")}:${secs}`;
}

function formatRulerTick(sec: number): string {
  if (sec < 60) return `${sec}s`;
  const mins = Math.floor(sec / 60);
  const rem = sec % 60;
  return `${mins}:${String(rem).padStart(2, "0")}`;
}

const EMOTION_LABELS: Record<EmotionType, string> = {
  neutral: "平淡",
  angry: "愤怒",
  happy: "喜悦",
  sad: "悲伤",
  whisper: "低语",
};

const CANVAS_PADDING_LEFT_PX = 10; // matches pl-2.5
const AUTO_SCROLL_EDGE_PX = 40;
const VIRTUAL_OVERSCAN_PX = 400;

/** 独立订阅 currentTime 的紧凑时间码读数，避免 60fps 播放驱动整个时间轴重渲染 */
const TimelineTimecodeReadout: React.FC<{ mediaDuration: number }> = ({ mediaDuration }) => {
  const currentTime = useProjectStore((s) => s.currentTime);
  return (
    <span className="truncate font-mono tabular-nums text-[11px] text-secondary">
      <span className="text-primary">{formatShortTime(currentTime)}</span> /{" "}
      {formatShortTime(mediaDuration)}
    </span>
  );
};

/** 独立订阅 currentTime/isPlaying 的播放头与自动滚屏跟随组件 */
const TimelinePlayhead: React.FC<{
  timelineZoom: number;
  scrollContainerRef: React.RefObject<HTMLDivElement>;
  onScrubStart: (e: React.PointerEvent<HTMLElement>) => void;
}> = ({ timelineZoom, scrollContainerRef, onScrubStart }) => {
  const currentTime = useProjectStore((s) => s.currentTime);
  const isPlaying = useProjectStore((s) => s.isPlaying);

  useEffect(() => {
    if (!isPlaying) {
      return;
    }
    const el = scrollContainerRef.current;
    if (!el) {
      return;
    }
    const playheadX = currentTime * timelineZoom;
    if (playheadX < el.scrollLeft + 24 || playheadX > el.scrollLeft + el.clientWidth - 48) {
      el.scrollLeft = Math.max(0, playheadX - el.clientWidth * 0.3);
    }
  }, [currentTime, isPlaying, scrollContainerRef, timelineZoom]);

  return (
    <div
      style={{ transform: `translate3d(${currentTime * timelineZoom}px, 0, 0)` }}
      className="pointer-events-none absolute bottom-0 left-0 top-0 z-20 w-[1.5px] bg-[#D94A4A] will-change-transform"
    >
      <div
        onPointerDown={onScrubStart}
        title="拖动播放头"
        className="pointer-events-auto -ml-[6px] flex h-3.5 w-[13px] cursor-ew-resize touch-none items-start justify-center"
      >
        <div className="h-2 w-[9px] rounded-b-[1px] bg-[#D94A4A]" />
      </div>
    </div>
  );
};

/**
 * 3 轨 Premiere 风格单色时间轴（5px 短刻度 + 极淡垂直虚线网格 + 纯色块片段）。
 * 支持：标尺/播放头拖拽 Scrubbing、中键拖拽与滚轮横向滚动、Ctrl/Alt+滚轮缩放、
 * 片段平移/修边（含磁吸与边缘自动滚动）、配音选区边界直接拖拽以及长视频视口虚拟化。
 */
export const TimelinePR: React.FC = () => {
  const script = useProjectStore((s) => s.script);
  const selectedSegmentId = useProjectStore((s) => s.selectedSegmentId);
  const selectedSegmentIds = useProjectStore((s) => s.selectedSegmentIds);
  const dubbingRange = useProjectStore((s) => s.dubbingRange);
  const exportRange = useProjectStore((s) => s.exportRange);
  const timelineZoom = useProjectStore((s) => s.timelineZoom);
  const segmentFilter = useProjectStore((s) => s.segmentFilter);
  const focusRequestVersion = useProjectStore((s) => s.focusRequestVersion);
  const backendStatus = useProjectStore((s) => s.backendStatus);
  const trackStates = useProjectStore((s) => s.trackStates);
  const mediaVersion = useProjectStore((s) => s.mediaVersion);
  const previewMode = useProjectStore((s) => s.previewMode);
  const isLoading = useProjectStore((s) => s.isLoading);
  const isSynthesizing = useProjectStore((s) => s.isSynthesizing);
  const isExporting = useProjectStore((s) => s.isExporting);
  const pipelineRunning = useWorkflowStore((s) => s.isPipelineRunning);
  const selectNode = useWorkflowStore((s) => s.selectNode);
  const runPipeline = useWorkflowStore((s) => s.runPipeline);
  const setRightTab = useWorkflowStore((s) => s.setRightTab);
  const editsDisabled = isLoading || isSynthesizing || isExporting || pipelineRunning;

  const selectSegment = useProjectStore((s) => s.selectSegment);
  const toggleSelectSegment = useProjectStore((s) => s.toggleSelectSegment);
  const focusSegment = useProjectStore((s) => s.focusSegment);
  const setCurrentTime = useProjectStore((s) => s.setCurrentTime);
  const setIsPlaying = useProjectStore((s) => s.setIsPlaying);
  const setTimelineZoom = useProjectStore((s) => s.setTimelineZoom);
  const setSegmentFilter = useProjectStore((s) => s.setSegmentFilter);
  const setDubbingRange = useProjectStore((s) => s.setDubbingRange);
  const toggleTrackState = useProjectStore((s) => s.toggleTrackState);
  const synthesizeSegment = useProjectStore((s) => s.synthesizeSegment);
  const clearDubbing = useProjectStore((s) => s.clearDubbing);
  const commitHistoryCheckpoint = useProjectStore((s) => s.commitHistoryCheckpoint);
  const updateSegmentLocal = useProjectStore((s) => s.updateSegmentLocal);
  const batchUpdateSegmentsLocal = useProjectStore((s) => s.batchUpdateSegmentsLocal);
  const splitSegment = useProjectStore((s) => s.splitSegment);
  const mergeSegmentWithNext = useProjectStore((s) => s.mergeSegmentWithNext);
  const addSegment = useProjectStore((s) => s.addSegment);
  const deleteSegment = useProjectStore((s) => s.deleteSegment);
  const confirmAllPendingReviews = useProjectStore((s) => s.confirmAllPendingReviews);
  const ensureStageInitialized = useProjectStore((s) => s.ensureStageInitialized);
  const upsertStageCue = useProjectStore((s) => s.upsertStageCue);
  const deleteStageCue = useProjectStore((s) => s.deleteStageCue);
  const theme = useThemeStore((s) => s.theme);

  const outerBodyRef = useRef<HTMLDivElement>(null);
  const waveContainerRef = useRef<HTMLDivElement>(null);
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const trackCanvasRef = useRef<HTMLDivElement>(null);
  const activeDragCleanupRef = useRef<(() => void) | null>(null);
  const justDraggedRef = useRef(false);
  const [waveReady, setWaveReady] = useState(false);
  const [stageTrackCollapsed, setStageTrackCollapsed] = useState(false);
  const [selectedStageCueId, setSelectedStageCueId] = useState<string | null>(null);
  const [isPanning, setIsPanning] = useState(false);
  const [reRefining, setReRefining] = useState(false);
  const [reRefineNote, setReRefineNote] = useState("");
  const [dragInfo, setDragInfo] = useState<DragHUD | null>(null);
  const [contextMenu, setContextMenu] = useState<{
    x: number;
    y: number;
    segmentId: number;
  } | null>(null);
  const [viewportWindow, setViewportWindow] = useState<{ left: number; width: number }>({
    left: 0,
    width: 1600,
  });
  const [rawViewport, setRawViewport] = useState<{ left: number; width: number }>({
    left: 0,
    width: 800,
  });

  const maxSegmentEnd = useMemo(() => {
    if (!script?.segments.length) return 0;
    return Math.max(...script.segments.map((seg) => seg.end));
  }, [script?.segments]);

  const showStageTrack = Boolean(
    script && (previewMode === "stage" || script.mode === "virtual_stage" || script.stage),
  );
  const activeStage = script?.stage ?? null;
  const selectedStageCue = useMemo(
    () => activeStage?.cues.find((item) => item.id === selectedStageCueId) ?? null,
    [activeStage, selectedStageCueId],
  );

  // 选中舞台编排节点时按 Delete 快捷删除（不误删台词片段）
  useEffect(() => {
    if (!selectedStageCueId || editsDisabled) {
      return;
    }
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      const tag = target?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target?.isContentEditable) {
        return;
      }
      if (event.key === "Delete" || event.key === "Backspace") {
        event.preventDefault();
        event.stopPropagation();
        deleteStageCue(selectedStageCueId);
        setSelectedStageCueId(null);
      } else if (event.key === "Escape") {
        setSelectedStageCueId(null);
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [selectedStageCueId, editsDisabled, deleteStageCue]);

  const mediaDuration = useMemo(() => {
    const raw = script?.media.duration;
    if (raw && Number.isFinite(raw) && raw > 0) return raw;
    return Math.max(10, maxSegmentEnd || 18.5);
  }, [script?.media.duration, maxSegmentEnd]);

  const timelineDuration = Math.max(10, mediaDuration, maxSegmentEnd);
  const maxEditableTime = Math.max(mediaDuration, maxSegmentEnd);
  const trackWidthPx = Math.max(760, Math.ceil(timelineDuration * timelineZoom) + 80);

  const vocalsSrc = useMemo(
    () => getCacheBustedUrl(script?.media.vocals_wav, mediaVersion),
    [script?.media.vocals_wav, mediaVersion],
  );

  useEffect(() => {
    const container = waveContainerRef.current;
    setWaveReady(false);
    if (!container || !vocalsSrc) {
      return;
    }
    let destroyed = false;
    let ws: WaveSurfer | null = null;
    try {
      ws = WaveSurfer.create({
        container,
        height: 44,
        waveColor: theme === "light" ? "#C7C6C3" : "#6E7681",
        progressColor: theme === "light" ? "#787774" : "#B0B8C1",
        cursorWidth: 0,
        interact: false,
        normalize: true,
      });
      ws.on("ready", () => {
        if (!destroyed) {
          setWaveReady(true);
        }
      });
      ws.on("error", () => {
        if (!destroyed) {
          setWaveReady(false);
        }
      });
      void ws.load(vocalsSrc).catch(() => {
        if (!destroyed) {
          setWaveReady(false);
        }
      });
    } catch {
      // ignore offline audio fallback
    }
    return () => {
      if (!destroyed && ws) {
        destroyed = true;
        ws.destroy();
      }
    };
  }, [vocalsSrc, theme]);

  // 滚轮交互：Ctrl/Cmd/Alt + 滚轮缩放；Shift+滚轮或无纵向溢出时普通滚轮横向滚动时间轴
  useEffect(() => {
    const el = scrollContainerRef.current;
    if (!el) {
      return;
    }
    let pendingZoomRaf = 0;
    let pendingScrollLeft: number | null = null;
    const onWheel = (e: WheelEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) {
        e.preventDefault();
        const state = useProjectStore.getState();
        const oldZoom = state.timelineZoom;
        const step = oldZoom <= 24 ? 4 : 12;
        const delta = e.deltaY < 0 ? step : -step;
        const nextZoom = Math.max(6, Math.min(180, Math.round(oldZoom + delta)));
        if (nextZoom === oldZoom) {
          return;
        }
        const canvasRect = trackCanvasRef.current?.getBoundingClientRect();
        const elRect = el.getBoundingClientRect();
        const pointerOffsetInViewport = Math.max(
          0,
          e.clientX - elRect.left - CANVAS_PADDING_LEFT_PX,
        );
        const timeAtPointer =
          pendingScrollLeft !== null
            ? Math.max(0, (pendingScrollLeft + pointerOffsetInViewport) / oldZoom)
            : canvasRect
              ? Math.max(0, (e.clientX - canvasRect.left) / oldZoom)
              : Math.max(0, (el.scrollLeft + pointerOffsetInViewport) / oldZoom);
        const targetScrollLeft = Math.max(0, timeAtPointer * nextZoom - pointerOffsetInViewport);
        pendingScrollLeft = targetScrollLeft;
        state.setTimelineZoom(nextZoom);
        if (pendingZoomRaf) {
          cancelAnimationFrame(pendingZoomRaf);
        }
        pendingZoomRaf = requestAnimationFrame(() => {
          pendingZoomRaf = 0;
          if (pendingScrollLeft !== null) {
            el.scrollLeft = pendingScrollLeft;
            pendingScrollLeft = null;
          }
        });
        return;
      }

      const outer = outerBodyRef.current;
      const outerNeedsVerticalScroll = outer ? outer.scrollHeight > outer.clientHeight + 2 : false;
      const canHorizontalScroll = el.scrollWidth > el.clientWidth + 1;
      if (canHorizontalScroll && Math.abs(e.deltaY) > Math.abs(e.deltaX)) {
        if (e.shiftKey || !outerNeedsVerticalScroll) {
          e.preventDefault();
          const stepPx =
            e.deltaMode === 1
              ? e.deltaY * 16
              : e.deltaMode === 2
                ? e.deltaY * el.clientWidth
                : e.deltaY;
          el.scrollLeft += stepPx;
        }
      }
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => {
      if (pendingZoomRaf) {
        cancelAnimationFrame(pendingZoomRaf);
      }
      el.removeEventListener("wheel", onWheel);
    };
  }, []);

  // 组件卸载时清理未结束的拖拽窗口事件监听
  useEffect(() => {
    return () => {
      activeDragCleanupRef.current?.();
      activeDragCleanupRef.current = null;
    };
  }, []);

  const projectId = script?.project_id ?? null;

  // 切换项目或目标片段被删除时清除右键菜单，避免撤销/切项目后幽灵菜单复现
  useEffect(() => {
    setContextMenu((curr) => {
      if (!curr) return null;
      if (!script || script.project_id !== projectId) return null;
      return script.segments.some((item) => item.id === curr.segmentId) ? curr : null;
    });
  }, [projectId, script]);

  // 追踪水平视口窗口，仅渲染可视区域（含前后 overscan）内的标尺刻度与片段
  // biome-ignore lint/correctness/useExhaustiveDependencies: 切换项目或缩放改变轨道宽度时重新同步视口窗口
  useEffect(() => {
    const el = scrollContainerRef.current;
    if (!el) {
      return;
    }
    let rafId = 0;
    const syncViewport = () => {
      rafId = 0;
      const rawLeft = el.scrollLeft;
      const rawWidth = Math.max(200, el.clientWidth);
      setRawViewport((prev) =>
        Math.abs(prev.left - rawLeft) < 1 && Math.abs(prev.width - rawWidth) < 1
          ? prev
          : { left: rawLeft, width: rawWidth },
      );
      const nextLeft = Math.floor(rawLeft / 80) * 80;
      const nextWidth = Math.max(800, Math.ceil(rawWidth / 80) * 80);
      setViewportWindow((prev) =>
        prev.left === nextLeft && prev.width === nextWidth
          ? prev
          : { left: nextLeft, width: nextWidth },
      );
    };
    const scheduleSync = () => {
      if (rafId === 0) {
        rafId = requestAnimationFrame(syncViewport);
      }
    };
    syncViewport();
    el.addEventListener("scroll", scheduleSync, { passive: true });
    let ro: ResizeObserver | null = null;
    if (typeof ResizeObserver !== "undefined") {
      ro = new ResizeObserver(scheduleSync);
      ro.observe(el);
    }
    return () => {
      if (rafId !== 0) cancelAnimationFrame(rafId);
      el.removeEventListener("scroll", scheduleSync);
      ro?.disconnect();
    };
  }, [projectId, timelineZoom, trackWidthPx]);

  const visibleTimeRange = useMemo(() => {
    const startPx = Math.max(0, viewportWindow.left - VIRTUAL_OVERSCAN_PX);
    const endPx = viewportWindow.left + viewportWindow.width + VIRTUAL_OVERSCAN_PX;
    return {
      startSec: startPx / timelineZoom,
      endSec: endPx / timelineZoom,
    };
  }, [timelineZoom, viewportWindow]);

  const tickMarks = useMemo(() => {
    const step =
      timelineZoom >= 90
        ? 1
        : timelineZoom >= 54
          ? 2
          : timelineZoom >= 24
            ? 5
            : timelineZoom >= 12
              ? 10
              : 30;
    const firstTick = Math.max(0, Math.floor(visibleTimeRange.startSec / step) * step);
    const lastTick = Math.min(
      Math.ceil(timelineDuration),
      Math.ceil(visibleTimeRange.endSec / step) * step,
    );
    const marks: number[] = [];
    for (let t = firstTick; t <= lastTick; t += step) {
      marks.push(t);
    }
    return marks;
  }, [timelineDuration, timelineZoom, visibleTimeRange]);

  const fallbackWaveBars = useMemo(() => {
    const barCount = Math.min(240, Math.max(80, Math.round(mediaDuration * 4)));
    return Array.from({ length: barCount }).map((_, idx) => {
      const t = (idx / barCount) * mediaDuration;
      const inSeg = script?.segments.some((seg) => t >= seg.start && t <= seg.end);
      const amp = inSeg
        ? 0.35 + 0.6 * Math.abs(Math.sin(idx * 1.37) * Math.cos(idx * 0.43))
        : 0.08 + 0.08 * Math.abs(Math.sin(idx * 0.7));
      return {
        height: Math.round(amp * 34),
        active: Boolean(inSeg),
      };
    });
  }, [mediaDuration, script?.segments]);

  const clientXToRawTime = useCallback((clientX: number): number => {
    const canvas = trackCanvasRef.current;
    if (!canvas) return 0;
    const rect = canvas.getBoundingClientRect();
    const zoom = useProjectStore.getState().timelineZoom;
    return (clientX - rect.left) / zoom;
  }, []);

  const clientXToTime = useCallback(
    (clientX: number, maxBound = maxEditableTime): number => {
      return Math.max(0, Math.min(maxBound, clientXToRawTime(clientX)));
    },
    [clientXToRawTime, maxEditableTime],
  );

  /**
   * 统一拖拽驱动器：管理全局 pointermove/up/cancel/blur、userSelect、自定义光标，
   * 以及指针靠近时间轴视口左右边缘时的连续自动滚动。
   */
  const startTimelineDrag = useCallback(
    (options: {
      initialClientX: number;
      initialModifiers?: { ctrlKey: boolean; metaKey: boolean; shiftKey: boolean };
      cursor?: string;
      autoScroll?: boolean;
      onMove: (
        clientX: number,
        modifiers: { ctrlKey: boolean; metaKey: boolean; shiftKey: boolean },
      ) => void;
      onEnd?: () => void;
    }) => {
      activeDragCleanupRef.current?.();
      let lastClientX = options.initialClientX;
      let lastModifiers = options.initialModifiers ?? {
        ctrlKey: false,
        metaKey: false,
        shiftKey: false,
      };
      let rafId = 0;
      let ended = false;

      const prevUserSelect = document.body.style.userSelect;
      const prevCursor = document.body.style.cursor;
      document.body.style.userSelect = "none";
      if (options.cursor) {
        document.body.style.cursor = options.cursor;
      }

      const stepAutoScroll = () => {
        if (ended) return;
        const el = scrollContainerRef.current;
        if (el && options.autoScroll !== false) {
          const rect = el.getBoundingClientRect();
          let delta = 0;
          if (lastClientX < rect.left + AUTO_SCROLL_EDGE_PX) {
            const ratio = Math.min(
              1,
              (rect.left + AUTO_SCROLL_EDGE_PX - lastClientX) / AUTO_SCROLL_EDGE_PX,
            );
            delta = -Math.ceil(6 + ratio * 16);
          } else if (lastClientX > rect.right - AUTO_SCROLL_EDGE_PX) {
            const ratio = Math.min(
              1,
              (lastClientX - (rect.right - AUTO_SCROLL_EDGE_PX)) / AUTO_SCROLL_EDGE_PX,
            );
            delta = Math.ceil(6 + ratio * 16);
          }
          if (delta !== 0) {
            const prevLeft = el.scrollLeft;
            el.scrollLeft = Math.max(
              0,
              Math.min(el.scrollWidth - el.clientWidth, prevLeft + delta),
            );
            if (el.scrollLeft !== prevLeft) {
              options.onMove(lastClientX, lastModifiers);
            }
          }
        }
        rafId = requestAnimationFrame(stepAutoScroll);
      };

      const onPointerMove = (moveEvent: PointerEvent) => {
        lastClientX = moveEvent.clientX;
        lastModifiers = {
          ctrlKey: moveEvent.ctrlKey,
          metaKey: moveEvent.metaKey,
          shiftKey: moveEvent.shiftKey,
        };
        options.onMove(moveEvent.clientX, lastModifiers);
      };

      const cleanup = () => {
        if (ended) return;
        ended = true;
        cancelAnimationFrame(rafId);
        window.removeEventListener("pointermove", onPointerMove);
        window.removeEventListener("pointerup", cleanup);
        window.removeEventListener("pointercancel", cleanup);
        window.removeEventListener("blur", cleanup);
        document.body.style.userSelect = prevUserSelect;
        document.body.style.cursor = prevCursor;
        if (activeDragCleanupRef.current === cleanup) {
          activeDragCleanupRef.current = null;
        }
        options.onEnd?.();
        setDragInfo(null);
      };

      activeDragCleanupRef.current = cleanup;
      window.addEventListener("pointermove", onPointerMove);
      window.addEventListener("pointerup", cleanup);
      window.addEventListener("pointercancel", cleanup);
      window.addEventListener("blur", cleanup);
      if (options.autoScroll !== false) {
        rafId = requestAnimationFrame(stepAutoScroll);
      }
    },
    [],
  );

  const sortedSegments = useMemo(
    () => (script ? [...script.segments].sort((a, b) => a.start - b.start || a.id - b.id) : []),
    [script],
  );

  const pendingCount = useMemo(
    () =>
      script
        ? script.segments.filter((seg) => !seg.keep_original && seg.status !== "ready").length
        : 0,
    [script],
  );

  const readyDubCount = useMemo(
    () =>
      script
        ? script.segments.filter(
            (seg) => !seg.keep_original && (seg.status === "ready" || Boolean(seg.tts_wav)),
          ).length
        : 0,
    [script],
  );

  const pendingReviewCount = useMemo(
    () => (script ? script.segments.filter((seg) => isSegmentConfirmableReview(seg)).length : 0),
    [script],
  );

  // 仅在 focusRequestVersion 递增时将目标片段滚入可视区域，避免拖拽片段或滚轮缩放时反向抢夺视口
  const lastHandledFocusVersionRef = useRef(0);
  useEffect(() => {
    if (focusRequestVersion === 0 || focusRequestVersion === lastHandledFocusVersionRef.current) {
      return;
    }
    lastHandledFocusVersionRef.current = focusRequestVersion;
    const state = useProjectStore.getState();
    if (state.selectedSegmentId === null || !state.script) {
      return;
    }
    const el = scrollContainerRef.current;
    if (!el) return;
    const seg = state.script.segments.find((item) => item.id === state.selectedSegmentId);
    if (!seg) return;
    const zoom = state.timelineZoom;
    const clipStartPx = seg.start * zoom;
    const clipEndPx = seg.end * zoom;
    const viewStart = el.scrollLeft;
    const viewEnd = el.scrollLeft + el.clientWidth;
    if (clipStartPx < viewStart + 24 || clipEndPx > viewEnd - 36) {
      const clipCenterPx = ((seg.start + seg.end) / 2) * zoom;
      const targetLeft = Math.max(0, clipCenterPx - el.clientWidth * 0.4);
      el.scrollTo({ left: targetLeft, behavior: "smooth" });
    }
  }, [focusRequestVersion]);

  const matchesFilterFn = useCallback(
    (seg: NonNullable<typeof script>["segments"][number], filter: SegmentFilterMode) => {
      if (filter === "all") return true;
      if (filter === "review") return isSegmentNeedsReview(seg);
      if (filter === "pending") return !seg.keep_original && seg.status !== "ready";
      return seg.status === "error" || isSegmentOverflow(seg) || isSegmentTooShort(seg);
    },
    [],
  );

  const matchingFilteredSegments = useMemo(
    () => sortedSegments.filter((seg) => matchesFilterFn(seg, segmentFilter)),
    [matchesFilterFn, segmentFilter, sortedSegments],
  );

  const visibleSegments = useMemo(() => {
    if (!script) return [];
    const { startSec, endSec } = visibleTimeRange;
    return script.segments.filter(
      (seg) => seg.id === selectedSegmentId || (seg.end >= startSec && seg.start <= endSec),
    );
  }, [script, selectedSegmentId, visibleTimeRange]);

  if (!script) {
    return null;
  }

  const selectedSegment = script.segments.find((seg) => seg.id === selectedSegmentId) ?? null;

  const matchesFilter = (seg: (typeof script.segments)[number]) =>
    matchesFilterFn(seg, segmentFilter);

  const activeMatchIndex =
    selectedSegmentId !== null
      ? matchingFilteredSegments.findIndex((seg) => seg.id === selectedSegmentId)
      : -1;

  const stepFilteredMatch = (delta: -1 | 1) => {
    if (matchingFilteredSegments.length === 0) return;
    const nextIdx =
      activeMatchIndex === -1
        ? delta > 0
          ? 0
          : matchingFilteredSegments.length - 1
        : (activeMatchIndex + delta + matchingFilteredSegments.length) %
          matchingFilteredSegments.length;
    focusSegment(matchingFilteredSegments[nextIdx].id);
  };

  /** 中键或 Alt+左键拖动横向平移时间轴画布 */
  const beginCanvasPan = (e: React.PointerEvent<HTMLDivElement>) => {
    const el = scrollContainerRef.current;
    if (!el) return;
    if (e.button !== 1 && !(e.button === 0 && e.altKey)) return;
    e.preventDefault();
    e.stopPropagation();
    const originX = e.clientX;
    const originScrollLeft = el.scrollLeft;
    let moved = false;
    setIsPanning(true);
    startTimelineDrag({
      initialClientX: e.clientX,
      cursor: "grabbing",
      autoScroll: false,
      onMove: (clientX) => {
        if (Math.abs(clientX - originX) >= 4) {
          moved = true;
        }
        el.scrollLeft = Math.max(0, originScrollLeft - (clientX - originX));
      },
      onEnd: () => {
        setIsPanning(false);
        if (moved) {
          justDraggedRef.current = true;
          window.setTimeout(() => {
            justDraggedRef.current = false;
          }, 0);
        }
      },
    });
  };

  /** 标尺 / 播放头 / 轨道空白处按住拖动 Scrubbing */
  const beginPlayheadScrub = (e: React.PointerEvent<HTMLElement>) => {
    if (e.button !== 0 || e.altKey) {
      return;
    }
    e.preventDefault();
    e.stopPropagation();
    if (useProjectStore.getState().isPlaying) {
      setIsPlaying(false);
    }
    const seekAt = (clientX: number) => {
      const t = clientXToTime(clientX, maxEditableTime);
      setCurrentTime(t);
      setDragInfo({ kind: "scrub", time: t });
    };
    seekAt(e.clientX);
    startTimelineDrag({
      initialClientX: e.clientX,
      cursor: "ew-resize",
      onMove: (clientX) => seekAt(clientX),
    });
  };

  const snapToTimelineTargets = (
    raw: number,
    minAllowed: number,
    maxAllowed: number,
    snapTargets: number[],
    bypassSnap = false,
  ): { value: number; snappedTo: number | null } => {
    const quantized = Math.round(raw / 0.05) * 0.05;
    const clamped = Math.max(minAllowed, Math.min(maxAllowed, quantized));
    if (bypassSnap) {
      return { value: Number(clamped.toFixed(2)), snappedTo: null };
    }
    const zoom = useProjectStore.getState().timelineZoom;
    let best = clamped;
    let snappedTo: number | null = null;
    let bestDist = Math.min(0.15, 7 / Math.max(6, zoom));
    for (const target of snapTargets) {
      if (target < minAllowed || target > maxAllowed) continue;
      const dist = Math.abs(target - clamped);
      if (dist <= bestDist) {
        bestDist = dist;
        best = target;
        snappedTo = Number(target.toFixed(2));
      }
    }
    return { value: Number(best.toFixed(2)), snappedTo };
  };

  const hasOverlapWithOthers = (segId: number, start: number, end: number): boolean => {
    const latest = useProjectStore.getState().script?.segments ?? [];
    return latest.some(
      (other) => other.id !== segId && other.start < end - 0.01 && other.end > start + 0.01,
    );
  };

  const beginEdgeResize = (
    e: React.PointerEvent<HTMLDivElement>,
    seg: (typeof script.segments)[number],
    edge: "start" | "end",
  ) => {
    if (e.button !== 0 || e.altKey) return;
    e.stopPropagation();
    e.preventDefault();
    if (editsDisabled) {
      return;
    }
    const idx = sortedSegments.findIndex((item) => item.id === seg.id);
    const prevSeg = idx > 0 ? sortedSegments[idx - 1] : null;
    const nextSeg = idx >= 0 && idx < sortedSegments.length - 1 ? sortedSegments[idx + 1] : null;
    const prevEnd = prevSeg ? prevSeg.end : 0;
    const nextStart = nextSeg ? nextSeg.start : maxEditableTime;
    const touchingNeighbor =
      edge === "start" && prevSeg && Math.abs(prevSeg.end - seg.start) <= 0.08
        ? prevSeg
        : edge === "end" && nextSeg && Math.abs(nextSeg.start - seg.end) <= 0.08
          ? nextSeg
          : null;
    const minDuration = 0.2;
    const initialEdgeTime = edge === "start" ? seg.start : seg.end;
    const minAllowed = edge === "start" ? 0 : seg.start + minDuration;
    const maxAllowed =
      edge === "start" ? Math.max(0, seg.end - minDuration) : Math.max(seg.end, maxEditableTime);
    const grabOffset = clientXToRawTime(e.clientX) - initialEdgeTime;
    const snapPlayhead = useProjectStore.getState().currentTime;

    selectSegment(seg.id);
    let committed = false;
    setDragInfo({
      kind: "clip",
      segmentId: seg.id,
      edge,
      time: initialEdgeTime,
      duration: Number((seg.end - seg.start).toFixed(2)),
    });

    startTimelineDrag({
      initialClientX: e.clientX,
      initialModifiers: { ctrlKey: e.ctrlKey, metaKey: e.metaKey, shiftKey: e.shiftKey },
      cursor: "ew-resize",
      onMove: (clientX, modifiers) => {
        const rolling = Boolean(touchingNeighbor && (modifiers.ctrlKey || modifiers.metaKey));
        const effMin =
          rolling && edge === "start" && touchingNeighbor
            ? Math.max(minAllowed, touchingNeighbor.start + minDuration)
            : minAllowed;
        const effMax =
          rolling && edge === "end" && touchingNeighbor
            ? Math.min(maxAllowed, touchingNeighbor.end - minDuration)
            : maxAllowed;
        const rawTime = clientXToRawTime(clientX) - grabOffset;
        const { value: snapped, snappedTo } = snapToTimelineTargets(
          rawTime,
          effMin,
          effMax,
          [0, snapPlayhead, prevEnd, nextStart],
          modifiers.shiftKey,
        );
        if (!committed && snapped !== Number(initialEdgeTime.toFixed(2))) {
          commitHistoryCheckpoint();
          committed = true;
        }
        const nextStartTime = edge === "start" ? snapped : seg.start;
        const nextEndTime = edge === "end" ? snapped : seg.end;
        const nextDuration = Number((nextEndTime - nextStartTime).toFixed(2));
        setDragInfo({
          kind: "clip",
          segmentId: seg.id,
          edge,
          time: snapped,
          duration: nextDuration,
          rolling,
          snapTime: snappedTo,
          overlaps: rolling ? false : hasOverlapWithOthers(seg.id, nextStartTime, nextEndTime),
        });
        if (rolling && touchingNeighbor) {
          batchUpdateSegmentsLocal(
            edge === "start"
              ? [
                  { id: touchingNeighbor.id, end: snapped },
                  { id: seg.id, start: snapped },
                ]
              : [
                  { id: seg.id, end: snapped },
                  { id: touchingNeighbor.id, start: snapped },
                ],
            { skipHistory: true },
          );
        } else {
          updateSegmentLocal(
            edge === "start" ? { id: seg.id, start: snapped } : { id: seg.id, end: snapped },
            { skipHistory: true },
          );
        }
      },
      onEnd: () => {
        if (committed) {
          justDraggedRef.current = true;
          window.setTimeout(() => {
            justDraggedRef.current = false;
          }, 0);
        }
      },
    });
  };

  const beginClipMove = (
    e: React.PointerEvent<HTMLDivElement>,
    seg: (typeof script.segments)[number],
  ) => {
    if (e.button === 0 && !e.altKey && (e.shiftKey || e.ctrlKey || e.metaKey)) {
      e.stopPropagation();
      return;
    }
    if (e.button !== 0 || e.altKey) {
      return;
    }
    e.stopPropagation();
    if (editsDisabled) {
      return;
    }
    const idx = sortedSegments.findIndex((item) => item.id === seg.id);
    const prevEnd = idx > 0 ? sortedSegments[idx - 1].end : 0;
    const nextStartBound =
      idx >= 0 && idx < sortedSegments.length - 1 ? sortedSegments[idx + 1].start : maxEditableTime;
    const clipDuration = Number(Math.max(0.2, seg.end - seg.start).toFixed(2));
    const maxStart = Math.max(seg.start, maxEditableTime - clipDuration);
    const rawFlushNextStart = nextStartBound - clipDuration;
    const originX = e.clientX;
    const grabOffset = clientXToRawTime(e.clientX) - seg.start;
    const snapPlayhead = useProjectStore.getState().currentTime;
    let committed = false;

    startTimelineDrag({
      initialClientX: e.clientX,
      initialModifiers: { ctrlKey: e.ctrlKey, metaKey: e.metaKey, shiftKey: e.shiftKey },
      cursor: "grabbing",
      onMove: (clientX, modifiers) => {
        if (!committed && Math.abs(clientX - originX) < 4) {
          return;
        }
        const rawStart = clientXToRawTime(clientX) - grabOffset;
        const { value: nextStart, snappedTo } = snapToTimelineTargets(
          rawStart,
          0,
          maxStart,
          [0, snapPlayhead, prevEnd, rawFlushNextStart],
          modifiers.shiftKey,
        );
        const nextEnd = Number((nextStart + clipDuration).toFixed(2));
        if (!committed) {
          selectSegment(seg.id);
          commitHistoryCheckpoint();
          committed = true;
        }
        const visualSnapLine =
          snappedTo === null
            ? null
            : Math.abs(snappedTo - rawFlushNextStart) < 0.01
              ? nextStartBound
              : snappedTo;
        setDragInfo({
          kind: "clip",
          segmentId: seg.id,
          edge: "move",
          time: nextStart,
          endTime: nextEnd,
          duration: clipDuration,
          snapTime: visualSnapLine,
          overlaps: hasOverlapWithOthers(seg.id, nextStart, nextEnd),
        });
        updateSegmentLocal({ id: seg.id, start: nextStart, end: nextEnd }, { skipHistory: true });
      },
      onEnd: () => {
        if (committed) {
          justDraggedRef.current = true;
          window.setTimeout(() => {
            justDraggedRef.current = false;
          }, 0);
        }
      },
    });
  };

  /** 在时间轴上直接拖拽配音选区起止点或整体平移 */
  const beginDubbingRangeDrag = (
    e: React.PointerEvent<HTMLDivElement>,
    mode: "start" | "end" | "move",
  ) => {
    if (!dubbingRange || editsDisabled || e.button !== 0 || e.altKey) return;
    e.preventDefault();
    e.stopPropagation();
    const initial = { ...dubbingRange };
    const span = Math.max(0.2, initial.end - initial.start);
    const grabOffset = clientXToTime(e.clientX, maxEditableTime) - initial.start;

    startTimelineDrag({
      initialClientX: e.clientX,
      cursor: mode === "move" ? "grabbing" : "ew-resize",
      onMove: (clientX) => {
        const pointerTime = clientXToTime(clientX, maxEditableTime);
        let nextStart = initial.start;
        let nextEnd = initial.end;
        if (mode === "start") {
          nextStart = Math.max(0, Math.min(initial.end - 0.2, pointerTime));
        } else if (mode === "end") {
          nextEnd = Math.min(maxEditableTime, Math.max(initial.start + 0.2, pointerTime));
        } else {
          nextStart = Math.max(0, Math.min(maxEditableTime - span, pointerTime - grabOffset));
          nextEnd = Math.min(maxEditableTime, nextStart + span);
        }
        const rounded = {
          start: Number(nextStart.toFixed(2)),
          end: Number(nextEnd.toFixed(2)),
        };
        setDubbingRange(rounded);
        setDragInfo({ kind: "range", start: rounded.start, end: rounded.end });
      },
    });
  };

  return (
    <div className="flex h-full select-none flex-col bg-[#222222] text-[12px]">
      {/* 紧凑工具条（右侧留足 pr-4，避免 + 按钮贴边裁切） */}
      <div className="flex h-9 shrink-0 items-center justify-between gap-2 border-b border-white/[0.06] bg-[#222222] pl-3.5 pr-4">
        <div className="flex min-w-0 items-center gap-2">
          <span className="shrink-0 text-[13px] font-medium text-primary">时间轴</span>
          <TimelineTimecodeReadout mediaDuration={mediaDuration} />
          {dragInfo && (
            <span className="shrink-0 rounded-[3px] bg-[#181818] px-1.5 py-0.5 font-mono tabular-nums text-[10px] text-primary">
              {dragInfo.kind === "scrub" ? (
                `定位 ${formatShortTime(dragInfo.time)}`
              ) : dragInfo.kind === "range" ? (
                `选区 ${dragInfo.start.toFixed(2)}s–${dragInfo.end.toFixed(2)}s · ${(dragInfo.end - dragInfo.start).toFixed(2)}s`
              ) : (
                <>
                  #{dragInfo.segmentId}{" "}
                  {dragInfo.edge === "move"
                    ? `移动 ${dragInfo.time.toFixed(2)}s–${(dragInfo.endTime ?? dragInfo.time).toFixed(2)}s`
                    : `${dragInfo.edge === "start" ? "入点" : "出点"} ${dragInfo.time.toFixed(2)}s`}{" "}
                  · {dragInfo.duration.toFixed(2)}s
                  {dragInfo.rolling && <span className="ml-1 text-[#8BB5DE]">· 联动修边</span>}
                  {dragInfo.overlaps && <span className="ml-1 text-status-warning">· 重叠</span>}
                </>
              )}
            </span>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-1.5">
          <div className="flex items-center gap-0.5 rounded-[4px] bg-[#181818] p-0.5 text-[10px]">
            {(
              [
                { id: "all", label: "全部" },
                { id: "review", label: "待校对" },
                { id: "pending", label: "待合成" },
                { id: "issue", label: "异常" },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => {
                  setSegmentFilter(tab.id);
                  if (tab.id !== "all") {
                    const firstMatch = sortedSegments.find((seg) => matchesFilterFn(seg, tab.id));
                    if (firstMatch) focusSegment(firstMatch.id);
                  }
                }}
                className={`rounded-[3px] px-1.5 py-0.5 transition-colors ${
                  segmentFilter === tab.id
                    ? "bg-[#333333] text-[#FFFFFF]"
                    : "text-secondary hover:text-primary"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {segmentFilter !== "all" && (
            <div className="flex items-center gap-0.5 rounded-[4px] bg-[#181818] px-1 py-0.5 font-mono tabular-nums text-[10px] text-secondary">
              <button
                type="button"
                disabled={matchingFilteredSegments.length === 0}
                onClick={() => stepFilteredMatch(-1)}
                title="上一条匹配片段"
                className="flex h-5 w-4 items-center justify-center rounded-[2px] hover:bg-[#333333] hover:text-primary disabled:opacity-35"
              >
                <ChevronLeft className="h-3 w-3" strokeWidth={1.6} />
              </button>
              <span className="px-0.5">
                {matchingFilteredSegments.length === 0
                  ? "0/0"
                  : `${activeMatchIndex >= 0 ? activeMatchIndex + 1 : 0}/${matchingFilteredSegments.length}`}
              </span>
              <button
                type="button"
                disabled={matchingFilteredSegments.length === 0}
                onClick={() => stepFilteredMatch(1)}
                title="下一条匹配片段"
                className="flex h-5 w-4 items-center justify-center rounded-[2px] hover:bg-[#333333] hover:text-primary disabled:opacity-35"
              >
                <ChevronRight className="h-3 w-3" strokeWidth={1.6} />
              </button>
            </div>
          )}

          {pendingReviewCount > 0 && (
            <button
              type="button"
              disabled={editsDisabled}
              onClick={() => confirmAllPendingReviews()}
              title="一键确认全部待校对片段的边界、对齐与角色"
              className="flex h-7 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-[4px] border border-white/[0.08] bg-[#282828] px-2 py-1 text-[11px] text-primary transition-colors hover:bg-[#343434] disabled:opacity-45"
            >
              <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-[#D4933D]" />
              <span className="font-mono tabular-nums">全部确认 ({pendingReviewCount})</span>
            </button>
          )}

          <button
            type="button"
            disabled={editsDisabled || reRefining || !script}
            title="按最新声学切分算法重切本项目（保留原文与可复用译文，不重新解析媒体）"
            onClick={async () => {
              if (!script) return;
              const targetProjectId = script.project_id;
              const ok = await confirmAction({
                title: "重新切分项目？",
                message:
                  "将按最新声学切分算法重切本项目，保留原文与可复用译文；边界发生变化的片段将标记待重合成。",
                confirmLabel: "开始重切",
              });
              if (!ok) return;
              setReRefining(true);
              setReRefineNote("");
              try {
                const state = useProjectStore.getState();
                if (state.isDirty) await state.saveProjectScript();
                const res = await reRefineProject(targetProjectId);
                if (useProjectStore.getState().script?.project_id !== targetProjectId) {
                  return;
                }
                useProjectStore.getState().setScript(res.script);
                setReRefineNote(
                  `重切 ${res.before_count}→${res.after_count} 句，${res.invalidated_ids?.length ?? 0} 句待重合成${res.chained_timestamps ? "（已修正链式时间戳）" : ""}`,
                );
              } catch (err) {
                setReRefineNote(err instanceof Error ? err.message : "重切失败");
              } finally {
                setReRefining(false);
              }
            }}
            className="flex h-7 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-[4px] border border-white/[0.08] bg-[#282828] px-2 py-1 text-[11px] text-primary transition-colors hover:bg-[#343434] disabled:opacity-45"
          >
            <RefreshCw
              className={`h-3 w-3 ${reRefining ? "animate-spin" : ""}`}
              strokeWidth={1.5}
            />
            <span className="hidden sm:inline">{reRefining ? "重切中…" : "重新切分"}</span>
          </button>
          {reRefineNote && (
            <span className="max-w-44 truncate text-[10px] text-secondary" title={reRefineNote}>
              {reRefineNote}
            </span>
          )}

          <div className="flex items-center gap-1 rounded-[4px] bg-[#181818] p-0.5">
            <button
              type="button"
              disabled={editsDisabled}
              onClick={() => addSegment()}
              title="在播放头位置新增片段"
              className="flex h-6 items-center gap-1 rounded-[3px] px-1.5 text-[11px] text-secondary transition-colors hover:bg-[#333333] hover:text-primary disabled:opacity-35"
            >
              <Plus className="h-3 w-3" strokeWidth={1.5} />
              <span className="hidden sm:inline">新增</span>
            </button>
            <button
              type="button"
              disabled={
                editsDisabled ||
                !selectedSegment ||
                selectedSegment.end - selectedSegment.start < 0.4
              }
              onClick={() =>
                selectedSegment &&
                splitSegment(selectedSegment.id, useProjectStore.getState().currentTime)
              }
              title="分割选中片段（按播放头位置或中点）"
              className="flex h-6 items-center gap-1 rounded-[3px] px-1.5 text-[11px] text-secondary transition-colors hover:bg-[#333333] hover:text-primary disabled:opacity-35"
            >
              <Scissors className="h-3 w-3" strokeWidth={1.5} />
              <span className="hidden sm:inline">分割</span>
            </button>
            <button
              type="button"
              disabled={editsDisabled || !selectedSegment}
              onClick={() => selectedSegment && mergeSegmentWithNext(selectedSegment.id)}
              title="与下一个片段合并"
              className="flex h-6 items-center gap-1 rounded-[3px] px-1.5 text-[11px] text-secondary transition-colors hover:bg-[#333333] hover:text-primary disabled:opacity-35"
            >
              <GitMerge className="h-3 w-3" strokeWidth={1.5} />
              <span className="hidden md:inline">合并</span>
            </button>
            <button
              type="button"
              disabled={editsDisabled || !selectedSegment}
              onClick={() => selectedSegment && deleteSegment(selectedSegment.id)}
              title="删除选中片段"
              className="flex h-6 items-center gap-1 rounded-[3px] px-1.5 text-[11px] text-secondary transition-colors hover:bg-[#333333] hover:text-status-error disabled:opacity-35"
            >
              <Trash2 className="h-3 w-3" strokeWidth={1.5} />
            </button>
          </div>

          {/* 次操作按钮：#2C2C2C 灰底 + 极淡边框 + 6px #D4933D 琥珀色圆点 */}
          <button
            type="button"
            onClick={() => void synthesizeSegment()}
            disabled={editsDisabled}
            className="flex h-7 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-[4px] border border-white/[0.08] bg-[#2C2C2C] px-2.5 py-1 text-[11px] text-primary transition-colors hover:bg-[#363636] disabled:opacity-50"
          >
            <span
              className="h-1.5 w-1.5 shrink-0 rounded-full"
              style={{
                backgroundColor: pendingCount > 0 ? "#D4933D" : "#4FA882",
              }}
            />
            <span className="font-mono tabular-nums">
              {isSynthesizing
                ? "合成中..."
                : pendingCount > 0
                  ? `合成待处理 (${pendingCount})`
                  : "重合成待处理"}
            </span>
          </button>

          <button
            type="button"
            disabled={editsDisabled || readyDubCount === 0}
            title="清除全片已生成的配音音频并重置为待合成状态"
            onClick={async () => {
              const ok = await confirmAction({
                title: "清除全片配音？",
                message: `清除全片 ${readyDubCount} 条已生成的配音音频并重置为待合成状态？原片、译文与参考音均不受影响。`,
                confirmLabel: "清除配音",
                tone: "danger",
              });
              if (ok) void clearDubbing();
            }}
            className="flex h-7 shrink-0 items-center gap-1 whitespace-nowrap rounded-[4px] border border-white/[0.08] bg-[#262626] px-2 py-1 text-[11px] text-secondary transition-colors hover:bg-[#332727] hover:text-status-error disabled:opacity-40"
          >
            <RotateCcw className="h-3 w-3" strokeWidth={1.5} />
            <span>清除配音</span>
          </button>

          <div className="flex shrink-0 items-center gap-1">
            <button
              type="button"
              onClick={() => {
                const el = scrollContainerRef.current;
                const viewW = el ? Math.max(300, el.clientWidth - 40) : 800;
                const fitZoom = Math.max(6, Math.min(180, Math.floor(viewW / timelineDuration)));
                setTimelineZoom(fitZoom);
                if (el) el.scrollLeft = 0;
              }}
              className="flex h-6 w-6 shrink-0 items-center justify-center rounded-[4px] text-secondary transition-colors hover:bg-[#363636] hover:text-primary"
              title="缩放适配全片"
              aria-label="缩放适配全片"
            >
              <Maximize2 className="h-3 w-3" strokeWidth={1.5} />
            </button>
            <button
              type="button"
              onClick={() => setTimelineZoom(timelineZoom - (timelineZoom <= 24 ? 4 : 15))}
              className="flex h-6 w-6 shrink-0 items-center justify-center rounded-[4px] text-secondary transition-colors hover:bg-[#363636] hover:text-primary"
              title="缩小 (-)"
            >
              <ZoomOut className="h-3.5 w-3.5" strokeWidth={1.5} />
            </button>
            <input
              aria-label="时间轴缩放"
              type="range"
              min={6}
              max={180}
              step={2}
              value={timelineZoom}
              onChange={(e) => setTimelineZoom(Number(e.target.value))}
              className="w-20 shrink-0"
            />
            <button
              type="button"
              onClick={() => setTimelineZoom(timelineZoom + (timelineZoom < 24 ? 4 : 15))}
              className="flex h-6 w-6 shrink-0 items-center justify-center rounded-[4px] text-secondary transition-colors hover:bg-[#363636] hover:text-primary"
              title="放大 (=)"
            >
              <ZoomIn className="h-3.5 w-3.5" strokeWidth={1.5} />
            </button>
          </div>
        </div>
      </div>

      {/* 多选批量操作条 */}
      <BatchSelectionBar
        script={script}
        selectedIds={selectedSegmentIds}
        editsDisabled={editsDisabled}
      />

      {/* 全片迷你总览条 */}
      {script.segments.length > 0 && (
        <TimelineOverviewBar
          script={script}
          timelineDuration={timelineDuration}
          timelineZoom={timelineZoom}
          viewportLeftPx={rawViewport.left}
          viewportWidthPx={rawViewport.width}
          scrollContainerRef={scrollContainerRef}
        />
      )}

      {/* 3 轨主体 */}
      <div
        ref={outerBodyRef}
        className="flex min-h-0 flex-1 overflow-y-auto overflow-x-hidden bg-[#161616]"
      >
        {/* 左侧固定轨道头 (104px)，#222222 哑光灰，轨道间极弱 5% 分隔线 */}
        <div className="w-[104px] shrink-0 border-r border-white/[0.06] bg-[#222222]">
          {/* 标尺占位 (24px) */}
          <div className="h-6 border-b border-white/[0.05]" />

          {/* 视频 V1 (32px) */}
          <div className="flex h-8 items-center justify-between border-b border-white/[0.05] px-2.5">
            <span className="whitespace-nowrap text-[11px] font-medium text-secondary">
              视频 V1
            </span>
            <button
              type="button"
              title="静音原视频音轨"
              onClick={() => toggleTrackState("videoMuted")}
              className={`rounded-[3px] px-1 font-mono text-[10px] font-medium transition-colors ${
                trackStates.videoMuted
                  ? "bg-[#2C2C2C] text-status-error"
                  : "text-muted hover:text-primary"
              }`}
            >
              M
            </button>
          </div>

          {/* 配音 A1 (72px) */}
          <div className="flex h-[72px] items-center justify-between border-b border-white/[0.05] px-2.5">
            <span className="whitespace-nowrap text-[11px] font-medium text-secondary">
              配音 A1
            </span>
            <div className="flex gap-1">
              <button
                type="button"
                title="静音配音轨"
                onClick={() => toggleTrackState("dubMuted")}
                className={`rounded-[3px] px-1 font-mono text-[10px] font-medium transition-colors ${
                  trackStates.dubMuted
                    ? "bg-[#2C2C2C] text-status-error"
                    : "text-muted hover:text-primary"
                }`}
              >
                M
              </button>
              <button
                type="button"
                title="独奏配音轨"
                onClick={() => toggleTrackState("dubSolo")}
                className={`rounded-[3px] px-1 font-mono text-[10px] font-medium transition-colors ${
                  trackStates.dubSolo
                    ? "bg-[#2C2C2C] text-status-warning"
                    : "text-muted hover:text-primary"
                }`}
              >
                S
              </button>
            </div>
          </div>

          {/* 波形 / BGM A2 (56px) */}
          <div className="flex h-14 flex-col justify-center gap-0.5 px-2.5">
            <div className="flex items-center justify-between">
              <span className="truncate whitespace-nowrap text-[11px] font-medium text-secondary">
                原声/BGM
              </span>
              <div className="flex shrink-0 gap-1">
                <button
                  type="button"
                  title="静音原声"
                  onClick={() => toggleTrackState("vocalsMuted")}
                  className={`rounded-[3px] px-1 font-mono text-[10px] font-medium transition-colors ${
                    trackStates.vocalsMuted
                      ? "bg-[#2C2C2C] text-status-error"
                      : "text-muted hover:text-primary"
                  }`}
                >
                  M
                </button>
                <button
                  type="button"
                  title="静音伴奏 (BGM)"
                  onClick={() => toggleTrackState("bgmMuted")}
                  className={`rounded-[3px] px-1 font-mono text-[10px] font-medium transition-colors ${
                    trackStates.bgmMuted
                      ? "bg-[#2C2C2C] text-status-error"
                      : "text-muted hover:text-primary"
                  }`}
                >
                  B
                </button>
              </div>
            </div>
            <span className="font-mono tabular-nums text-[10px] text-muted">
              伴奏 {Math.round(script.media.bgm_volume * 100)}%
            </span>
          </div>

          {/* 可折叠舞台编排轨 S1 轨道头 */}
          {showStageTrack && (
            <StageCueTrackHeader
              collapsed={stageTrackCollapsed}
              cueCount={activeStage?.cues.length ?? 0}
              editsDisabled={editsDisabled}
              onToggleCollapse={() => setStageTrackCollapsed((v) => !v)}
              onInsertCue={(kind) => {
                const ensured = activeStage ?? ensureStageInitialized();
                if (!ensured) return;
                const created = createStageCueAtTime(
                  kind,
                  useProjectStore.getState().currentTime,
                  ensured,
                );
                upsertStageCue(created);
                setStageTrackCollapsed(false);
                setSelectedStageCueId(created.id);
              }}
            />
          )}
        </div>

        {/* 右侧可滚动轨道画布（#161616 深灰井） */}
        <div
          ref={scrollContainerRef}
          onPointerDown={beginCanvasPan}
          className={`relative flex-1 overflow-x-auto overflow-y-hidden bg-[#161616] pl-2.5 ${
            isPanning ? "cursor-grabbing" : ""
          }`}
        >
          <div
            ref={trackCanvasRef}
            className="relative min-h-full"
            style={{ width: `${trackWidthPx}px` }}
          >
            {/* 贯穿所有轨道的极淡垂直虚线时间网格（rgba(255,255,255,0.05)） */}
            <div className="pointer-events-none absolute inset-x-0 bottom-0 top-6 z-0">
              {tickMarks.map((sec) => (
                <div
                  key={`grid-${sec}`}
                  style={{ left: `${sec * timelineZoom}px` }}
                  className="absolute bottom-0 top-0 border-l border-dashed border-white/[0.05]"
                />
              ))}
            </div>

            {/* 配音选区遮罩（交互手柄限定在顶部 V1 区域，避免遮挡 A1 片段边缘修剪与右键菜单） */}
            {dubbingRange && (
              <div
                style={{
                  left: `${dubbingRange.start * timelineZoom}px`,
                  width: `${Math.max(4, (dubbingRange.end - dubbingRange.start) * timelineZoom)}px`,
                }}
                className="pointer-events-none absolute bottom-0 top-6 z-[15] border-x border-[#4FA882]/60 bg-[#4FA882]/[0.07]"
              >
                <div
                  onPointerDown={(e) => beginDubbingRangeDrag(e, "move")}
                  title="拖动平移配音选区"
                  className={`${
                    editsDisabled
                      ? "pointer-events-none"
                      : "pointer-events-auto cursor-grab active:cursor-grabbing"
                  } absolute inset-x-1.5 top-0 h-2 bg-[#4FA882]/35 transition-colors hover:bg-[#4FA882]/60`}
                />
                <div
                  onPointerDown={(e) => beginDubbingRangeDrag(e, "start")}
                  title="拖拽调整配音选区起点"
                  className={`${
                    editsDisabled ? "pointer-events-none" : "pointer-events-auto cursor-ew-resize"
                  } absolute -left-1.5 top-0 h-8 w-3 after:absolute after:left-[5px] after:top-0 after:h-3 after:w-[3px] after:rounded-b-[1px] after:bg-[#4FA882] after:content-['']`}
                />
                <div
                  onPointerDown={(e) => beginDubbingRangeDrag(e, "end")}
                  title="拖拽调整配音选区终点"
                  className={`${
                    editsDisabled ? "pointer-events-none" : "pointer-events-auto cursor-ew-resize"
                  } absolute -right-1.5 top-0 h-8 w-3 after:absolute after:right-[5px] after:top-0 after:h-3 after:w-[3px] after:rounded-b-[1px] after:bg-[#4FA882] after:content-['']`}
                />
              </div>
            )}
            {exportRange && (
              <div
                style={{
                  left: `${exportRange.start * timelineZoom}px`,
                  width: `${Math.max(2, (exportRange.end - exportRange.start) * timelineZoom)}px`,
                }}
                className="pointer-events-none absolute bottom-0 top-6 z-[14] border-x border-[#6094C6]/65 bg-[#3A6EA5]/[0.12]"
              />
            )}

            {/* 时间标尺 (24px)：支持点击与按住拖动 Scrubbing */}
            <div
              onPointerDown={beginPlayheadScrub}
              title="点击或按住拖动时间标尺定位播放头（中键/Alt+拖拽平移时间轴，滚轮横向滚动，Ctrl+滚轮缩放）"
              className="relative z-10 h-6 cursor-ew-resize touch-none border-b border-white/[0.05] bg-[#1C1C1C]"
            >
              {tickMarks.map((sec) => (
                <div
                  key={sec}
                  style={{ left: `${sec * timelineZoom}px` }}
                  className="pointer-events-none absolute bottom-0 top-0"
                >
                  <span className="block pl-1 pt-0.5 font-mono tabular-nums text-[10px] leading-none text-muted">
                    {formatRulerTick(sec)}
                  </span>
                  <span className="absolute bottom-0 left-0 h-[5px] w-px bg-white/[0.15]" />
                </div>
              ))}
            </div>

            {/* V1 (32px)：纯色块 #2A2A2A，无外框；点击/拖动可定位播放头 */}
            <div
              onPointerDown={beginPlayheadScrub}
              className="relative z-10 h-8 cursor-pointer border-b border-white/[0.05] py-1"
            >
              <div
                style={{ width: `${mediaDuration * timelineZoom}px` }}
                className={`flex h-full items-center rounded-[4px] bg-[#2A2A2A] px-2.5 text-[11px] text-secondary ${
                  trackStates.videoMuted ? "opacity-40" : ""
                }`}
              >
                <span className="truncate font-mono tabular-nums">
                  源画面轨 · {mediaDuration.toFixed(1)}s
                </span>
              </div>
            </div>

            {/* A1 配音块轨 (72px)：空白处按住拖动定位播放头；片段支持平移与边缘修剪 */}
            <div
              onPointerDown={beginPlayheadScrub}
              className={`relative z-10 h-[72px] border-b border-white/[0.05] ${
                trackStates.dubMuted ? "opacity-40" : ""
              }`}
            >
              {script.segments.length === 0 && (
                <div
                  onPointerDown={(e) => e.stopPropagation()}
                  className="sticky left-3 mt-4 inline-flex items-center gap-2 rounded-[4px] border border-white/[0.08] bg-[#222222]/95 px-3 py-2 text-[11px] text-secondary"
                >
                  <span>尚未解析对白片段</span>
                  <button
                    type="button"
                    disabled={editsDisabled || backendStatus !== "online"}
                    onClick={() => {
                      selectNode("media_input");
                      setRightTab("logs");
                      void runPipeline({ parseOnly: true });
                    }}
                    className="flex h-6 items-center gap-1 rounded-[3px] bg-[#3A6EA5] px-2.5 text-[11px] font-medium text-white transition-colors hover:bg-[#467DB8] disabled:opacity-45"
                  >
                    <Play className="h-3 w-3" strokeWidth={1.6} />
                    <span>一键解析</span>
                  </button>
                  <button
                    type="button"
                    disabled={editsDisabled}
                    onClick={() => addSegment()}
                    className="flex h-6 items-center gap-1 rounded-[3px] border border-white/[0.08] bg-[#2C2C2C] px-2 text-[11px] text-primary hover:bg-[#363636] disabled:opacity-45"
                  >
                    <Plus className="h-3 w-3" strokeWidth={1.5} />
                    <span>手动新增</span>
                  </button>
                </div>
              )}
              {visibleSegments.map((seg) => {
                const character = script.characters[seg.speaker];
                const speakerAccent = normalizeSpeakerColor(character?.color);
                const slotDuration = Math.max(0.2, seg.end - seg.start);
                const left = seg.start * timelineZoom;
                const width = Math.max(6, slotDuration * timelineZoom);
                const isSelected = seg.id === selectedSegmentId;
                const isMultiSelected =
                  selectedSegmentIds.length > 1 && selectedSegmentIds.includes(seg.id);
                const isOverflow = isSegmentOverflow(seg);
                const isTooShort = isSegmentTooShort(seg);
                const durationFillPct =
                  !seg.keep_original && seg.actual_duration != null
                    ? Math.min(100, Math.round((seg.actual_duration / slotDuration) * 100))
                    : null;
                const isDimmed = !matchesFilter(seg);
                const showResizeHandles = width >= 22 || isSelected;
                const handleWidthClass = width >= 40 ? "w-2" : "w-1";
                const tooltip = `#${seg.id} ${character?.display_name ?? seg.speaker} (${seg.start.toFixed(2)}s - ${seg.end.toFixed(2)}s)\n${seg.target_text}`;

                return (
                  <div
                    key={seg.id}
                    role="button"
                    tabIndex={0}
                    draggable={false}
                    title={`${tooltip}\n提示：左右拖动平移，拖边缘修剪（Ctrl+拖相邻边界联动修边，Shift 关闭磁吸，Shift/Ctrl+点击多选，右键菜单）`}
                    onPointerDown={(e) => beginClipMove(e, seg)}
                    onContextMenu={(e) => {
                      e.preventDefault();
                      e.stopPropagation();
                      if (!selectedSegmentIds.includes(seg.id)) {
                        selectSegment(seg.id);
                      }
                      setContextMenu({ x: e.clientX, y: e.clientY, segmentId: seg.id });
                    }}
                    onClick={(e) => {
                      e.stopPropagation();
                      if (justDraggedRef.current || e.altKey) {
                        return;
                      }
                      if (e.shiftKey) {
                        toggleSelectSegment(seg.id, "range");
                        return;
                      }
                      if (e.ctrlKey || e.metaKey) {
                        toggleSelectSegment(seg.id, "toggle");
                        return;
                      }
                      selectSegment(seg.id);
                      setCurrentTime(seg.start);
                    }}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        e.preventDefault();
                        selectSegment(seg.id);
                        setCurrentTime(seg.start);
                      }
                    }}
                    style={{
                      left: `${left}px`,
                      width: `${width}px`,
                      borderColor: isSelected
                        ? speakerAccent
                        : isMultiSelected
                          ? "rgba(139, 181, 222, 0.75)"
                          : "transparent",
                      borderLeftColor: speakerAccent,
                    }}
                    className={`group absolute inset-y-1.5 flex touch-none flex-col justify-between overflow-hidden rounded-[4px] border border-l-[3px] text-left transition-colors ${
                      editsDisabled ? "cursor-default" : "cursor-grab active:cursor-grabbing"
                    } ${width >= 76 ? "px-2 py-1" : width >= 32 ? "px-1 py-1" : "px-0.5 py-1"} ${
                      isSelected
                        ? "z-10 bg-[#333333]"
                        : isMultiSelected
                          ? "z-[9] bg-[#303030]"
                          : "bg-[#2A2A2A] hover:bg-[#303030]"
                    } ${isDimmed ? "opacity-25" : ""}`}
                  >
                    {showResizeHandles && (
                      <>
                        <div
                          onPointerDown={(e) => beginEdgeResize(e, seg, "start")}
                          title="拖拽调整入点（Ctrl+拖联动相邻边界，Shift 关闭磁吸）"
                          className={`absolute inset-y-0 left-0 z-20 cursor-ew-resize bg-transparent transition-colors group-hover:bg-white/[0.12] ${handleWidthClass}`}
                        />
                        <div
                          onPointerDown={(e) => beginEdgeResize(e, seg, "end")}
                          title="拖拽调整出点（Ctrl+拖联动相邻边界，Shift 关闭磁吸）"
                          className={`absolute inset-y-0 right-0 z-20 cursor-ew-resize bg-transparent transition-colors group-hover:bg-white/[0.12] ${handleWidthClass}`}
                        />
                      </>
                    )}

                    {/* 底部 2px 实际配音时长占比条（全局扫视超槽/过短） */}
                    {durationFillPct !== null && (
                      <div className="pointer-events-none absolute inset-x-0 bottom-0 h-[2px] bg-black/35">
                        <div
                          style={{ width: `${durationFillPct}%` }}
                          className={`h-full ${
                            isOverflow
                              ? "bg-status-error"
                              : isTooShort
                                ? "bg-status-warning"
                                : "bg-status-ready/75"
                          }`}
                        />
                      </div>
                    )}

                    {width < 32 ? (
                      <div className="flex h-full items-center justify-center">
                        <span
                          className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                            seg.status === "ready"
                              ? "bg-status-ready"
                              : seg.status === "pending"
                                ? "bg-status-warning"
                                : "bg-status-error"
                          }`}
                        />
                      </div>
                    ) : width < 76 ? (
                      <>
                        <div className="flex items-center justify-between gap-0.5 text-[10px] leading-tight">
                          <span className="truncate font-mono tabular-nums text-secondary">
                            #{seg.id}
                          </span>
                          <span
                            className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                              seg.status === "ready"
                                ? "bg-status-ready"
                                : seg.status === "pending"
                                  ? "bg-status-warning"
                                  : "bg-status-error"
                            }`}
                          />
                        </div>
                        <p className="truncate text-[10px] leading-tight text-primary">
                          {seg.target_text}
                        </p>
                      </>
                    ) : (
                      <>
                        <div className="flex items-center justify-between gap-1 text-[10px] leading-tight">
                          <span className="truncate font-medium text-secondary">
                            <span className="font-mono tabular-nums">#{seg.id}</span>{" "}
                            {character?.display_name ?? seg.speaker}
                          </span>
                          <span
                            className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                              seg.status === "ready"
                                ? "bg-status-ready"
                                : seg.status === "pending"
                                  ? "bg-status-warning"
                                  : "bg-status-error"
                            }`}
                          />
                        </div>

                        <p className="truncate text-[11px] leading-tight text-primary">
                          {seg.target_text}
                        </p>

                        <div className="flex items-center gap-1 text-[10px] leading-none">
                          <span className="rounded-[3px] bg-black/25 px-1 py-0.5 text-secondary">
                            {EMOTION_LABELS[seg.emotion]}
                          </span>
                          {seg.keep_original && (
                            <span className="rounded-[3px] bg-black/25 px-1 py-0.5 text-status-ready">
                              原声
                            </span>
                          )}
                          {isOverflow && (
                            <span className="flex items-center gap-0.5 rounded-[3px] bg-black/25 px-1 py-0.5 text-status-error">
                              <AlertCircle className="h-2.5 w-2.5" strokeWidth={1.5} />
                              超时
                            </span>
                          )}
                        </div>
                      </>
                    )}
                  </div>
                );
              })}
            </div>

            {/* A2 中性波形与 BGM 包络轨 (56px)：宽度严格对应 mediaDuration */}
            <div
              onPointerDown={beginPlayheadScrub}
              className={`relative z-10 flex h-14 cursor-pointer items-center ${
                trackStates.vocalsMuted ? "opacity-35" : ""
              }`}
            >
              <div
                ref={waveContainerRef}
                className="pointer-events-none absolute inset-y-0 left-0 opacity-85"
                style={{ width: `${mediaDuration * timelineZoom}px` }}
              />
              {!waveReady && (
                <div
                  style={{ width: `${mediaDuration * timelineZoom}px` }}
                  className="pointer-events-none flex h-full items-center justify-between px-1"
                >
                  {fallbackWaveBars.map((bar, i) => (
                    <div
                      key={`wave-bar-${i}-${bar.height}`}
                      className={`w-[2px] rounded-[1px] ${
                        bar.active ? "bg-[#B0B8C1]/65" : "bg-[#6E7681]/50"
                      }`}
                      style={{ height: `${bar.height}px` }}
                    />
                  ))}
                </div>
              )}
              {/* 极淡 BGM 增益参考虚线 */}
              <div
                className="pointer-events-none absolute left-0 border-t border-dashed border-white/[0.14]"
                style={{
                  width: `${mediaDuration * timelineZoom}px`,
                  bottom: `${Math.min(88, Math.max(12, script.media.bgm_volume * 45))}%`,
                }}
              />
            </div>

            {/* 可折叠舞台编排轨 S1（机位 / 大屏切图 / 灯光氛围 / 图层显隐） */}
            {showStageTrack && activeStage && (
              <StageCueTrackLane
                stage={activeStage}
                collapsed={stageTrackCollapsed}
                timelineZoom={timelineZoom}
                timelineDuration={timelineDuration}
                selectedCueId={selectedStageCueId}
                editsDisabled={editsDisabled}
                onSelectCue={setSelectedStageCueId}
                onScrubStart={beginPlayheadScrub}
              />
            )}

            {/* 磁吸吸附视觉参考线 */}
            {dragInfo?.kind === "clip" && dragInfo.snapTime != null && (
              <div
                style={{ left: `${dragInfo.snapTime * timelineZoom}px` }}
                className="pointer-events-none absolute bottom-0 top-0 z-[19] w-px bg-[#E6E6E6]/65"
              />
            )}

            {/* 1.5px 珊瑚红播放头竖线（独立组件，60fps 播放不触发时间轴整树重渲染） */}
            <TimelinePlayhead
              timelineZoom={timelineZoom}
              scrollContainerRef={scrollContainerRef}
              onScrubStart={beginPlayheadScrub}
            />
          </div>
        </div>
      </div>
      {showStageTrack && activeStage && selectedStageCue && (
        <StageCueInlineEditor
          stage={activeStage}
          cue={selectedStageCue}
          timelineDuration={timelineDuration}
          editsDisabled={editsDisabled}
          onClose={() => setSelectedStageCueId(null)}
        />
      )}
      <DubbingRange />
      {contextMenu &&
        (() => {
          const ctxSeg = script.segments.find((item) => item.id === contextMenu.segmentId);
          if (!ctxSeg) return null;
          return (
            <ClipContextMenu
              x={contextMenu.x}
              y={contextMenu.y}
              segment={ctxSeg}
              editsDisabled={editsDisabled}
              onClose={() => setContextMenu(null)}
              onFocus={() => focusSegment(ctxSeg.id)}
              onResynthesize={() => void synthesizeSegment([ctxSeg.id])}
              onSplit={() => splitSegment(ctxSeg.id, useProjectStore.getState().currentTime)}
              onMergeNext={() => mergeSegmentWithNext(ctxSeg.id)}
              onToggleKeepOriginal={() =>
                updateSegmentLocal({ id: ctxSeg.id, keep_original: !ctxSeg.keep_original })
              }
              onSetDubbingRange={() => setDubbingRange({ start: ctxSeg.start, end: ctxSeg.end })}
              onDelete={() => deleteSegment(ctxSeg.id)}
            />
          );
        })()}
    </div>
  );
};
