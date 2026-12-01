import type React from "react";
import { memo, useEffect, useRef } from "react";
import { useProjectStore } from "../../store/useProjectStore";
import type { ProjectScript } from "../../types/script";
import { normalizeSpeakerColor } from "../../utils/speakerColor";
import { isSegmentOverflow, isSegmentTooShort } from "../../utils/synthesisIssues";

/** 独立订阅 currentTime 的缩略播放头竖线，不触发缩略总览重渲染 */
const OverviewPlayhead: React.FC<{ totalDuration: number }> = ({ totalDuration }) => {
  const currentTime = useProjectStore((s) => s.currentTime);
  const pct =
    totalDuration > 0 ? Math.max(0, Math.min(100, (currentTime / totalDuration) * 100)) : 0;
  return (
    <div
      style={{ left: `${pct}%` }}
      className="pointer-events-none absolute inset-y-0 z-20 w-[1.5px] bg-[#D94A4A]"
    />
  );
};

/** 仅在 script 或 timelineDuration 变化时更新的片段缩略色条层，避免随滚动帧重渲染 */
const OverviewSegments: React.FC<{
  script: ProjectScript;
  timelineDuration: number;
}> = memo(({ script, timelineDuration }) => (
  <>
    {script.segments.map((seg) => {
      const leftPct = (seg.start / timelineDuration) * 100;
      const widthPct = Math.max(0.35, ((seg.end - seg.start) / timelineDuration) * 100);
      const hasError = seg.status === "error" || isSegmentOverflow(seg);
      const isShort = isSegmentTooShort(seg);
      const color = hasError
        ? "#C95252"
        : isShort
          ? "#D4933D"
          : normalizeSpeakerColor(script.characters[seg.speaker]?.color);
      return (
        <div
          key={seg.id}
          style={{ left: `${leftPct}%`, width: `${widthPct}%`, backgroundColor: color }}
          className="pointer-events-none absolute bottom-[3px] top-[3px] rounded-[1px] opacity-75"
        />
      );
    })}
  </>
));

OverviewSegments.displayName = "OverviewSegments";

const CANVAS_PADDING_LEFT_PX = 10;

interface TimelineOverviewBarProps {
  script: ProjectScript;
  timelineDuration: number;
  timelineZoom: number;
  viewportLeftPx: number;
  viewportWidthPx: number;
  scrollContainerRef: React.RefObject<HTMLDivElement>;
}

/**
 * 16px 全局迷你总览条：展示全片片段分布、异常红点、选区与当前可视窗口，支持点击/拖动快速漫游长视频。
 */
export const TimelineOverviewBar: React.FC<TimelineOverviewBarProps> = memo(
  ({
    script,
    timelineDuration,
    timelineZoom,
    viewportLeftPx,
    viewportWidthPx,
    scrollContainerRef,
  }) => {
    const dubbingRange = useProjectStore((s) => s.dubbingRange);
    const exportRange = useProjectStore((s) => s.exportRange);
    const barRef = useRef<HTMLDivElement>(null);
    const dragCleanupRef = useRef<(() => void) | null>(null);

    useEffect(() => {
      return () => {
        dragCleanupRef.current?.();
        dragCleanupRef.current = null;
      };
    }, []);

    const contentWidthPx = Math.max(1, timelineDuration * timelineZoom);
    const viewWidthPct = Math.max(4, Math.min(100, (viewportWidthPx / contentWidthPx) * 100));
    const rawLeftPct = Math.max(
      0,
      ((viewportLeftPx - CANVAS_PADDING_LEFT_PX) / contentWidthPx) * 100,
    );
    const viewLeftPct = Math.min(100 - viewWidthPct, rawLeftPct);

    const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
      if (e.button !== 0) return;
      const bar = barRef.current;
      const scroller = scrollContainerRef.current;
      if (!bar || !scroller) return;
      e.preventDefault();
      dragCleanupRef.current?.();

      const panToClientX = (clientX: number) => {
        const rect = bar.getBoundingClientRect();
        if (rect.width <= 0) return;
        const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
        const targetCenterPx = ratio * contentWidthPx + CANVAS_PADDING_LEFT_PX;
        scroller.scrollLeft = Math.max(
          0,
          Math.min(
            scroller.scrollWidth - scroller.clientWidth,
            targetCenterPx - scroller.clientWidth / 2,
          ),
        );
      };

      panToClientX(e.clientX);
      const onMove = (moveEvent: PointerEvent) => panToClientX(moveEvent.clientX);
      const cleanup = () => {
        window.removeEventListener("pointermove", onMove);
        window.removeEventListener("pointerup", cleanup);
        window.removeEventListener("pointercancel", cleanup);
        if (dragCleanupRef.current === cleanup) {
          dragCleanupRef.current = null;
        }
      };
      dragCleanupRef.current = cleanup;
      window.addEventListener("pointermove", onMove);
      window.addEventListener("pointerup", cleanup);
      window.addEventListener("pointercancel", cleanup);
    };

    return (
      <div className="flex h-4 shrink-0 border-b border-white/[0.06] bg-[#161616]">
        <div className="flex w-[104px] shrink-0 items-center border-r border-white/[0.06] bg-[#222222] px-2.5 text-[9px] text-muted">
          全片总览
        </div>
        <div
          ref={barRef}
          onPointerDown={handlePointerDown}
          title="点击或拖动全片总览条快速定位长视频时间轴"
          className="relative flex-1 cursor-pointer overflow-hidden bg-[#141414]"
        >
          {/* 绿色配音选区指示 */}
          {dubbingRange && (
            <div
              style={{
                left: `${(dubbingRange.start / timelineDuration) * 100}%`,
                width: `${Math.max(0.5, ((dubbingRange.end - dubbingRange.start) / timelineDuration) * 100)}%`,
              }}
              className="pointer-events-none absolute inset-y-0 bg-[#4FA882]/25"
            />
          )}

          {/* 蓝色导出选区指示 */}
          {exportRange && (
            <div
              style={{
                left: `${(exportRange.start / timelineDuration) * 100}%`,
                width: `${Math.max(0.5, ((exportRange.end - exportRange.start) / timelineDuration) * 100)}%`,
              }}
              className="pointer-events-none absolute inset-y-0 bg-[#3A6EA5]/30"
            />
          )}

          {/* 片段分布缩略色条与异常标红 */}
          <OverviewSegments script={script} timelineDuration={timelineDuration} />

          {/* 当前视口滑窗 */}
          <div
            style={{ left: `${viewLeftPct}%`, width: `${viewWidthPct}%` }}
            className="pointer-events-none absolute inset-y-0 z-10 border-x border-white/35 bg-white/[0.12]"
          />

          <OverviewPlayhead totalDuration={timelineDuration} />
        </div>
      </div>
    );
  },
);

TimelineOverviewBar.displayName = "TimelineOverviewBar";
