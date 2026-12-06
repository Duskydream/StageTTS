import { Download, Play, ScissorsLineDashed, Sparkles, X } from "lucide-react";
import type React from "react";
import { useMemo, useState } from "react";
import { useProjectStore } from "../store/useProjectStore";
import { useWorkflowStore } from "../store/useWorkflowStore";

type RangeMode = "dubbing" | "export";

function formatClock(sec: number): string {
  const safe = Math.max(0, sec);
  const mins = Math.floor(safe / 60);
  const rem = (safe % 60).toFixed(1).padStart(4, "0");
  return `${String(mins).padStart(2, "0")}:${rem}`;
}

export const DubbingRange: React.FC = () => {
  const script = useProjectStore((s) => s.script);
  const selectedSegmentId = useProjectStore((s) => s.selectedSegmentId);
  const dubbingRange = useProjectStore((s) => s.dubbingRange);
  const exportRange = useProjectStore((s) => s.exportRange);
  const isLoading = useProjectStore((s) => s.isLoading);
  const isSynthesizing = useProjectStore((s) => s.isSynthesizing);
  const isExporting = useProjectStore((s) => s.isExporting);
  const gpuBusy = useProjectStore((s) => s.gpuBusy);
  const pipelineRunning = useWorkflowStore((s) => s.isPipelineRunning);
  const activityRunningStage = useWorkflowStore((s) => s.activityRunningStage);
  const pipelineConfig = useWorkflowStore((s) => s.pipelineConfig);
  const appendLog = useWorkflowStore((s) => s.appendLog);

  const setDubbingRange = useProjectStore((s) => s.setDubbingRange);
  const setExportRange = useProjectStore((s) => s.setExportRange);
  const setCurrentTime = useProjectStore((s) => s.setCurrentTime);
  const synthesizeRange = useProjectStore((s) => s.synthesizeRange);
  const exportProjectVideo = useProjectStore((s) => s.exportProjectVideo);

  const [mode, setMode] = useState<RangeMode>("dubbing");
  const disabled =
    isLoading ||
    isSynthesizing ||
    isExporting ||
    gpuBusy ||
    pipelineRunning ||
    Boolean(activityRunningStage);

  const duration = useMemo(() => {
    if (!script) return 30;
    const maxSegEnd = script.segments.reduce((acc, seg) => Math.max(acc, seg.end), 0);
    return Math.max(1, script.media.duration ?? 30, maxSegEnd);
  }, [script]);

  const selectedSegment = useMemo(
    () => script?.segments.find((seg) => seg.id === selectedSegmentId) ?? null,
    [script, selectedSegmentId],
  );

  const activeRange = mode === "dubbing" ? dubbingRange : exportRange;
  const setActiveRange = mode === "dubbing" ? setDubbingRange : setExportRange;
  const otherRange = mode === "dubbing" ? exportRange : dubbingRange;

  const rangeSegmentIds = useMemo(() => {
    if (!script || !activeRange) return [];
    return script.segments
      .filter(
        (seg) =>
          (mode === "export" || !seg.keep_original) &&
          seg.end > activeRange.start + 0.05 &&
          seg.start < activeRange.end - 0.05,
      )
      .map((seg) => seg.id);
  }, [script, activeRange, mode]);

  if (!script) {
    return null;
  }

  const applyPreset = (start: number, end: number) => {
    const safeStart = Math.max(0, Math.min(duration - 0.2, start));
    const safeEnd = Math.min(duration, Math.max(safeStart + 0.2, end));
    setActiveRange({
      start: Number(safeStart.toFixed(2)),
      end: Number(safeEnd.toFixed(2)),
    });
  };

  const handleExportRange = async () => {
    if (!exportRange || disabled) return;
    const res = await exportProjectVideo({
      range: exportRange,
      burnWatermark: pipelineConfig.burnWatermark,
      burnSubtitles: pipelineConfig.burnSubtitles,
    });
    appendLog("env_backend", res.message, res.ok ? "success" : res.simulated ? "warn" : "error");
  };

  return (
    <div className="flex h-9 shrink-0 items-center justify-between gap-2 overflow-x-auto border-t border-white/[0.06] bg-[#1F1F1F] px-3 text-[11px]">
      <div className="flex shrink-0 items-center gap-1.5">
        <div
          role="tablist"
          aria-label="时间轴选区类型"
          className="flex items-center gap-0.5 rounded-[4px] bg-[#161616] p-0.5"
        >
          <button
            type="button"
            role="tab"
            aria-selected={mode === "dubbing"}
            onClick={() => setMode("dubbing")}
            className={`flex h-6 items-center gap-1 rounded-[3px] px-2 font-medium transition-colors ${
              mode === "dubbing" ? "bg-[#2C2C2C] text-primary" : "text-secondary hover:text-primary"
            }`}
          >
            <ScissorsLineDashed className="h-3 w-3 text-[#4FA882]" strokeWidth={1.5} />
            <span>配音区间</span>
            {dubbingRange && <span className="h-1.5 w-1.5 rounded-full bg-[#4FA882]" />}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === "export"}
            onClick={() => setMode("export")}
            className={`flex h-6 items-center gap-1 rounded-[3px] px-2 font-medium transition-colors ${
              mode === "export" ? "bg-[#2C2C2C] text-primary" : "text-secondary hover:text-primary"
            }`}
          >
            <Download className="h-3 w-3 text-[#6094C6]" strokeWidth={1.5} />
            <span>导出区间</span>
            {exportRange && <span className="h-1.5 w-1.5 rounded-full bg-[#6094C6]" />}
          </button>
        </div>

        {!activeRange ? (
          <>
            <button
              type="button"
              disabled={disabled}
              onClick={() => applyPreset(0, Math.min(duration, 30))}
              className="rounded-[3px] bg-[#2C2C2C] px-2 py-0.5 text-secondary transition-colors hover:bg-[#363636] hover:text-primary disabled:opacity-40"
            >
              前 30s
            </button>
            <button
              type="button"
              disabled={disabled}
              onClick={() => applyPreset(0, Math.min(duration, 60))}
              className="rounded-[3px] bg-[#2C2C2C] px-2 py-0.5 text-secondary transition-colors hover:bg-[#363636] hover:text-primary disabled:opacity-40"
            >
              前 60s
            </button>
            <button
              type="button"
              disabled={disabled}
              onClick={() => {
                const nowTime = useProjectStore.getState().currentTime;
                applyPreset(nowTime, Math.min(duration, nowTime + 20));
              }}
              className="rounded-[3px] bg-[#2C2C2C] px-2 py-0.5 text-secondary transition-colors hover:bg-[#363636] hover:text-primary disabled:opacity-40"
            >
              从播放头 +20s
            </button>
            {selectedSegment && (
              <button
                type="button"
                disabled={disabled}
                onClick={() => applyPreset(selectedSegment.start, selectedSegment.end)}
                className="rounded-[3px] bg-[#2C2C2C] px-2 py-0.5 text-secondary transition-colors hover:bg-[#363636] hover:text-primary disabled:opacity-40"
              >
                当前片段
              </button>
            )}
            {otherRange && (
              <button
                type="button"
                disabled={disabled}
                onClick={() => applyPreset(otherRange.start, otherRange.end)}
                className="rounded-[3px] border border-white/[0.08] bg-[#262626] px-2 py-0.5 text-primary transition-colors hover:bg-[#323232] disabled:opacity-40"
              >
                {mode === "export" ? "同配音区间" : "同导出区间"}
              </button>
            )}
          </>
        ) : (
          <>
            <label className="flex items-center gap-1 text-muted">
              起
              <input
                aria-label="选区开始时间"
                type="number"
                min={0}
                max={Math.max(0, activeRange.end - 0.2)}
                step={0.5}
                value={activeRange.start}
                disabled={disabled}
                onChange={(e) => {
                  const nextStart = Number(e.target.value);
                  if (Number.isFinite(nextStart)) {
                    applyPreset(nextStart, activeRange.end);
                  }
                }}
                className={`h-6 w-16 rounded-[3px] border border-white/[0.08] bg-[#161616] px-1.5 font-mono tabular-nums text-primary outline-none ${
                  mode === "export" ? "focus:border-[#6094C6]" : "focus:border-[#4FA882]"
                }`}
              />
            </label>
            <span className="text-muted">–</span>
            <label className="flex items-center gap-1 text-muted">
              止
              <input
                aria-label="选区结束时间"
                type="number"
                min={Math.min(duration, activeRange.start + 0.2)}
                max={duration}
                step={0.5}
                value={activeRange.end}
                disabled={disabled}
                onChange={(e) => {
                  const nextEnd = Number(e.target.value);
                  if (Number.isFinite(nextEnd)) {
                    applyPreset(activeRange.start, nextEnd);
                  }
                }}
                className={`h-6 w-16 rounded-[3px] border border-white/[0.08] bg-[#161616] px-1.5 font-mono tabular-nums text-primary outline-none ${
                  mode === "export" ? "focus:border-[#6094C6]" : "focus:border-[#4FA882]"
                }`}
              />
            </label>
            <span className="font-mono tabular-nums text-muted">
              ({formatClock(activeRange.start)}–{formatClock(activeRange.end)} ·{" "}
              {rangeSegmentIds.length} 句)
            </span>
          </>
        )}
      </div>

      {activeRange && (
        <div className="flex shrink-0 items-center gap-1.5">
          <button
            type="button"
            disabled={disabled}
            onClick={() => setCurrentTime(activeRange.start)}
            title="跳转到选区起点"
            className="flex h-6 items-center gap-1 rounded-[3px] bg-[#2C2C2C] px-2 text-secondary transition-colors hover:bg-[#363636] hover:text-primary disabled:opacity-40"
          >
            <Play className="h-3 w-3" strokeWidth={1.5} />
            跳至起点
          </button>
          {mode === "dubbing" ? (
            <>
              <button
                type="button"
                disabled={disabled}
                onClick={() => {
                  setExportRange(activeRange);
                  setMode("export");
                }}
                title="将当前配音区间设为导出区间"
                className="flex h-6 items-center gap-1 rounded-[3px] bg-[#2C2C2C] px-2 text-secondary transition-colors hover:bg-[#363636] hover:text-primary disabled:opacity-40"
              >
                <Download className="h-3 w-3 text-[#6094C6]" strokeWidth={1.5} />
                设为导出
              </button>
              <button
                type="button"
                disabled={disabled || rangeSegmentIds.length === 0}
                onClick={() => void synthesizeRange()}
                className="flex h-6 items-center gap-1 rounded-[3px] border border-[#4FA882]/40 bg-[#4FA882]/15 px-2.5 font-medium text-[#7AD6AE] transition-colors hover:bg-[#4FA882]/25 disabled:opacity-40"
              >
                <Sparkles className="h-3 w-3" strokeWidth={1.5} />
                <span className="font-mono tabular-nums">
                  {isSynthesizing ? "合成中..." : `合成选区 (${rangeSegmentIds.length})`}
                </span>
              </button>
            </>
          ) : (
            <button
              type="button"
              disabled={disabled}
              onClick={() => void handleExportRange()}
              className="flex h-6 items-center gap-1 rounded-[3px] border border-[#6094C6]/45 bg-[#3A6EA5]/25 px-2.5 font-medium text-[#8FC0EE] transition-colors hover:bg-[#3A6EA5]/35 disabled:opacity-40"
            >
              <Download className="h-3 w-3" strokeWidth={1.5} />
              <span className="font-mono tabular-nums">
                {isExporting
                  ? "导出中..."
                  : `导出选区 (${(activeRange.end - activeRange.start).toFixed(1)}s)`}
              </span>
            </button>
          )}
          <button
            type="button"
            disabled={disabled}
            onClick={() => setActiveRange(null)}
            title="清除选区"
            className="flex h-6 items-center gap-0.5 rounded-[3px] px-1.5 text-muted transition-colors hover:bg-[#2C2C2C] hover:text-primary disabled:opacity-40"
          >
            <X className="h-3 w-3" strokeWidth={1.5} />
            清除
          </button>
        </div>
      )}
    </div>
  );
};
