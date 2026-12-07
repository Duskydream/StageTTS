import { Mic, MoveHorizontal, RotateCcw, Volume2, X } from "lucide-react";
import type React from "react";
import { useProjectStore } from "../../store/useProjectStore";
import type { EmotionType, ProjectScript } from "../../types/script";
import { confirmAction } from "../modals/ConfirmDialog";

const EMOTION_OPTIONS: Array<{ id: EmotionType; label: string }> = [
  { id: "neutral", label: "平淡" },
  { id: "angry", label: "愤怒" },
  { id: "happy", label: "喜悦" },
  { id: "sad", label: "悲伤" },
  { id: "whisper", label: "低语" },
];

/**
 * 多选片段批量操作条（Shift+点击连选 / Ctrl+点击复选超过 1 条时出现）。
 */
export const BatchSelectionBar: React.FC<{
  script: ProjectScript;
  selectedIds: number[];
  editsDisabled: boolean;
}> = ({ script, selectedIds, editsDisabled }) => {
  const batchUpdateSegmentsLocal = useProjectStore((s) => s.batchUpdateSegmentsLocal);
  const synthesizeSegment = useProjectStore((s) => s.synthesizeSegment);
  const clearDubbing = useProjectStore((s) => s.clearDubbing);
  const clearMultiSelection = useProjectStore((s) => s.clearMultiSelection);

  if (selectedIds.length <= 1) return null;

  const selectedSet = new Set(selectedIds);
  const selectedSegments = script.segments.filter((seg) => selectedSet.has(seg.id));
  if (selectedSegments.length <= 1) return null;
  const synthesizableIds = selectedSegments
    .filter((seg) => !seg.keep_original)
    .map((seg) => seg.id);
  const clearableIds = selectedSegments
    .filter((seg) => !seg.keep_original && (seg.status === "ready" || Boolean(seg.tts_wav)))
    .map((seg) => seg.id);
  const speakers = Object.keys(script.characters);

  const nudgeTiming = (deltaSec: number) => {
    const minStart = selectedSegments.reduce(
      (min, seg) => Math.min(min, seg.start),
      Number.POSITIVE_INFINITY,
    );
    const maxEnd = selectedSegments.reduce((max, seg) => Math.max(max, seg.end), 0);
    const maxBound =
      script.media.duration > 0
        ? Math.max(script.media.duration, maxEnd)
        : Number.POSITIVE_INFINITY;
    const effectiveDelta =
      deltaSec < 0
        ? Math.max(deltaSec, -minStart)
        : Math.min(deltaSec, Math.max(0, maxBound - maxEnd));
    if (Math.abs(effectiveDelta) < 0.001) return;
    const patches = selectedSegments.map((seg) => {
      const dur = Math.max(0.2, seg.end - seg.start);
      const nextStart = Math.max(0, Number((seg.start + effectiveDelta).toFixed(2)));
      return {
        id: seg.id,
        start: nextStart,
        end: Number((nextStart + dur).toFixed(2)),
      };
    });
    batchUpdateSegmentsLocal(patches);
  };

  return (
    <div className="flex min-h-8 shrink-0 flex-wrap items-center justify-between gap-2 border-b border-white/[0.06] bg-[#1C1C1C] px-3.5 py-1 text-[11px]">
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="rounded-[3px] bg-[#3A6EA5]/25 px-1.5 py-0.5 font-mono tabular-nums text-[10px] font-medium text-[#8BB5DE]">
          已选 {selectedSegments.length} 句
        </span>

        <select
          aria-label="批量修改角色"
          defaultValue=""
          disabled={editsDisabled}
          onChange={(e) => {
            const spk = e.target.value;
            if (!spk) return;
            batchUpdateSegmentsLocal(selectedSegments.map((seg) => ({ id: seg.id, speaker: spk })));
            e.target.value = "";
          }}
          className="h-6 rounded-[3px] border border-white/[0.08] bg-[#262626] px-1.5 text-[11px] text-primary outline-none disabled:opacity-45"
        >
          <option value="" disabled>
            批量改角色…
          </option>
          {speakers.map((spk) => (
            <option key={spk} value={spk}>
              {script.characters[spk]?.display_name ?? spk}
            </option>
          ))}
        </select>

        <select
          aria-label="批量修改情绪"
          defaultValue=""
          disabled={editsDisabled}
          onChange={(e) => {
            const emo = e.target.value as EmotionType | "";
            if (!emo) return;
            batchUpdateSegmentsLocal(selectedSegments.map((seg) => ({ id: seg.id, emotion: emo })));
            e.target.value = "";
          }}
          className="h-6 rounded-[3px] border border-white/[0.08] bg-[#262626] px-1.5 text-[11px] text-primary outline-none disabled:opacity-45"
        >
          <option value="" disabled>
            批量改情绪…
          </option>
          {EMOTION_OPTIONS.map((opt) => (
            <option key={opt.id} value={opt.id}>
              {opt.label}
            </option>
          ))}
        </select>

        <button
          type="button"
          disabled={editsDisabled}
          onClick={() =>
            batchUpdateSegmentsLocal(
              selectedSegments.map((seg) => ({ id: seg.id, keep_original: true })),
            )
          }
          className="flex h-6 items-center gap-1 rounded-[3px] border border-white/[0.08] bg-[#262626] px-2 text-secondary hover:bg-[#333333] hover:text-primary disabled:opacity-45"
        >
          <Volume2 className="h-3 w-3" strokeWidth={1.5} />
          <span>标原声</span>
        </button>

        <button
          type="button"
          disabled={editsDisabled}
          onClick={() =>
            batchUpdateSegmentsLocal(
              selectedSegments.map((seg) => ({ id: seg.id, keep_original: false })),
            )
          }
          className="flex h-6 items-center gap-1 rounded-[3px] border border-white/[0.08] bg-[#262626] px-2 text-secondary hover:bg-[#333333] hover:text-primary disabled:opacity-45"
        >
          <span>标配音</span>
        </button>

        <div className="flex items-center gap-0.5 rounded-[3px] border border-white/[0.08] bg-[#262626] px-1">
          <MoveHorizontal className="h-3 w-3 text-muted" strokeWidth={1.5} />
          <button
            type="button"
            disabled={editsDisabled}
            title="整体左移 0.1s"
            onClick={() => nudgeTiming(-0.1)}
            className="h-5 rounded-[2px] px-1 font-mono text-[10px] text-secondary hover:bg-[#363636] hover:text-primary disabled:opacity-40"
          >
            -0.1s
          </button>
          <button
            type="button"
            disabled={editsDisabled}
            title="整体右移 0.1s"
            onClick={() => nudgeTiming(0.1)}
            className="h-5 rounded-[2px] px-1 font-mono text-[10px] text-secondary hover:bg-[#363636] hover:text-primary disabled:opacity-40"
          >
            +0.1s
          </button>
        </div>
      </div>

      <div className="flex items-center gap-1.5">
        <button
          type="button"
          disabled={editsDisabled || clearableIds.length === 0}
          onClick={async () => {
            const ok = await confirmAction({
              title: "清除所选配音？",
              message: `清除所选 ${clearableIds.length} 条已生成的配音音频并重置为待合成状态？`,
              confirmLabel: "清除配音",
              tone: "danger",
            });
            if (ok) void clearDubbing({ segmentIds: clearableIds });
          }}
          title={clearableIds.length === 0 ? "所选片段暂无已生成的配音" : undefined}
          className="flex h-6 items-center gap-1 rounded-[3px] border border-white/[0.08] bg-[#262626] px-2 text-[11px] text-secondary transition-colors hover:bg-[#332727] hover:text-status-error disabled:opacity-45"
        >
          <RotateCcw className="h-3 w-3" strokeWidth={1.5} />
          <span>清除配音 ({clearableIds.length})</span>
        </button>
        <button
          type="button"
          disabled={editsDisabled || synthesizableIds.length === 0}
          onClick={() => void synthesizeSegment(synthesizableIds)}
          title={synthesizableIds.length === 0 ? "所选片段均为原声，无需合成" : undefined}
          className="flex h-6 items-center gap-1 rounded-[3px] bg-[#3A6EA5] px-2.5 text-[11px] font-medium text-white transition-colors hover:bg-[#467DB8] disabled:opacity-45"
        >
          <Mic className="h-3 w-3" strokeWidth={1.5} />
          <span>重配所选 ({synthesizableIds.length})</span>
        </button>
        <button
          type="button"
          onClick={clearMultiSelection}
          title="取消多选"
          className="flex h-6 items-center gap-0.5 rounded-[3px] px-1.5 text-muted hover:bg-[#2C2C2C] hover:text-primary"
        >
          <X className="h-3 w-3" strokeWidth={1.5} />
          <span>取消</span>
        </button>
      </div>
    </div>
  );
};
