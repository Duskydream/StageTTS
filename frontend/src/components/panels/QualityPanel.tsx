import { Activity, ChevronRight, RefreshCw } from "lucide-react";
import type React from "react";
import { useCallback, useEffect, useRef, useState } from "react";
import { fetchProjectMetrics, runAutoQa } from "../../services/api";
import type { ProjectMetricsResponse } from "../../services/api";
import { type SegmentFilterMode, useProjectStore } from "../../store/useProjectStore";
import { useWorkflowStore } from "../../store/useWorkflowStore";
import type { ProjectScript } from "../../types/script";
import { isSegmentNeedsReview } from "../../utils/segmentReview";
import { isSegmentOverflow, isSegmentTooShort } from "../../utils/synthesisIssues";

type Bag = Record<string, unknown>;

/** Loose accessor for the metrics dicts (schema types them as open maps). */
function num(bag: Bag | undefined, key: string): number | null {
  const raw = bag?.[key];
  return typeof raw === "number" && Number.isFinite(raw) ? raw : null;
}

function nested(bag: Bag | undefined, key: string): Bag | undefined {
  const raw = bag?.[key];
  return raw && typeof raw === "object" && !Array.isArray(raw) ? (raw as Bag) : undefined;
}

function fmt(value: number | null, digits = 2): string {
  return value === null ? "—" : value.toFixed(digits);
}

function sec(value: number | null): string {
  return value === null ? "—" : `${value.toFixed(2)}s`;
}

const Row: React.FC<{
  label: string;
  value: string;
  tone?: "ok" | "warn" | "bad";
  onClick?: () => void;
}> = ({ label, value, tone, onClick }) => {
  const valueClass = `shrink-0 font-mono text-[11px] tabular-nums ${
    tone === "bad"
      ? "text-status-error"
      : tone === "warn"
        ? "text-status-warning"
        : tone === "ok"
          ? "text-status-ready"
          : "text-primary"
  }`;
  if (onClick) {
    return (
      <button
        type="button"
        onClick={onClick}
        title={`点击在时间轴定位「${label}」片段`}
        className="-mx-1.5 flex h-6 w-[calc(100%+0.75rem)] items-center justify-between gap-2 rounded-[3px] px-1.5 text-left transition-colors hover:bg-white/[0.05]"
      >
        <span className="truncate text-secondary">{label}</span>
        <span className="flex shrink-0 items-center gap-0.5">
          <span className={valueClass}>{value}</span>
          <ChevronRight className="h-3 w-3 text-muted" strokeWidth={1.6} />
        </span>
      </button>
    );
  }
  return (
    <div className="flex h-6 items-center justify-between gap-2">
      <span className="truncate text-secondary" title={label}>
        {label}
      </span>
      <span className={valueClass}>{value}</span>
    </div>
  );
};

const Section: React.FC<{ title: string; children: React.ReactNode }> = ({ title, children }) => (
  <details open className="border-b border-dashed border-white/[0.08] px-3.5 py-2.5 text-[11px]">
    <summary className="cursor-pointer select-none text-primary">{title}</summary>
    <div className="mt-2">{children}</div>
  </details>
);

/**
 * 质量看板：把评测体系的 segmentation / duration_fit / audio_health / source_gaps /
 * references / issues 指标暴露给 UI，并提供导演 Agent 自动质检入口。
 */
export const QualityPanel: React.FC<{ script: ProjectScript }> = ({ script }) => {
  const backendStatus = useProjectStore((s) => s.backendStatus);
  const isLoading = useProjectStore((s) => s.isLoading);
  const isSynthesizing = useProjectStore((s) => s.isSynthesizing);
  const isExporting = useProjectStore((s) => s.isExporting);
  const saveProjectScript = useProjectStore((s) => s.saveProjectScript);
  const setScript = useProjectStore((s) => s.setScript);
  const bumpAudioVersion = useProjectStore((s) => s.bumpAudioVersion);
  const setSegmentFilter = useProjectStore((s) => s.setSegmentFilter);
  const focusSegment = useProjectStore((s) => s.focusSegment);
  const isPipelineRunning = useWorkflowStore((s) => s.isPipelineRunning);
  const activityRunningStage = useWorkflowStore((s) => s.activityRunningStage);
  const [metrics, setMetrics] = useState<ProjectMetricsResponse | null>(null);
  const loadReqRef = useRef(0);
  const mountedRef = useRef(true);

  const jumpToMatching = (
    filter: SegmentFilterMode,
    predicate: (seg: ProjectScript["segments"][number]) => boolean,
    fallbackPredicate?: (seg: ProjectScript["segments"][number]) => boolean,
  ) => {
    const sorted = [...script.segments].sort((a, b) => a.start - b.start || a.id - b.id);
    const target =
      sorted.find(predicate) ?? (fallbackPredicate ? sorted.find(fallbackPredicate) : undefined);
    if (target) {
      setSegmentFilter(filter);
      focusSegment(target.id);
    }
  };
  const [busy, setBusy] = useState(false);
  const [qaRunning, setQaRunning] = useState(false);
  const [note, setNote] = useState<string | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      loadReqRef.current += 1;
    };
  }, []);

  const load = useCallback(async () => {
    if (backendStatus !== "online") {
      setNote("后端离线，无法读取指标");
      return;
    }
    const reqId = ++loadReqRef.current;
    const targetProjectId = script.project_id;
    setBusy(true);
    setNote(null);
    try {
      const data = await fetchProjectMetrics(targetProjectId);
      if (loadReqRef.current !== reqId) return;
      setMetrics(data);
    } catch (err) {
      if (loadReqRef.current === reqId) {
        setNote(err instanceof Error ? err.message : "指标读取失败");
      }
    } finally {
      if (loadReqRef.current === reqId) {
        setBusy(false);
      }
    }
  }, [backendStatus, script.project_id]);

  useEffect(() => {
    void load();
  }, [load]);

  const handleAutoQa = async () => {
    if (backendStatus !== "online") {
      setNote("后端离线，无法质检");
      return;
    }
    setQaRunning(true);
    setNote(null);
    try {
      const targetProjectId = script.project_id;
      if (useProjectStore.getState().isDirty) {
        await saveProjectScript();
        const afterSave = useProjectStore.getState();
        if (afterSave.script?.project_id !== targetProjectId) {
          return;
        }
        if (afterSave.backendStatus !== "online") {
          if (mountedRef.current) setNote("后端已离线，无法执行质检");
          return;
        }
        if (afterSave.error || afterSave.isDirty) {
          if (mountedRef.current) setNote(afterSave.error ?? "请先保存当前修改后再执行质检");
          return;
        }
      }
      const res = await runAutoQa(targetProjectId, { maxRounds: 2, autoSynthesize: true });
      if (useProjectStore.getState().script?.project_id !== targetProjectId) {
        return;
      }
      const summary =
        res.reply ||
        (res.synthesized_ids.length
          ? `质检完成，重合成 ${res.synthesized_ids.length} 句`
          : "质检完成，无需修改");
      // 质检响应自带最新剧本（可能已改写/重合成），刷新音频缓存版本并落到 store 再刷新指标
      if (res.synthesized_ids.length > 0) {
        bumpAudioVersion(res.synthesized_ids);
      }
      setScript(res.script);
      if (mountedRef.current) {
        setNote(summary.length > 160 ? `${summary.slice(0, 160)}…` : summary);
        await load();
      }
    } catch (err) {
      if (mountedRef.current) {
        setNote(err instanceof Error ? err.message : "质检失败");
      }
    } finally {
      if (mountedRef.current) {
        setQaRunning(false);
      }
    }
  };

  const segmentation = metrics?.segmentation as Bag | undefined;
  const durationFit = metrics?.duration_fit as Bag | undefined;
  const audioHealth = metrics?.audio_health as Bag | undefined;
  const sourceGaps = metrics?.source_gaps as Bag | undefined;
  const issues = metrics?.issues as Bag | undefined;
  const references = (metrics?.references ?? {}) as Record<string, Bag>;

  const overlong = num(segmentation, "overlong_count");
  const anomalies = num(audioHealth, "anomaly_count");
  const earlyFinish = num(sourceGaps, "true_early_finish_count");
  const issueCount = num(issues, "issue_count");
  const fill = nested(durationFit, "fill_ratio");
  const durPct = nested(segmentation, "duration_seconds");
  const internal = nested(audioHealth, "internal_silence");
  const speedPct = nested(durationFit, "speed_factor");
  const earlyPct = nested(sourceGaps, "early_finish_seconds");

  const slowed = num(durationFit, "slowed_count");
  const sped = num(durationFit, "sped_count");
  const naturalGaps = num(sourceGaps, "natural_gap_count");

  return (
    <div>
      <div className="flex items-center gap-1.5 border-b border-white/[0.06] px-3.5 py-2">
        <Activity className="h-3.5 w-3.5 text-secondary" strokeWidth={1.5} />
        <span className="flex-1 text-[11px] text-secondary">
          {metrics
            ? `${metrics.segment_count} 句 · ${metrics.duration.toFixed(1)}s`
            : busy
              ? "读取中…"
              : "未读取"}
        </span>
        <button
          type="button"
          onClick={() => void load()}
          disabled={busy}
          title="重新读取质量指标"
          className="flex h-6 w-6 items-center justify-center rounded-[4px] text-secondary transition-colors hover:bg-[#363636] hover:text-primary disabled:opacity-45"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${busy ? "animate-spin" : ""}`} strokeWidth={1.5} />
        </button>
      </div>

      <Section title="体检概览">
        <Row
          label="问题总数"
          value={issueCount === null ? "—" : String(issueCount)}
          tone={
            issueCount === null
              ? undefined
              : issueCount === 0
                ? "ok"
                : issueCount > 40
                  ? "bad"
                  : "warn"
          }
        />
        <Row
          label="高严重度"
          value={num(issues, "high_severity") === null ? "—" : String(num(issues, "high_severity"))}
        />
        <Row
          label="超长段"
          value={overlong === null ? "—" : String(overlong)}
          tone={overlong === null ? undefined : overlong === 0 ? "ok" : "bad"}
        />
        <Row
          label="碎片段 (<1.25s)"
          value={
            num(segmentation, "tiny_count") === null ? "—" : String(num(segmentation, "tiny_count"))
          }
        />
        <Row label="链式边界占比" value={fmt(num(segmentation, "chained_boundary_ratio"))} />
        <Row
          label="说话人数"
          value={
            num(segmentation, "speakers") === null ? "—" : String(num(segmentation, "speakers"))
          }
        />
      </Section>

      <Section title="时长贴合">
        <Row label="填充率 p50" value={fmt(num(fill, "p50"), 3)} />
        <Row
          label="填充率 p10 / p90"
          value={`${fmt(num(fill, "p10"), 3)} / ${fmt(num(fill, "p90"), 3)}`}
        />
        <Row
          label="超槽"
          value={
            num(durationFit, "overflow_count") === null
              ? "—"
              : String(num(durationFit, "overflow_count"))
          }
          tone={
            num(durationFit, "overflow_count") === 0
              ? "ok"
              : (num(durationFit, "overflow_count") ?? 0) > 0
                ? "bad"
                : undefined
          }
          onClick={
            (num(durationFit, "overflow_count") ?? 0) > 0
              ? () => jumpToMatching("issue", (seg) => isSegmentOverflow(seg))
              : undefined
          }
        />
        <Row
          label="偏短"
          value={
            num(durationFit, "underflow_count") === null
              ? "—"
              : String(num(durationFit, "underflow_count"))
          }
          tone={(num(durationFit, "underflow_count") ?? 0) > 0 ? "warn" : undefined}
          onClick={
            (num(durationFit, "underflow_count") ?? 0) > 0
              ? () =>
                  jumpToMatching(
                    "issue",
                    (seg) => {
                      const slot = seg.end - seg.start;
                      return (
                        !seg.keep_original &&
                        seg.actual_duration != null &&
                        slot >= 1.0 &&
                        seg.actual_duration / slot < 0.74 &&
                        slot - seg.actual_duration >= 1.15
                      );
                    },
                    (seg) => !seg.keep_original && isSegmentTooShort(seg),
                  )
              : undefined
          }
        />
        <Row
          label="被迫减速 / 加速"
          value={`${slowed === null ? "—" : slowed} / ${sped === null ? "—" : sped}`}
          tone={sped !== null && sped > 4 ? "warn" : undefined}
        />
        <Row label="变速 p50" value={fmt(num(speedPct, "p50"), 3)} />
        <Row
          label="已合成"
          value={
            num(durationFit, "synthesized") === null ? "—" : String(num(durationFit, "synthesized"))
          }
        />
      </Section>

      <Section title="源音频留白（抢话/空隙）">
        <Row
          label="真实提前说完"
          value={earlyFinish === null ? "—" : String(earlyFinish)}
          tone={earlyFinish === null ? undefined : earlyFinish === 0 ? "ok" : "bad"}
        />
        <Row
          label="自然留白（正常）"
          value={naturalGaps === null ? "—" : String(naturalGaps)}
          tone={naturalGaps === null ? undefined : "ok"}
        />
        <Row
          label="大空隙总数 (>2.5s)"
          value={
            num(sourceGaps, "big_gap_count") === null
              ? "—"
              : String(num(sourceGaps, "big_gap_count"))
          }
        />
        <Row label="提前量 p50" value={sec(num(earlyPct, "p50"))} />
      </Section>

      <Section title="音频健康">
        <Row
          label="异常句"
          value={anomalies === null ? "—" : String(anomalies)}
          tone={anomalies === null ? undefined : anomalies === 0 ? "ok" : "bad"}
        />
        <Row
          label="内部静音 p50 / max"
          value={`${sec(num(internal, "p50"))} / ${sec(num(internal, "max"))}`}
        />
        <Row label="头部静音 p50" value={sec(num(nested(audioHealth, "lead_silence"), "p50"))} />
        <Row label="尾部静音 p50" value={sec(num(nested(audioHealth, "tail_silence"), "p50"))} />
        <Row label="活跃比 p50" value={fmt(num(nested(audioHealth, "active_ratio"), "p50"), 3)} />
        <Row
          label="已测量"
          value={num(audioHealth, "measured") === null ? "—" : String(num(audioHealth, "measured"))}
        />
      </Section>

      <Section title="切分时长分布">
        <Row label="p50 / p90" value={`${sec(num(durPct, "p50"))} / ${sec(num(durPct, "p90"))}`} />
        <Row label="max" value={sec(num(durPct, "max"))} />
        <Row
          label="待校对（角色/时间轴/对齐）"
          value={`${num(nested(segmentation, "needs_review"), "speaker") ?? 0}/${
            num(nested(segmentation, "needs_review"), "timing") ?? 0
          }/${num(nested(segmentation, "needs_review"), "alignment") ?? 0}`}
          onClick={
            script.segments.some((seg) => isSegmentNeedsReview(seg))
              ? () => jumpToMatching("review", (seg) => isSegmentNeedsReview(seg))
              : undefined
          }
        />
      </Section>

      <Section title="角色微调与参考音">
        {Object.entries(references).map(([spk, ref]) => {
          const finetuned = Boolean(ref?.finetuned);
          const emotions = (ref?.configured_emotions as string[] | undefined) ?? [];
          const name = (ref?.display_name as string | undefined) ?? spk;
          return (
            <div key={spk} className="flex h-6 items-center justify-between gap-2">
              <span className="truncate text-secondary" title={name}>
                {name}
                <span className="ml-1 text-muted">({num(ref as Bag, "segments") ?? 0}句)</span>
              </span>
              <span
                className={`shrink-0 font-mono text-[10px] ${finetuned ? "text-status-ready" : "text-status-warning"}`}
                title={`参考情绪：${emotions.join("、") || "无"}`}
              >
                {finetuned ? "已微调" : "零样本"}
              </span>
            </div>
          );
        })}
        {Object.keys(references).length === 0 && (
          <div className="py-1 text-muted">暂无角色数据</div>
        )}
      </Section>

      <div className="px-3.5 py-2.5">
        <button
          type="button"
          onClick={() => void handleAutoQa()}
          disabled={
            qaRunning ||
            isLoading ||
            isSynthesizing ||
            isExporting ||
            isPipelineRunning ||
            Boolean(activityRunningStage) ||
            backendStatus !== "online"
          }
          title="让导演 Agent 自动质检并修复问题片段（最多 2 轮，会自动重合成）"
          className="flex h-7 w-full items-center justify-center gap-1.5 rounded-[4px] border border-white/[0.08] bg-[#2C2C2C] px-2 text-[11px] text-primary transition-colors hover:bg-[#363636] disabled:opacity-45"
        >
          <span
            className="h-1.5 w-1.5 shrink-0 rounded-full"
            style={{ backgroundColor: qaRunning ? "#D4933D" : "#4FA882" }}
          />
          {qaRunning ? "质检中…" : "导演 Agent 自动质检"}
        </button>
        {note && (
          <div className="mt-2 break-words text-[10px] leading-relaxed text-secondary" title={note}>
            {note}
          </div>
        )}
      </div>
    </div>
  );
};

export default QualityPanel;
