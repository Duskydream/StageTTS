import { Check, History, RotateCcw, Search, Volume2, X } from "lucide-react";
import type React from "react";
import { useCallback, useEffect, useRef, useState } from "react";
import { fetchProjectHistory, getSubtitlesUrl } from "../../services/api";
import { getCacheBustedUrl, useProjectStore } from "../../store/useProjectStore";
import { useWorkflowStore } from "../../store/useWorkflowStore";
import type { ScriptSnapshotMeta, StemVolumes, SubtitleLayout } from "../../types/script";
import { isSegmentConfirmableReview, isSegmentNeedsReview } from "../../utils/segmentReview";
import { isSegmentOverflow, isSegmentTooShort } from "../../utils/synthesisIssues";
import { confirmAction } from "../modals/ConfirmDialog";
import { CharacterPanel } from "./CharacterPanel";
import { QualityPanel } from "./QualityPanel";
import { TranslationSettings } from "./TranslationSettings";

/**
 * 240px Premiere 项目抽屉（折叠分组 + 图标/计数筛选 + 搜索 + 历史快照恢复）。
 */
export const AssetBinPanel: React.FC = () => {
  const script = useProjectStore((s) => s.script);
  const selectedSegmentId = useProjectStore((s) => s.selectedSegmentId);
  const segmentFilter = useProjectStore((s) => s.segmentFilter);
  const setSegmentFilter = useProjectStore((s) => s.setSegmentFilter);
  const backendStatus = useProjectStore((s) => s.backendStatus);
  const mediaVersion = useProjectStore((s) => s.mediaVersion);
  const isDirty = useProjectStore((s) => s.isDirty);
  const isLoading = useProjectStore((s) => s.isLoading);
  const isSynthesizing = useProjectStore((s) => s.isSynthesizing);
  const isExporting = useProjectStore((s) => s.isExporting);
  const focusSegment = useProjectStore((s) => s.focusSegment);
  const saveProjectScript = useProjectStore((s) => s.saveProjectScript);
  const restoreSnapshot = useProjectStore((s) => s.restoreSnapshot);
  const updateStemVolume = useProjectStore((s) => s.updateStemVolume);
  const updateAutoDucking = useProjectStore((s) => s.updateAutoDucking);
  const confirmAllPendingReviews = useProjectStore((s) => s.confirmAllPendingReviews);

  const leftDrawer = useWorkflowStore((s) => s.leftDrawer);
  const isPipelineRunning = useWorkflowStore((s) => s.isPipelineRunning);
  const toggleLeftDrawer = useWorkflowStore((s) => s.toggleLeftDrawer);
  const [searchQuery, setSearchQuery] = useState("");
  const [subNote, setSubNote] = useState<string | null>(null);
  const [snapshots, setSnapshots] = useState<ScriptSnapshotMeta[]>([]);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyNote, setHistoryNote] = useState<string | null>(null);
  const historyReqRef = useRef(0);

  const projectId = script?.project_id ?? "";
  // 切换项目时清空上一个项目的快照列表、搜索词与提示，防止跨项目误恢复
  // biome-ignore lint/correctness/useExhaustiveDependencies: 仅在项目切换时重置抽屉局部状态
  useEffect(() => {
    historyReqRef.current += 1;
    setSnapshots([]);
    setHistoryOpen(false);
    setHistoryLoading(false);
    setHistoryNote(null);
    setSubNote(null);
    setSearchQuery("");
  }, [projectId]);

  const loadHistory = useCallback(async () => {
    if (!projectId || backendStatus !== "online") return;
    const reqId = ++historyReqRef.current;
    const targetProjectId = projectId;
    setHistoryLoading(true);
    setHistoryNote(null);
    try {
      const res = await fetchProjectHistory(targetProjectId);
      if (
        historyReqRef.current !== reqId ||
        useProjectStore.getState().script?.project_id !== targetProjectId
      ) {
        return;
      }
      setSnapshots(res.snapshots);
    } catch (err) {
      if (historyReqRef.current === reqId) {
        setHistoryNote(err instanceof Error ? err.message : "加载历史失败");
      }
    } finally {
      if (historyReqRef.current === reqId) {
        setHistoryLoading(false);
      }
    }
  }, [backendStatus, projectId]);

  useEffect(() => {
    if (historyOpen && projectId && backendStatus === "online") {
      void loadHistory();
    }
  }, [backendStatus, historyOpen, loadHistory, projectId]);

  if (!script || leftDrawer === "none") {
    return null;
  }

  const editsDisabled = isLoading || isSynthesizing || isExporting || isPipelineRunning;

  const handleDownloadSubtitles = async (layout: SubtitleLayout) => {
    if (backendStatus !== "online") {
      setSubNote("离线不可导出");
      return;
    }
    setSubNote(null);
    if (isDirty) {
      await saveProjectScript();
      const afterSave = useProjectStore.getState();
      if (afterSave.error || afterSave.isDirty) {
        setSubNote(afterSave.error ?? "请先保存");
        return;
      }
    }
    const link = document.createElement("a");
    link.href = getSubtitlesUrl(script.project_id, layout);
    link.download = `${script.project_id}_${layout}.ass`;
    document.body.appendChild(link);
    link.click();
    link.remove();
  };

  const reviewPendingCount = script.segments.filter((seg) => isSegmentNeedsReview(seg)).length;
  const confirmableReviewCount = script.segments.filter((seg) =>
    isSegmentConfirmableReview(seg),
  ).length;
  const pendingSynthCount = script.segments.filter(
    (seg) => !seg.keep_original && seg.status !== "ready",
  ).length;
  const issueCount = script.segments.filter(
    (seg) => seg.status === "error" || isSegmentOverflow(seg) || isSegmentTooShort(seg),
  ).length;

  const normalizedQuery = searchQuery.trim().toLowerCase();
  const filteredSegments = script.segments.filter((seg) => {
    if (segmentFilter === "review" && !isSegmentNeedsReview(seg)) return false;
    if (segmentFilter === "pending" && (seg.keep_original || seg.status === "ready")) return false;
    if (
      segmentFilter === "issue" &&
      !(seg.status === "error" || isSegmentOverflow(seg) || isSegmentTooShort(seg))
    ) {
      return false;
    }
    if (!normalizedQuery) return true;
    return (
      `#${seg.id}`.includes(normalizedQuery) ||
      seg.target_text.toLowerCase().includes(normalizedQuery) ||
      seg.orig_text.toLowerCase().includes(normalizedQuery)
    );
  });

  const stems = script.media.cinematic_stems;
  const stemVolumes = script.media.stem_volumes ?? { singing: 1, music: 1, effects: 1 };
  const autoDucking = script.media.auto_ducking ?? true;
  const stemControls: Array<{ key: keyof StemVolumes; label: string }> = [
    { key: "singing", label: "歌声" },
    { key: "music", label: "音乐" },
    { key: "effects", label: "音效" },
  ];
  const mediaRows: Array<{ label: string; ready: boolean; url?: string }> = [
    {
      label: "原片",
      ready: Boolean(script.media.source_video),
      url: script.media.source_video ?? undefined,
    },
    ...(stems
      ? [
          {
            label: "对白",
            ready: Boolean(stems.dialogue),
            url: getCacheBustedUrl(stems.dialogue, mediaVersion) ?? stems.dialogue,
          },
          {
            label: "歌声",
            ready: Boolean(stems.singing),
            url: getCacheBustedUrl(stems.singing, mediaVersion) ?? stems.singing,
          },
          {
            label: "音乐",
            ready: Boolean(stems.music),
            url: getCacheBustedUrl(stems.music, mediaVersion) ?? stems.music,
          },
          {
            label: "音效",
            ready: Boolean(stems.effects),
            url: getCacheBustedUrl(stems.effects, mediaVersion) ?? stems.effects,
          },
          {
            label: "背景",
            ready: Boolean(script.media.bgm_wav),
            url: getCacheBustedUrl(script.media.bgm_wav, mediaVersion) ?? undefined,
          },
        ]
      : [
          {
            label: "人声",
            ready: Boolean(script.media.vocals_wav),
            url: getCacheBustedUrl(script.media.vocals_wav, mediaVersion) ?? undefined,
          },
          {
            label: "背景",
            ready: Boolean(script.media.bgm_wav),
            url: getCacheBustedUrl(script.media.bgm_wav, mediaVersion) ?? undefined,
          },
        ]),
    {
      label: "成片",
      ready: Boolean(script.media.output_video),
      url: getCacheBustedUrl(script.media.output_video, mediaVersion) ?? undefined,
    },
  ];

  return (
    <div className="flex h-full w-60 shrink-0 flex-col bg-[#222222] text-[12px]">
      <div className="flex h-8 shrink-0 items-center justify-between border-b border-white/[0.06] px-3.5">
        <span className="text-[12px] font-medium text-primary">
          {leftDrawer === "characters" ? "角色" : leftDrawer === "quality" ? "质量看板" : "素材"}
        </span>
        <button
          type="button"
          title="收起"
          aria-label="收起"
          onClick={() => toggleLeftDrawer(leftDrawer)}
          className="flex h-6 w-6 items-center justify-center rounded-[4px] text-secondary transition-colors hover:bg-[#363636] hover:text-primary"
        >
          <X className="h-3.5 w-3.5" strokeWidth={1.5} />
        </button>
      </div>

      <div className="flex-1 overflow-y-auto">
        {leftDrawer === "characters" ? (
          <CharacterPanel key={script.project_id} script={script} />
        ) : leftDrawer === "quality" ? (
          <QualityPanel key={script.project_id} script={script} />
        ) : (
          <div>
            <TranslationSettings key={script.project_id} script={script} />

            <details className="border-b border-dashed border-white/[0.08] px-3.5 py-2.5 text-[11px]">
              <summary className="cursor-pointer select-none text-primary">媒体轨</summary>
              <div className="mt-2 divide-y divide-white/[0.05]">
                {mediaRows.map((row) => (
                  <div key={row.label} className="flex h-7 items-center justify-between">
                    <span className="text-secondary">{row.label}</span>
                    <span className="flex items-center gap-1.5">
                      <span
                        className={`h-1.5 w-1.5 rounded-full ${row.ready ? "bg-status-ready" : "bg-[#555555]"}`}
                      />
                      {row.url && (
                        <a
                          href={row.url}
                          target="_blank"
                          rel="noreferrer"
                          title={`预览${row.label}`}
                          aria-label={`预览${row.label}`}
                          className="text-secondary hover:text-primary"
                        >
                          <Volume2 className="h-3 w-3" strokeWidth={1.5} />
                        </a>
                      )}
                    </span>
                  </div>
                ))}
              </div>
            </details>

            <details className="border-b border-dashed border-white/[0.08] px-3.5 py-2.5 text-[11px]">
              <summary className="cursor-pointer select-none text-primary">混音与字幕</summary>
              <div className="mt-2 space-y-2">
                {stems && (
                  <div className="space-y-1.5">
                    {stemControls.map((item) => {
                      const value = stemVolumes[item.key] ?? 1;
                      return (
                        <div key={item.key} className="flex items-center gap-2">
                          <span className="w-7 shrink-0 text-secondary">{item.label}</span>
                          <input
                            aria-label={`${item.label}轨音量`}
                            type="range"
                            disabled={editsDisabled}
                            min={0}
                            max={2}
                            step={0.05}
                            value={value}
                            onChange={(e) => updateStemVolume(item.key, Number(e.target.value))}
                            className="min-w-0 flex-1 disabled:opacity-45"
                          />
                          <span className="w-8 shrink-0 text-right font-mono tabular-nums text-[10px] text-secondary">
                            {Math.round(value * 100)}%
                          </span>
                        </div>
                      );
                    })}
                  </div>
                )}
                <label className="flex cursor-pointer items-center justify-between gap-2 text-primary">
                  <span className="text-secondary">人声闪避</span>
                  <input
                    type="checkbox"
                    disabled={editsDisabled}
                    checked={autoDucking}
                    onChange={(e) => updateAutoDucking(e.target.checked)}
                    className="h-3.5 w-3.5 disabled:opacity-45"
                  />
                </label>

                <div className="flex items-center justify-between gap-2 pt-0.5">
                  <span className="text-secondary">ASS</span>
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      disabled={editsDisabled || backendStatus !== "online"}
                      onClick={() => void handleDownloadSubtitles("target")}
                      className="rounded-[3px] border border-white/[0.08] bg-[#2C2C2C] px-2 py-0.5 text-primary transition-colors hover:bg-[#363636] disabled:opacity-40"
                    >
                      单语
                    </button>
                    <button
                      type="button"
                      disabled={editsDisabled || backendStatus !== "online"}
                      onClick={() => void handleDownloadSubtitles("bilingual")}
                      className="rounded-[3px] border border-white/[0.08] bg-[#2C2C2C] px-2 py-0.5 text-primary transition-colors hover:bg-[#363636] disabled:opacity-40"
                    >
                      双语
                    </button>
                  </div>
                </div>
                {subNote && <div className="text-status-warning">{subNote}</div>}
              </div>
            </details>

            <details
              key={projectId}
              className="border-b border-dashed border-white/[0.08] px-3.5 py-2.5 text-[11px]"
              onToggle={(e) => {
                setHistoryOpen(e.currentTarget.open);
              }}
            >
              <summary className="flex cursor-pointer select-none items-center justify-between text-primary">
                <span className="flex items-center gap-1">
                  <History className="h-3 w-3 text-secondary" strokeWidth={1.5} />
                  <span>历史快照</span>
                </span>
                <span className="flex items-center gap-1.5">
                  {snapshots.length > 0 && (
                    <span className="font-mono text-[10px] text-muted">{snapshots.length}</span>
                  )}
                  {historyOpen && backendStatus === "online" && (
                    <button
                      type="button"
                      disabled={historyLoading}
                      onClick={(e) => {
                        e.preventDefault();
                        void loadHistory();
                      }}
                      className="rounded-[3px] px-1 text-[10px] text-secondary hover:bg-[#333333] hover:text-primary disabled:opacity-40"
                    >
                      刷新
                    </button>
                  )}
                </span>
              </summary>
              <div className="mt-2 space-y-1.5">
                {backendStatus !== "online" ? (
                  <div className="text-[10px] text-muted">离线模式不可读取快照</div>
                ) : historyLoading ? (
                  <div className="text-[10px] text-muted">加载中…</div>
                ) : snapshots.length === 0 ? (
                  <div className="text-[10px] text-muted">暂无历史快照</div>
                ) : (
                  <ul className="max-h-36 space-y-1 overflow-y-auto">
                    {snapshots.map((snap) => (
                      <li
                        key={snap.snapshot_id}
                        className="flex items-center justify-between gap-1.5 rounded-[3px] bg-[#181818] px-2 py-1"
                      >
                        <div className="min-w-0 flex-1">
                          <div className="truncate text-[10px] text-primary" title={snap.label}>
                            {snap.label || snap.snapshot_id}
                          </div>
                          <div className="truncate font-mono text-[10px] text-muted">
                            {snap.segment_count} 句 ·{" "}
                            {new Date(snap.created_at).toLocaleTimeString("zh-CN", {
                              hour12: false,
                            })}
                          </div>
                        </div>
                        <button
                          type="button"
                          disabled={editsDisabled}
                          title="回滚到此快照"
                          onClick={async () => {
                            const ok = await confirmAction({
                              title: "恢复历史快照？",
                              message: `确定回滚至快照「${snap.label || snap.snapshot_id}」？当前状态会保留在撤销栈中。`,
                              confirmLabel: "恢复快照",
                            });
                            if (!ok) {
                              return;
                            }
                            const restored = await restoreSnapshot(snap.snapshot_id);
                            if (restored) void loadHistory();
                          }}
                          className="flex h-5 shrink-0 items-center gap-0.5 rounded-[3px] bg-[#2C2C2C] px-1.5 text-[10px] text-secondary hover:bg-[#383838] hover:text-primary disabled:opacity-40"
                        >
                          <RotateCcw className="h-2.5 w-2.5" strokeWidth={1.6} />
                          <span>恢复</span>
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
                {historyNote && (
                  <div className="text-[10px] text-status-warning">{historyNote}</div>
                )}
              </div>
            </details>

            <details className="p-3.5" open>
              <summary className="mb-2 flex cursor-pointer select-none items-center justify-between gap-2 text-[11px] font-medium text-primary">
                <span>台词 ({script.segments.length})</span>
                {confirmableReviewCount > 0 && (
                  <button
                    type="button"
                    disabled={editsDisabled}
                    title={`一键确认全部 ${confirmableReviewCount} 条待校对`}
                    onClick={(e) => {
                      e.preventDefault();
                      confirmAllPendingReviews();
                    }}
                    className="flex items-center gap-1 rounded-[3px] border border-white/[0.08] bg-[#2C2C2C] px-1.5 py-0.5 font-mono text-[10px] text-primary hover:bg-[#363636] disabled:opacity-40"
                  >
                    <Check className="h-3 w-3 text-status-ready" strokeWidth={1.6} />
                    <span>{confirmableReviewCount}</span>
                  </button>
                )}
              </summary>

              <div className="relative mb-2">
                <Search
                  className="pointer-events-none absolute left-2 top-1/2 h-3 w-3 -translate-y-1/2 text-muted"
                  strokeWidth={1.5}
                />
                <input
                  type="search"
                  aria-label="搜索台词"
                  placeholder="搜索 #编号 / 译文 / 原文…"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  className="h-6 w-full rounded-[4px] border border-white/[0.07] bg-[#181818] pl-6 pr-2 text-[11px] text-primary placeholder:text-muted focus:border-white/25 focus:outline-none"
                />
              </div>

              <div className="mb-2 grid grid-cols-4 gap-0.5 rounded-[4px] bg-[#181818] p-0.5 text-[10px]">
                {(
                  [
                    { id: "all", label: "全部", count: script.segments.length },
                    { id: "review", label: "校对", count: reviewPendingCount },
                    { id: "pending", label: "待配", count: pendingSynthCount },
                    { id: "issue", label: "异常", count: issueCount },
                  ] as const
                ).map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setSegmentFilter(tab.id)}
                    className={`rounded-[3px] px-1 py-1 font-mono tabular-nums transition-colors ${
                      segmentFilter === tab.id
                        ? "bg-[#333333] text-[#FFFFFF]"
                        : "text-secondary hover:text-primary"
                    }`}
                  >
                    {tab.label}({tab.count})
                  </button>
                ))}
              </div>

              <div className="space-y-0.5">
                {filteredSegments.length === 0 ? (
                  <div className="py-3 text-center text-[11px] text-muted">无匹配</div>
                ) : (
                  filteredSegments.map((seg) => {
                    const needsReview = isSegmentNeedsReview(seg);
                    const overflow = isSegmentOverflow(seg);
                    const tooShort = isSegmentTooShort(seg);
                    const isSelected = seg.id === selectedSegmentId;
                    return (
                      <button
                        key={seg.id}
                        type="button"
                        onClick={() => focusSegment(seg.id)}
                        className={`flex h-7 w-full items-center justify-between gap-1.5 rounded-[4px] px-2 text-left text-[11px] transition-colors ${
                          isSelected
                            ? "bg-[#333333] text-primary"
                            : "text-secondary hover:bg-[#2C2C2C] hover:text-primary"
                        }`}
                      >
                        <span className="min-w-0 flex-1 truncate">
                          <span className="font-mono tabular-nums text-muted">#{seg.id}</span>{" "}
                          {seg.target_text}
                        </span>
                        <span className="flex shrink-0 items-center gap-1">
                          {needsReview && (
                            <span
                              title="待校对"
                              className="h-1.5 w-1.5 rounded-full bg-status-warning"
                            />
                          )}
                          {(overflow || tooShort) && (
                            <span
                              title={overflow ? "超时" : "过短"}
                              className={`h-1.5 w-1.5 rounded-full ${overflow ? "bg-status-error" : "bg-status-warning"}`}
                            />
                          )}
                          <span className="font-mono tabular-nums text-[10px] text-muted">
                            {seg.start.toFixed(1)}s
                          </span>
                        </span>
                      </button>
                    );
                  })
                )}
              </div>
            </details>
          </div>
        )}
      </div>
    </div>
  );
};
