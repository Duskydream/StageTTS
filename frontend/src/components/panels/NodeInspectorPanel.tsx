import { Check, Copy, Loader2, Terminal } from "lucide-react";
import type React from "react";
import { useEffect, useMemo, useRef, useState } from "react";
import { useWorkflowStore } from "../../store/useWorkflowStore";

const STAGE_LABELS: Record<string, string> = {
  parse: "解析",
  translate: "翻译",
  synthesize: "合成",
  finetune: "微调",
  qa: "质检",
  segment: "切分",
  export: "导出",
  verify: "校验",
  analyze: "分析",
  system: "系统",
};

const LEVEL_CLASS: Record<string, string> = {
  success: "text-status-ready",
  warn: "text-status-warning",
  error: "text-status-error",
};

/**
 * 项目运行日志面板（后端权威时间线）。
 * 日志来自 GET/SSE /activity，关闭前端、刷新或退出项目后重新打开都会自动恢复；
 * 自动滚底跟踪最新日志 ID（满 400 条依然有效），用户上滑查阅历史时不会强制拉回底部。
 */
export const PipelineLogsPanel: React.FC = () => {
  const pipelineLogs = useWorkflowStore((s) => s.pipelineLogs);
  const runningStage = useWorkflowStore((s) => s.activityRunningStage);
  const activityProjectId = useWorkflowStore((s) => s.activityProjectId);
  const scrollRef = useRef<HTMLDivElement>(null);
  const pinnedToBottomRef = useRef(true);
  const copiedTimerRef = useRef<number | null>(null);
  const [onlyIssues, setOnlyIssues] = useState(false);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    return () => {
      if (copiedTimerRef.current !== null) {
        window.clearTimeout(copiedTimerRef.current);
      }
    };
  }, []);

  // biome-ignore lint/correctness/useExhaustiveDependencies: 切换项目时重新贴底跟踪新项目日志
  useEffect(() => {
    pinnedToBottomRef.current = true;
  }, [activityProjectId]);

  const displayedLogs = useMemo(
    () =>
      onlyIssues
        ? pipelineLogs.filter((log) => log.level === "warn" || log.level === "error")
        : pipelineLogs,
    [onlyIssues, pipelineLogs],
  );
  const lastLogId = displayedLogs[displayedLogs.length - 1]?.id ?? null;

  // 新日志到达、过滤切换或切项目且贴近底部时自动滚底（依赖 lastLogId，避免满 400 条后 length 不变失效）
  // biome-ignore lint/correctness/useExhaustiveDependencies: 仅在最新日志条目、筛选条件或项目变化时滚底
  useEffect(() => {
    const node = scrollRef.current;
    if (node && pinnedToBottomRef.current) {
      node.scrollTop = node.scrollHeight;
    }
  }, [lastLogId, onlyIssues, activityProjectId]);

  const handleScroll = () => {
    const node = scrollRef.current;
    if (!node) return;
    pinnedToBottomRef.current = node.scrollHeight - node.scrollTop - node.clientHeight < 28;
  };

  const handleCopy = async () => {
    const text = displayedLogs
      .map(
        (log) =>
          `[${log.timestamp}]${log.stage ? ` [${STAGE_LABELS[log.stage] ?? log.stage}]` : ""} ${log.message}`,
      )
      .join("\n");
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      if (copiedTimerRef.current !== null) {
        window.clearTimeout(copiedTimerRef.current);
      }
      copiedTimerRef.current = window.setTimeout(() => {
        setCopied(false);
        copiedTimerRef.current = null;
      }, 1800);
    } catch {
      // clipboard unavailable
    }
  };

  return (
    <div className="flex h-full flex-col bg-[#1E1E1E] py-2.5 pl-3 pr-3.5 text-[12px]">
      <div className="mb-2 flex items-center justify-between gap-2 text-[11px] font-medium text-secondary">
        <span className="flex items-center gap-1.5">
          <Terminal className="h-3.5 w-3.5 text-secondary" strokeWidth={1.5} />
          <span>日志</span>
          <span className="font-mono text-[10px] text-muted">({displayedLogs.length})</span>
        </span>
        <div className="flex items-center gap-1.5">
          {runningStage && (
            <span className="flex shrink-0 items-center gap-1 text-status-warning">
              <Loader2 className="h-3 w-3 animate-spin" strokeWidth={1.5} />
              {STAGE_LABELS[runningStage] ?? runningStage}进行中
            </span>
          )}
          <button
            type="button"
            onClick={() => setOnlyIssues((prev) => !prev)}
            title="仅查看警告与错误日志"
            className={`rounded-[3px] px-1.5 py-0.5 text-[10px] transition-colors ${
              onlyIssues
                ? "bg-[#333333] text-status-warning"
                : "text-muted hover:bg-[#2A2A2A] hover:text-primary"
            }`}
          >
            {onlyIssues ? "仅异常" : "全部"}
          </button>
          <button
            type="button"
            disabled={displayedLogs.length === 0}
            onClick={() => void handleCopy()}
            title="复制当前日志"
            aria-label="复制当前日志"
            className="flex h-5 w-5 items-center justify-center rounded-[3px] text-muted transition-colors hover:bg-[#2A2A2A] hover:text-primary disabled:opacity-35"
          >
            {copied ? (
              <Check className="h-3 w-3 text-status-ready" strokeWidth={1.6} />
            ) : (
              <Copy className="h-3 w-3" strokeWidth={1.5} />
            )}
          </button>
        </div>
      </div>
      <div
        ref={scrollRef}
        onScroll={handleScroll}
        className="flex-1 space-y-1.5 overflow-y-auto rounded-[4px] bg-[#141414] p-2.5 font-mono tabular-nums text-[11px]"
      >
        {displayedLogs.length === 0 && (
          <div className="text-muted">
            {onlyIssues
              ? "暂无警告或错误日志。"
              : "暂无运行记录。启动解析、翻译、合成或微调后，日志会实时出现在这里。"}
          </div>
        )}
        {displayedLogs.map((log) => (
          <div key={log.id} className="flex items-start gap-1.5 leading-relaxed">
            <span className="shrink-0 text-muted">[{log.timestamp}]</span>
            {log.stage && (
              <span className="shrink-0 rounded-[2px] bg-[#262626] px-1 text-[10px] text-secondary">
                {STAGE_LABELS[log.stage] ?? log.stage}
              </span>
            )}
            <span className={LEVEL_CLASS[log.level] ?? "text-primary"}>{log.message}</span>
          </div>
        ))}
      </div>
    </div>
  );
};
