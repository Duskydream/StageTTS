import { Loader2, Terminal } from "lucide-react";
import type React from "react";
import { useEffect, useRef } from "react";
import { useWorkflowStore } from "../../store/useWorkflowStore";

const STAGE_LABELS: Record<string, string> = {
  parse: "解析",
  translate: "翻译",
  synthesize: "合成",
  finetune: "微调",
  qa: "质检",
  segment: "切分",
  export: "导出",
  system: "系统",
};

const LEVEL_CLASS: Record<string, string> = {
  success: "text-status-ready",
  warn: "text-status-warning",
  error: "text-status-error",
};

/**
 * 项目运行日志面板（后端权威时间线）。
 * 日志来自 GET/SSE /activity，关闭前端、刷新或退出项目后重新打开都会自动恢复，
 * 因此长流程（解析/翻译/合成/微调）跑到哪一步始终可追溯。
 */
export const PipelineLogsPanel: React.FC = () => {
  const pipelineLogs = useWorkflowStore((s) => s.pipelineLogs);
  const runningStage = useWorkflowStore((s) => s.activityRunningStage);
  const scrollRef = useRef<HTMLDivElement>(null);

  // 新日志到达时自动滚到底部
  // biome-ignore lint/correctness/useExhaustiveDependencies: 以日志条数变化作为滚动触发器，effect 体内无需引用它
  useEffect(() => {
    const node = scrollRef.current;
    if (node) node.scrollTop = node.scrollHeight;
  }, [pipelineLogs.length]);

  return (
    <div className="flex h-full flex-col bg-[#1E1E1E] py-2.5 pl-3 pr-3.5 text-[12px]">
      <div className="mb-2 flex items-center justify-between gap-2 text-[11px] font-medium text-secondary">
        <span className="flex items-center gap-1.5">
          <Terminal className="h-3.5 w-3.5 text-secondary" strokeWidth={1.5} />
          <span>日志</span>
          <span className="font-mono text-[10px] text-muted">({pipelineLogs.length})</span>
        </span>
        {runningStage && (
          <span className="flex shrink-0 items-center gap-1 text-status-warning">
            <Loader2 className="h-3 w-3 animate-spin" strokeWidth={1.5} />
            {STAGE_LABELS[runningStage] ?? runningStage}进行中
          </span>
        )}
      </div>
      <div
        ref={scrollRef}
        className="flex-1 space-y-1.5 overflow-y-auto rounded-[4px] bg-[#141414] p-2.5 font-mono tabular-nums text-[11px]"
      >
        {pipelineLogs.length === 0 && (
          <div className="text-muted">
            暂无运行记录。启动解析、翻译、合成或微调后，日志会实时出现在这里。
          </div>
        )}
        {pipelineLogs.map((log) => (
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
