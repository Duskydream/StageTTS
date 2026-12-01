import { SlidersHorizontal, Sparkles, Terminal } from "lucide-react";
import type React from "react";
import { useWorkflowStore } from "../../store/useWorkflowStore";
import { Inspector } from "../Inspector";
import { PipelineLogsPanel } from "../panels/NodeInspectorPanel";
import { AgentAssistantPanel } from "./AgentAssistantPanel";

/**
 * 剪辑视图右侧面板：在「检查器」「AI 助手」与「运行日志」之间切换。
 */
export const EditingRightPanel: React.FC = () => {
  const rightTab = useWorkflowStore((s) => s.rightTab);
  const setRightTab = useWorkflowStore((s) => s.setRightTab);
  const runningStage = useWorkflowStore((s) => s.activityRunningStage);

  const tabs = [
    { id: "inspector" as const, label: "检查器", icon: SlidersHorizontal },
    { id: "agent" as const, label: "助手", icon: Sparkles },
    { id: "logs" as const, label: "日志", icon: Terminal },
  ];

  return (
    <div className="flex h-full min-h-0 flex-col bg-[#222222]">
      <div className="flex h-8 shrink-0 items-center gap-0.5 border-b border-white/[0.06] px-2">
        {tabs.map((tab) => {
          const Icon = tab.icon;
          const active = rightTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => setRightTab(tab.id)}
              className={`flex h-6 items-center gap-1 rounded-[4px] px-2 text-[11px] transition-colors ${
                active
                  ? "bg-[#333333] font-medium text-[#FFFFFF]"
                  : "text-secondary hover:bg-[#2C2C2C] hover:text-primary"
              }`}
            >
              <Icon className="h-3 w-3" strokeWidth={1.5} />
              <span>{tab.label}</span>
              {tab.id === "logs" && runningStage && (
                <span
                  className="ml-0.5 h-1.5 w-1.5 animate-pulse rounded-full bg-status-warning"
                  title={`正在执行：${runningStage}`}
                />
              )}
            </button>
          );
        })}
      </div>
      <div className="min-h-0 flex-1 overflow-hidden">
        {rightTab === "logs" ? (
          <PipelineLogsPanel />
        ) : rightTab === "agent" ? (
          <AgentAssistantPanel />
        ) : (
          <Inspector />
        )}
      </div>
    </div>
  );
};

export default EditingRightPanel;
