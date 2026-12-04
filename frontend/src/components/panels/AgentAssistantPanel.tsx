import { Loader2, Send, Sparkles, Trash2, Wrench } from "lucide-react";
import type React from "react";
import { useEffect, useRef, useState } from "react";
import { create } from "zustand";
import { sendAgentChat } from "../../services/api";
import { useProjectStore } from "../../store/useProjectStore";
import { useWorkflowStore } from "../../store/useWorkflowStore";
import type { ToolCallLog } from "../../types/script";

interface ChatTurn {
  id: string;
  role: "user" | "assistant";
  content: string;
  toolLogs?: ToolCallLog[];
  synthesizedIds?: number[];
  error?: boolean;
}

const EMPTY_TURNS: ChatTurn[] = [];

interface AgentChatStoreState {
  messagesByProject: Record<string, ChatTurn[]>;
  sendingByProject: Record<string, boolean>;
  autoSynthesize: boolean;
  setAutoSynthesize: (value: boolean) => void;
  appendMessage: (projectId: string, turn: ChatTurn) => void;
  setSending: (projectId: string, sending: boolean) => void;
  clearProject: (projectId: string) => void;
}

const useAgentChatStore = create<AgentChatStoreState>((set) => ({
  messagesByProject: {},
  sendingByProject: {},
  autoSynthesize: true,
  setAutoSynthesize: (autoSynthesize) => set({ autoSynthesize }),
  appendMessage: (projectId, turn) =>
    set((state) => ({
      messagesByProject: {
        ...state.messagesByProject,
        [projectId]: [...(state.messagesByProject[projectId] ?? []), turn],
      },
    })),
  setSending: (projectId, sending) =>
    set((state) => ({
      sendingByProject: {
        ...state.sendingByProject,
        [projectId]: sending,
      },
    })),
  clearProject: (projectId) =>
    set((state) => {
      const next = { ...state.messagesByProject };
      delete next[projectId];
      return { messagesByProject: next };
    }),
}));

/**
 * AI 导演精修助手面板：对接 /api/projects/{id}/agent/chat，
 * 按项目持久化对话历史与发送状态（切换右侧标签不丢失记录与在途回复）。
 */
export const AgentAssistantPanel: React.FC = () => {
  const script = useProjectStore((s) => s.script);
  const previewMode = useProjectStore((s) => s.previewMode);
  const selectedSegmentId = useProjectStore((s) => s.selectedSegmentId);
  const backendStatus = useProjectStore((s) => s.backendStatus);
  const isLoading = useProjectStore((s) => s.isLoading);
  const isSynthesizing = useProjectStore((s) => s.isSynthesizing);
  const isExporting = useProjectStore((s) => s.isExporting);
  const saveProjectScript = useProjectStore((s) => s.saveProjectScript);
  const setScript = useProjectStore((s) => s.setScript);
  const commitHistoryCheckpoint = useProjectStore((s) => s.commitHistoryCheckpoint);
  const bumpAudioVersion = useProjectStore((s) => s.bumpAudioVersion);
  const bumpMediaVersion = useProjectStore((s) => s.bumpMediaVersion);
  const pipelineRunning = useWorkflowStore((s) => s.isPipelineRunning);
  const activityRunningStage = useWorkflowStore((s) => s.activityRunningStage);

  const projectId = script?.project_id ?? "";
  const messages = useAgentChatStore((s) =>
    projectId ? (s.messagesByProject[projectId] ?? EMPTY_TURNS) : EMPTY_TURNS,
  );
  const sending = useAgentChatStore((s) =>
    projectId ? Boolean(s.sendingByProject[projectId]) : false,
  );
  const autoSynthesize = useAgentChatStore((s) => s.autoSynthesize);
  const setAutoSynthesize = useAgentChatStore((s) => s.setAutoSynthesize);
  const appendMessage = useAgentChatStore((s) => s.appendMessage);
  const setSending = useAgentChatStore((s) => s.setSending);
  const clearProject = useAgentChatStore((s) => s.clearProject);

  const [input, setInput] = useState("");
  const listRef = useRef<HTMLDivElement>(null);

  const lastMessageId = messages[messages.length - 1]?.id ?? null;
  // biome-ignore lint/correctness/useExhaustiveDependencies: 新消息加入或切换项目时滚到底部
  useEffect(() => {
    const el = listRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [lastMessageId, projectId]);

  if (!script) {
    return (
      <div className="flex h-full items-center justify-center bg-[#222222] p-4 text-[12px] text-muted">
        请先打开项目
      </div>
    );
  }

  const disabled =
    sending ||
    backendStatus !== "online" ||
    isLoading ||
    isSynthesizing ||
    isExporting ||
    pipelineRunning ||
    Boolean(activityRunningStage);

  const sendMessage = async (rawText: string) => {
    const text = rawText.trim();
    const targetProjectId = script.project_id;
    if (!text || disabled || useAgentChatStore.getState().sendingByProject[targetProjectId]) return;
    const userTurn: ChatTurn = {
      id: `u-${Date.now()}`,
      role: "user",
      content: text,
    };
    appendMessage(targetProjectId, userTurn);
    setInput("");
    setSending(targetProjectId, true);
    try {
      if (useProjectStore.getState().isDirty) {
        await saveProjectScript();
        const afterSave = useProjectStore.getState();
        if (afterSave.script?.project_id !== targetProjectId) {
          throw new Error("项目已切换，已取消发送");
        }
        if (afterSave.backendStatus !== "online") {
          throw new Error("后端已离线，请重新连接后再发送");
        }
        if (afterSave.error || afterSave.isDirty) {
          throw new Error(afterSave.error ?? "请先保存当前修改");
        }
      }
      const res = await sendAgentChat(targetProjectId, text, autoSynthesize);
      const latest = useProjectStore.getState();
      if (latest.script?.project_id === targetProjectId) {
        const hasStageChange = res.tool_logs.some((log) =>
          ["apply_stage_template", "update_stage_layers", "choreograph_stage"].includes(
            log.tool_name,
          ),
        );
        if (latest.isDirty || res.tool_logs.length > 0) {
          commitHistoryCheckpoint();
        }
        if (res.synthesized_ids.length > 0) {
          bumpAudioVersion(res.synthesized_ids);
        }
        if (hasStageChange || res.tool_logs.some((log) => log.tool_name === "render_final_video")) {
          bumpMediaVersion();
        }
        setScript(res.script);
      }
      appendMessage(targetProjectId, {
        id: `a-${Date.now()}`,
        role: "assistant",
        content: res.reply || "已按指令更新剧本。",
        toolLogs: res.tool_logs,
        synthesizedIds: res.synthesized_ids,
      });
    } catch (err) {
      appendMessage(targetProjectId, {
        id: `e-${Date.now()}`,
        role: "assistant",
        content: err instanceof Error ? err.message : "请求失败",
        error: true,
      });
    } finally {
      setSending(targetProjectId, false);
    }
  };

  const quickPrompts =
    previewMode === "stage"
      ? [
          "切到双人播客模板，把字幕字号调大到 44 并打开音频频谱",
          "把演播大屏放在左侧、主播移到右侧并开启自动跟焦",
          "按全片对白情绪帮我编排克制的机位切换和角色动作",
        ]
      : [
          selectedSegmentId !== null
            ? `将片段 #${selectedSegmentId} 的台词改得更口语自然，严格贴合时间槽`
            : "润色全片对白，使其更自然口语化",
          "检查并精简所有超时片段的译文，防止语速过快",
          "核对全片情绪标注，修正明显违和的句子",
        ];

  return (
    <div className="flex h-full flex-col bg-[#222222] text-[12px]">
      <div ref={listRef} className="flex-1 space-y-2.5 overflow-y-auto px-3 py-3 text-[11px]">
        {messages.length === 0 ? (
          <div className="space-y-2.5 py-2">
            <div className="flex items-center gap-1.5 text-secondary">
              <Sparkles className="h-3.5 w-3.5 text-[#8BB5DE]" strokeWidth={1.5} />
              <span className="font-medium text-primary">AI 导演精修助手</span>
            </div>
            <p className="leading-relaxed text-muted">
              支持直接下达自然语言指令修改台词、情绪、语速，并按需自动触发单句重合成。
            </p>
            <div className="space-y-1.5 pt-1">
              {quickPrompts.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  disabled={disabled}
                  onClick={() => void sendMessage(prompt)}
                  className="block w-full rounded-[4px] border border-white/[0.07] bg-[#1A1A1A] px-2.5 py-1.5 text-left text-[11px] text-secondary transition-colors hover:border-white/15 hover:bg-[#2A2A2A] hover:text-primary disabled:opacity-45"
                >
                  {prompt}
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((msg) => (
            <div
              key={msg.id}
              className={`rounded-[4px] px-2.5 py-2 leading-relaxed ${
                msg.role === "user"
                  ? "ml-6 bg-[#2C2C2C] text-primary"
                  : msg.error
                    ? "border border-status-error/35 bg-status-error/10 text-status-error"
                    : "bg-[#181818] text-primary"
              }`}
            >
              <div className="whitespace-pre-wrap break-words">{msg.content}</div>
              {msg.toolLogs && msg.toolLogs.length > 0 && (
                <div className="mt-1.5 flex flex-wrap gap-1 border-t border-white/[0.06] pt-1.5 font-mono text-[10px] text-muted">
                  <span className="flex items-center gap-0.5 text-secondary">
                    <Wrench className="h-2.5 w-2.5" strokeWidth={1.6} />
                    调用 {msg.toolLogs.length} 次
                  </span>
                  {msg.synthesizedIds && msg.synthesizedIds.length > 0 && (
                    <span className="text-status-ready">
                      · 已重配 #{msg.synthesizedIds.join(", #")}
                    </span>
                  )}
                </div>
              )}
            </div>
          ))
        )}
        {sending && (
          <div className="flex items-center gap-1.5 px-1 text-[11px] text-secondary">
            <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={1.5} />
            <span>导演 Agent 思考并执行中…</span>
          </div>
        )}
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          void sendMessage(input);
        }}
        className="shrink-0 space-y-1.5 border-t border-white/[0.06] bg-[#1E1E1E] p-2.5"
      >
        <textarea
          rows={2}
          disabled={disabled}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
              e.preventDefault();
              void sendMessage(input);
            } else if (e.key === "Escape") {
              e.currentTarget.blur();
            }
          }}
          placeholder={
            backendStatus === "online"
              ? "输入指令，如“把 #3 改短两字并重配”(Ctrl+Enter 发送)"
              : "后端离线，暂不可用"
          }
          className="w-full resize-none rounded-[4px] border border-white/[0.08] bg-[#161616] px-2 py-1.5 text-[11px] text-primary placeholder:text-muted focus:border-white/25 focus:outline-none disabled:opacity-50"
        />
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <label className="flex cursor-pointer items-center gap-1.5 text-[10px] text-secondary">
              <input
                type="checkbox"
                checked={autoSynthesize}
                disabled={disabled}
                onChange={(e) => setAutoSynthesize(e.target.checked)}
                className="h-3 w-3"
              />
              <span>改完自动重配</span>
            </label>
            {messages.length > 0 && !sending && (
              <button
                type="button"
                title="清空当前项目对话记录"
                onClick={() => clearProject(projectId)}
                className="flex h-5 items-center gap-0.5 rounded-[3px] px-1 text-[10px] text-muted transition-colors hover:bg-[#2C2C2C] hover:text-primary"
              >
                <Trash2 className="h-2.5 w-2.5" strokeWidth={1.5} />
                <span>清空</span>
              </button>
            )}
          </div>
          <button
            type="submit"
            disabled={disabled || !input.trim()}
            className="flex h-6 items-center gap-1 rounded-[4px] bg-[#3A6EA5] px-2.5 text-[11px] font-medium text-white transition-colors hover:bg-[#467DB8] disabled:opacity-45"
          >
            <Send className="h-3 w-3" strokeWidth={1.6} />
            <span>发送</span>
          </button>
        </div>
      </form>
    </div>
  );
};
