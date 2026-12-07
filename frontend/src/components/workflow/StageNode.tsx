import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Handle, type NodeProps, Position } from "@xyflow/react";
import { Upload } from "lucide-react";
import type React from "react";
import { memo, useRef, useState } from "react";
import {
  type TtsEngineId,
  fetchTrainingSettings,
  fetchTtsSettings,
  matchDubbingLoudness,
  reclusterProject,
  saveTtsEngine,
} from "../../services/api";
import { useProjectStore } from "../../store/useProjectStore";
import { type StageFlowNode, useWorkflowStore } from "../../store/useWorkflowStore";
import type { StemVolumes, SubtitleBurnMode } from "../../types/script";
import type {
  DiarizenClusterPreset,
  NodeRunStatus,
  ParseBackendOption,
  ParseComputeType,
  ParseDeviceOption,
} from "../../types/workflow";
import { confirmAction } from "../modals/ConfirmDialog";

const STATUS_DOT: Record<NodeRunStatus, string> = {
  idle: "bg-[#666666]",
  queued: "bg-status-warning",
  running: "bg-status-ready animate-pulse",
  done: "bg-status-ready",
  error: "bg-status-error",
};

const NEUTRAL_PORT_CLASS = "!h-2 !w-2 !border !bg-[#7A7A7A] !border-[#181818]";

function formatDurationShort(sec: number | undefined): string {
  if (!sec || !Number.isFinite(sec)) return "00:00";
  const mins = Math.floor(sec / 60);
  const secs = Math.floor(sec % 60);
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

const NodeInlineOptions: React.FC<{ nodeId: string }> = ({ nodeId }) => {
  const script = useProjectStore((s) => s.script);
  const backendStatus = useProjectStore((s) => s.backendStatus);
  const isDirty = useProjectStore((s) => s.isDirty);
  const isLoading = useProjectStore((s) => s.isLoading);
  const isSynthesizing = useProjectStore((s) => s.isSynthesizing);
  const isExporting = useProjectStore((s) => s.isExporting);
  const importMediaFile = useProjectStore((s) => s.importMediaFile);
  const setScript = useProjectStore((s) => s.setScript);
  const bumpAudioVersion = useProjectStore((s) => s.bumpAudioVersion);
  const updateTranslationSettings = useProjectStore((s) => s.updateTranslationSettings);
  const updateBgmVolume = useProjectStore((s) => s.updateBgmVolume);
  const updateStemVolume = useProjectStore((s) => s.updateStemVolume);
  const updateAutoDucking = useProjectStore((s) => s.updateAutoDucking);
  const clearDubbing = useProjectStore((s) => s.clearDubbing);

  const pipelineConfig = useWorkflowStore((s) => s.pipelineConfig);
  const isPipelineRunning = useWorkflowStore((s) => s.isPipelineRunning);
  const updatePipelineConfig = useWorkflowStore((s) => s.updatePipelineConfig);
  const queryClient = useQueryClient();

  const [reclustering, setReclustering] = useState(false);
  const [switchingTts, setSwitchingTts] = useState(false);
  const [clearingDub, setClearingDub] = useState(false);
  const [matchingLoudness, setMatchingLoudness] = useState(false);
  const [nodeNote, setNodeNote] = useState<string | null>(null);

  const isTtsNode = nodeId === "agent_tts";
  const { data: ttsSettings } = useQuery({
    queryKey: ["tts-settings"],
    queryFn: fetchTtsSettings,
    enabled: isTtsNode && backendStatus === "online",
    staleTime: 30_000,
    retry: false,
  });
  const { data: trainingSettings } = useQuery({
    queryKey: ["training-settings"],
    queryFn: fetchTrainingSettings,
    enabled: isTtsNode && backendStatus === "online",
    staleTime: 30_000,
    retry: false,
  });

  const fileInputRef = useRef<HTMLInputElement>(null);
  const disabled = isPipelineRunning || isLoading || isSynthesizing || isExporting;
  const chip =
    "rounded-[3px] bg-white/[0.04] px-1.5 py-0.5 font-mono tabular-nums text-[10px] text-secondary";
  const selectCls =
    "h-6 min-w-0 flex-1 rounded-[3px] border border-white/[0.08] bg-[#121212] px-1.5 text-[11px] text-primary outline-none disabled:opacity-50";

  if (nodeId === "media_input") {
    return (
      <div className="nodrag nopan flex items-center justify-between gap-2 border-t border-white/[0.06] px-2.5 py-1.5 text-[11px]">
        <input
          ref={fileInputRef}
          type="file"
          accept="video/*,audio/*"
          className="hidden"
          onChange={async (e) => {
            const inputEl = e.currentTarget;
            const file = inputEl.files?.[0];
            inputEl.value = "";
            if (!file) return;
            if (isDirty) {
              const ok = await confirmAction({
                title: "切换导入新媒体？",
                message: "当前项目有未保存的修改，导入新媒体将切换到新项目并放弃当前未保存更改。",
                confirmLabel: "继续导入",
                tone: "danger",
              });
              if (!ok) return;
            }
            void importMediaFile(file);
          }}
        />
        <span
          className="min-w-0 truncate font-mono tabular-nums text-secondary"
          title={script?.project_id}
        >
          {script
            ? `${script.project_id} · ${formatDurationShort(script.media.duration)}`
            : "未导入"}
        </span>
        <button
          type="button"
          disabled={disabled}
          title="导入 / 更换音视频"
          onClick={() => fileInputRef.current?.click()}
          className="flex h-6 w-6 shrink-0 items-center justify-center rounded-[3px] border border-white/[0.08] bg-[#222222] text-secondary transition-colors hover:bg-[#2E2E2E] hover:text-primary disabled:opacity-40"
        >
          <Upload className="h-3 w-3" strokeWidth={1.6} />
        </button>
      </div>
    );
  }

  if (nodeId === "banquet") {
    const stems = script?.media.cinematic_stems;
    const items = [
      { key: "dialogue", label: "对", ready: Boolean(stems?.dialogue || script?.media.vocals_wav) },
      { key: "singing", label: "歌", ready: Boolean(stems?.singing) },
      { key: "music", label: "乐", ready: Boolean(stems?.music || script?.media.bgm_wav) },
      { key: "effects", label: "效", ready: Boolean(stems?.effects) },
    ];
    return (
      <div className="nodrag nopan flex items-center justify-between border-t border-white/[0.06] px-2.5 py-1.5 text-[10px]">
        <span className="text-muted">Banquet</span>
        <div className="flex items-center gap-2">
          {items.map((item) => (
            <span key={item.key} className="flex items-center gap-1 text-secondary">
              <span
                className={`h-1.5 w-1.5 rounded-full ${item.ready ? "bg-status-ready" : "bg-[#4A4A4A]"}`}
              />
              <span>{item.label}</span>
            </span>
          ))}
        </div>
      </div>
    );
  }

  if (nodeId === "whisperx") {
    const backend = pipelineConfig.parseBackend;
    const scriptBackend = script?.parse_backend;
    const presetValues: Record<
      Exclude<DiarizenClusterPreset, "custom">,
      { ahc: number; fa: number; fb: number }
    > = {
      default: { ahc: 0.6, fa: 0.07, fb: 0.8 },
      anime_multi: { ahc: 0.48, fa: 0.1, fb: 0.55 },
      fine: { ahc: 0.45, fa: 0.12, fb: 0.45 },
    };
    const canRecluster = Boolean(
      script?.media.vocals_wav &&
        script.parse_backend === "whisperx_diarizen" &&
        !disabled &&
        !reclustering,
    );
    const handlePresetChange = (nextPreset: DiarizenClusterPreset) => {
      if (nextPreset === "custom") {
        updatePipelineConfig({ diarizenPreset: "custom" });
        return;
      }
      const p = presetValues[nextPreset];
      updatePipelineConfig({
        diarizenPreset: nextPreset,
        diarizenAhc: p.ahc,
        diarizenFa: p.fa,
        diarizenFb: p.fb,
      });
    };
    const handleRecluster = async () => {
      if (!script) return;
      const ahc = pipelineConfig.diarizenAhc;
      const fa = pipelineConfig.diarizenFa;
      const fb = pipelineConfig.diarizenFb;
      if (!(ahc > 0 && ahc <= 1) || !(fa > 0 && fa <= 1) || !(fb > 0 && fb <= 15)) {
        setNodeNote("聚类参数超出范围（AHC/Fa 0~1，Fb 0~15）");
        return;
      }
      setReclustering(true);
      setNodeNote(null);
      try {
        const updated = await reclusterProject(script.project_id, {
          diarizen_ahc_threshold: ahc,
          diarizen_fa: fa,
          diarizen_fb: fb,
        });
        setScript(updated);
        setNodeNote("重聚类完成，说话人已更新");
      } catch (err) {
        setNodeNote(err instanceof Error ? err.message : "重聚类失败");
      } finally {
        setReclustering(false);
      }
    };
    return (
      <div className="nodrag nopan space-y-1.5 border-t border-white/[0.06] px-2.5 py-2 text-[11px]">
        <div className="flex items-center gap-1.5">
          <span className="w-7 shrink-0 text-[10px] text-muted">引擎</span>
          <select
            aria-label="解析引擎"
            value={backend}
            disabled={isPipelineRunning}
            onChange={(e) =>
              updatePipelineConfig({ parseBackend: e.target.value as ParseBackendOption })
            }
            className={selectCls}
          >
            <option value="auto">自动（后端默认）</option>
            <option value="moss">MOSS 联合识别</option>
            <option value="whisperx_diarizen">DiariZen + Faster-Whisper</option>
          </select>
        </div>
        {backend !== "moss" ? (
          <>
            <div className="flex items-center gap-1.5">
              <span className="w-7 shrink-0 text-[10px] text-muted">精度</span>
              <select
                aria-label="识别计算精度"
                value={pipelineConfig.parseComputeType}
                disabled={isPipelineRunning}
                onChange={(e) =>
                  updatePipelineConfig({
                    parseComputeType: e.target.value as ParseComputeType,
                  })
                }
                className={selectCls}
              >
                <option value="float16">FP16（CUDA 推荐）</option>
                <option value="int8_float16">INT8+FP16（省显存）</option>
                <option value="int8">INT8（低显存/CPU）</option>
                <option value="float32">FP32（全精度）</option>
              </select>
            </div>
            <div className="flex items-center gap-1.5">
              <span className="w-7 shrink-0 text-[10px] text-muted">聚类</span>
              <select
                aria-label="说话人聚类预设"
                value={pipelineConfig.diarizenPreset}
                disabled={isPipelineRunning}
                onChange={(e) => handlePresetChange(e.target.value as DiarizenClusterPreset)}
                className={selectCls}
              >
                <option value="default">标准（真人/访谈 0.60）</option>
                <option value="anime_multi">动漫/多女声（0.48）</option>
                <option value="fine">细粒度拆人（0.45）</option>
                <option value="custom">自定义（见高级）</option>
              </select>
            </div>
          </>
        ) : (
          <div className="flex items-center justify-between text-[10px]">
            <span className="text-muted">精度</span>
            <span className={chip}>
              {pipelineConfig.parseDevice === "cpu" ? "FP32 (CPU)" : "BF16 (CUDA)"}
            </span>
          </div>
        )}
        <div className="flex items-center gap-1.5">
          <span className="w-7 shrink-0 text-[10px] text-muted">设备</span>
          <select
            aria-label="推理设备"
            value={pipelineConfig.parseDevice}
            disabled={isPipelineRunning}
            onChange={(e) =>
              updatePipelineConfig({ parseDevice: e.target.value as ParseDeviceOption })
            }
            className={selectCls}
          >
            <option value="auto">自动探测（优先 CUDA）</option>
            <option value="cuda">强制 CUDA GPU</option>
            <option value="cpu">强制 CPU</option>
          </select>
        </div>
        {backend !== "moss" && (
          <label
            className="flex cursor-pointer items-center gap-1.5 pt-0.5 text-[10px] text-secondary"
            title="项目已有 Banquet 四轨时直接复用对白/伴奏音轨，跳过约 5 分钟重复分离，快速重聚类与转写"
          >
            <input
              type="checkbox"
              aria-label="复用已有四轨跳过Banquet"
              disabled={isPipelineRunning}
              checked={pipelineConfig.reuseStems}
              onChange={(e) => updatePipelineConfig({ reuseStems: e.target.checked })}
              className="h-3 w-3"
            />
            <span>复用已有四轨（跳过 Banquet）</span>
          </label>
        )}
        <div className="flex flex-wrap items-center gap-1">
          {backend === "whisperx_diarizen" ? (
            <>
              <span className={chip}>DiariZen</span>
              <span className={chip}>AHC {pipelineConfig.diarizenAhc.toFixed(2)}</span>
              <span className={chip}>{pipelineConfig.parseComputeType}</span>
            </>
          ) : backend === "moss" ? (
            <>
              <span className={chip}>MOSS</span>
              <span className={chip}>≤90m</span>
            </>
          ) : (
            <>
              <span className={chip}>AUTO</span>
              <span className={chip}>AHC {pipelineConfig.diarizenAhc.toFixed(2)}</span>
            </>
          )}
          {scriptBackend && (
            <span
              className="rounded-[3px] bg-white/[0.04] px-1.5 py-0.5 font-mono text-[10px] text-muted"
              title="当前已加载剧本所使用的解析引擎"
            >
              当前剧本: {scriptBackend === "whisperx_diarizen" ? "DiariZen" : "MOSS"}
            </span>
          )}
        </div>
        <details className="text-[10px] text-muted">
          <summary className="cursor-pointer select-none hover:text-primary">高级 / 重聚类</summary>
          <div className="mt-1.5 space-y-1.5 rounded-[3px] border border-white/[0.06] bg-[#141414] p-1.5">
            <label className="flex cursor-pointer items-center gap-1 text-secondary">
              <input
                type="checkbox"
                aria-label="仅识别不翻译"
                disabled={isPipelineRunning}
                checked={pipelineConfig.skipLlm}
                onChange={(e) => updatePipelineConfig({ skipLlm: e.target.checked })}
                className="h-3 w-3"
              />
              <span>跳过阶段翻译（仅识别切分）</span>
            </label>
            <div className="grid grid-cols-3 gap-1">
              <label className="space-y-0.5">
                <span className="block text-[9px] text-muted">AHC</span>
                <input
                  type="number"
                  step="0.05"
                  min="0.05"
                  max="1"
                  disabled={isPipelineRunning}
                  value={pipelineConfig.diarizenAhc}
                  onChange={(e) => {
                    const val = Number(e.target.value);
                    if (Number.isFinite(val)) {
                      updatePipelineConfig({ diarizenPreset: "custom", diarizenAhc: val });
                    }
                  }}
                  className="h-5 w-full rounded-[2px] border border-white/[0.08] bg-[#1C1C1C] px-1 font-mono text-[10px] text-primary outline-none"
                />
              </label>
              <label className="space-y-0.5">
                <span className="block text-[9px] text-muted">Fa</span>
                <input
                  type="number"
                  step="0.01"
                  min="0.01"
                  max="1"
                  disabled={isPipelineRunning}
                  value={pipelineConfig.diarizenFa}
                  onChange={(e) => {
                    const val = Number(e.target.value);
                    if (Number.isFinite(val)) {
                      updatePipelineConfig({ diarizenPreset: "custom", diarizenFa: val });
                    }
                  }}
                  className="h-5 w-full rounded-[2px] border border-white/[0.08] bg-[#1C1C1C] px-1 font-mono text-[10px] text-primary outline-none"
                />
              </label>
              <label className="space-y-0.5">
                <span className="block text-[9px] text-muted">Fb</span>
                <input
                  type="number"
                  step="0.1"
                  min="0.1"
                  max="15"
                  disabled={isPipelineRunning}
                  value={pipelineConfig.diarizenFb}
                  onChange={(e) => {
                    const val = Number(e.target.value);
                    if (Number.isFinite(val)) {
                      updatePipelineConfig({ diarizenPreset: "custom", diarizenFb: val });
                    }
                  }}
                  className="h-5 w-full rounded-[2px] border border-white/[0.08] bg-[#1C1C1C] px-1 font-mono text-[10px] text-primary outline-none"
                />
              </label>
            </div>
            <button
              type="button"
              disabled={!canRecluster}
              onClick={() => void handleRecluster()}
              title="对已切分好的非完整 DiariZen 剧本按上方阈值重新聚类说话人；完整 DiariZen 请勾选「复用已有四轨」后重跑解析"
              className="h-6 w-full rounded-[3px] border border-white/[0.08] bg-[#242424] px-2 text-[10px] text-primary transition-colors hover:bg-[#303030] disabled:opacity-45"
            >
              {reclustering ? "聚类中..." : "按参数重聚类（旧版切分）"}
            </button>
            {nodeNote && <p className="text-[10px] leading-snug text-secondary">{nodeNote}</p>}
          </div>
        </details>
      </div>
    );
  }

  if (nodeId === "llm_tagger") {
    return (
      <div className="nodrag nopan space-y-1.5 border-t border-white/[0.06] px-2.5 py-2 text-[11px]">
        <div className="flex items-center gap-1.5">
          <span className="w-7 shrink-0 text-[10px] text-muted">目标</span>
          <select
            aria-label="管线目标语言"
            value={pipelineConfig.targetLang}
            disabled={isPipelineRunning}
            onChange={(e) =>
              updatePipelineConfig({ targetLang: e.target.value as "zh" | "en" | "ja" })
            }
            className={selectCls}
          >
            <option value="zh">中文</option>
            <option value="en">英文</option>
            <option value="ja">日语</option>
          </select>
        </div>
        {script && (
          <div className="flex items-center gap-1.5">
            <span className="w-7 shrink-0 text-[10px] text-muted">原声</span>
            <select
              aria-label="原声语言"
              value={script.source_lang ?? ""}
              disabled={disabled}
              onChange={(e) =>
                updateTranslationSettings(e.target.value || null, script.glossary ?? {})
              }
              className={selectCls}
            >
              <option value="">待定</option>
              <option value="ja">日语</option>
              <option value="en">英语</option>
              <option value="zh">普通话</option>
              <option value="ko">韩语</option>
              <option value="yue">粤语</option>
            </select>
          </div>
        )}
        <div className="flex items-center justify-between gap-2 pt-0.5 text-[10px] text-secondary">
          <label
            className="flex cursor-pointer items-center gap-1"
            title="翻译前通读全片提取人物性格与术语，翻译后按配音气口做口语润色"
          >
            <input
              type="checkbox"
              aria-label="口语润色"
              disabled={isPipelineRunning}
              checked={pipelineConfig.naturalPolish}
              onChange={(e) => updatePipelineConfig({ naturalPolish: e.target.checked })}
              className="h-3 w-3"
            />
            <span>口语润色</span>
          </label>
          <label
            className="flex cursor-pointer items-center gap-1"
            title="翻译前对人名、作品专名与网络典故执行免费联网检索校对译名"
          >
            <input
              type="checkbox"
              aria-label="联网校对"
              disabled={isPipelineRunning}
              checked={pipelineConfig.webSearch}
              onChange={(e) => updatePipelineConfig({ webSearch: e.target.checked })}
              className="h-3 w-3"
            />
            <span>联网校对</span>
          </label>
        </div>
      </div>
    );
  }

  if (nodeId === "script_hub") {
    const segCount = script?.segments.length ?? 0;
    const charCount = script ? Object.keys(script.characters).length : 0;
    const readyCount = script
      ? script.segments.filter((seg) => seg.keep_original || seg.status === "ready").length
      : 0;
    return (
      <div className="nodrag nopan flex items-center gap-1 border-t border-white/[0.06] px-2.5 py-1.5">
        <span className={chip}>{segCount} 句</span>
        <span className={chip}>{charCount} 角</span>
        <span className={chip}>{readyCount} 绪</span>
      </div>
    );
  }

  if (nodeId === "agent_tts") {
    const pending = script
      ? script.segments.filter((seg) => !seg.keep_original && seg.status !== "ready").length
      : 0;
    const readyCount = script
      ? script.segments.filter(
          (seg) => !seg.keep_original && (seg.status === "ready" || Boolean(seg.tts_wav)),
        ).length
      : 0;
    const finetunedSpeakers = script
      ? Object.entries(script.characters).filter(([, ch]) =>
          Boolean(ch.gpt_weights || ch.sovits_weights || ch.gpt_v5_weights || ch.sovits_v5_weights),
        )
      : [];
    const isCosyVoice = ttsSettings?.engine === "cosyvoice3";
    const isV5 = ttsSettings?.engine === "gpt_sovits_v5";
    const engineLabel =
      ttsSettings?.engines.find((option) => option.id === ttsSettings.engine)?.label ??
      "GPT-SoVITS";
    const versionBadge = isCosyVoice
      ? "Cosy3"
      : isV5
        ? "v5dev"
        : (trainingSettings?.inference_version ?? "v2Pro");
    const engineOptions = ttsSettings?.engines ?? [
      { id: "gpt_sovits" as TtsEngineId, label: "GPT-SoVITS v2", available: true },
      { id: "gpt_sovits_v5" as TtsEngineId, label: "GPT-SoVITS v5", available: true },
      { id: "cosyvoice3" as TtsEngineId, label: "CosyVoice 3", available: true },
    ];
    const handleTtsEngineChange = async (nextEngine: TtsEngineId) => {
      setSwitchingTts(true);
      setNodeNote(null);
      try {
        await saveTtsEngine(nextEngine);
        await queryClient.invalidateQueries({ queryKey: ["tts-settings"] });
      } catch (err) {
        setNodeNote(err instanceof Error ? err.message : "切换配音引擎失败");
      } finally {
        setSwitchingTts(false);
      }
    };
    return (
      <div className="nodrag nopan space-y-1.5 border-t border-white/[0.06] px-2.5 py-2 text-[11px]">
        <div className="flex items-center gap-1.5">
          <span className="w-7 shrink-0 text-[10px] text-muted">引擎</span>
          <select
            aria-label="配音合成引擎"
            value={ttsSettings?.engine ?? "gpt_sovits"}
            disabled={disabled || switchingTts || !ttsSettings}
            onChange={(e) => void handleTtsEngineChange(e.target.value as TtsEngineId)}
            className={selectCls}
          >
            {engineOptions.map((option) => (
              <option key={option.id} value={option.id} disabled={!option.available}>
                {option.label}
                {!option.available ? "（未就绪）" : ""}
              </option>
            ))}
          </select>
        </div>
        <div className="flex items-center justify-between text-[10px]">
          <label
            className="flex cursor-pointer items-center gap-1 text-secondary"
            title="合成后自动执行导演 Agent 质检与局部调优闭环"
          >
            <input
              type="checkbox"
              aria-label="自动导演质检"
              disabled={isPipelineRunning}
              checked={pipelineConfig.autoAgentQa}
              onChange={(e) => updatePipelineConfig({ autoAgentQa: e.target.checked })}
              className="h-3 w-3"
            />
            <span>自动质检</span>
          </label>
          <div className="flex items-center gap-1.5">
            <span
              className={
                pending > 0 ? "font-mono text-status-warning" : "font-mono text-status-ready"
              }
            >
              {script ? (pending > 0 ? `待配 ${pending}` : "已就绪") : engineLabel}
            </span>
            <span className={chip} title={`当前配音引擎：${engineLabel}`}>
              {versionBadge}
            </span>
          </div>
        </div>
        {script && (
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={disabled || clearingDub || readyCount === 0}
              onClick={async () => {
                const ok = await confirmAction({
                  title: "清除全片配音？",
                  message: `清除全片 ${readyCount} 条已生成的配音音频并重置为待合成状态？`,
                  confirmLabel: "清除配音",
                  tone: "danger",
                });
                if (!ok) return;
                setClearingDub(true);
                setNodeNote(null);
                try {
                  const res = await clearDubbing();
                  if (res) setNodeNote(`已清除 ${res.cleared_segment_ids.length} 条配音`);
                } finally {
                  setClearingDub(false);
                }
              }}
              className="flex-1 rounded-[3px] border border-white/[0.08] bg-[#222222] px-1.5 py-0.5 text-[10px] text-secondary hover:bg-[#302424] hover:text-status-error disabled:opacity-40"
            >
              {clearingDub ? "清除中…" : "清除配音"}
            </button>
            {finetunedSpeakers.length > 0 && (
              <button
                type="button"
                disabled={disabled || clearingDub}
                title="解绑全部角色的微调权重并清空现有配音，恢复默认零样本参考音合成"
                onClick={async () => {
                  const ok = await confirmAction({
                    title: "重置微调并重配？",
                    message: `将解绑 ${finetunedSpeakers.length} 个角色的微调权重（回退到参考音零样本合成）并清空全片已有配音。原微调模型文件保留在磁盘。`,
                    confirmLabel: "重置微调",
                    tone: "danger",
                  });
                  if (!ok) return;
                  setClearingDub(true);
                  setNodeNote(null);
                  try {
                    const res = await clearDubbing({ clearFinetuneWeights: true });
                    if (res) {
                      setNodeNote(
                        `已解绑 ${res.cleared_speakers.length} 角色权重、清除 ${res.cleared_segment_ids.length} 条配音`,
                      );
                    }
                  } finally {
                    setClearingDub(false);
                  }
                }}
                className="flex-1 rounded-[3px] border border-white/[0.08] bg-[#222222] px-1.5 py-0.5 text-[10px] text-status-warning hover:bg-[#302424] hover:text-status-error disabled:opacity-40"
              >
                重置微调 ({finetunedSpeakers.length})
              </button>
            )}
          </div>
        )}
        {nodeNote && <p className="text-[10px] leading-snug text-secondary">{nodeNote}</p>}
      </div>
    );
  }

  if (nodeId === "ffmpeg_mixer") {
    const bgm = script?.media.bgm_volume ?? 0.75;
    const stems = script?.media.cinematic_stems;
    const hasReadyDub = Boolean(
      script?.segments.some((seg) => !seg.keep_original && seg.status === "ready" && seg.tts_wav),
    );
    const stemItems: Array<{ key: keyof StemVolumes; label: string }> = [
      { key: "singing", label: "歌" },
      { key: "music", label: "乐" },
      { key: "effects", label: "效" },
    ];
    const handleMatchLoudness = async () => {
      if (!script) return;
      setMatchingLoudness(true);
      setNodeNote(null);
      try {
        const updated = await matchDubbingLoudness(script.project_id);
        setScript(updated);
        bumpAudioVersion(updated.segments.map((seg) => seg.id));
        setNodeNote("配音响度已对齐源对白");
      } catch (err) {
        setNodeNote(err instanceof Error ? err.message : "响度对齐失败");
      } finally {
        setMatchingLoudness(false);
      }
    };
    return (
      <div className="nodrag nopan space-y-1.5 border-t border-white/[0.06] px-2.5 py-2 text-[11px]">
        <div className="flex items-center gap-1.5">
          <span className="w-7 shrink-0 text-[10px] text-muted">伴奏</span>
          <input
            aria-label="伴奏主音量"
            type="range"
            min={0}
            max={2}
            step={0.05}
            disabled={!script || disabled}
            value={bgm}
            onChange={(e) => updateBgmVolume(Number(e.target.value))}
            className="min-w-0 flex-1"
          />
          <span className="w-8 shrink-0 text-right font-mono tabular-nums text-[10px] text-secondary">
            {Math.round(bgm * 100)}%
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          <span className="w-7 shrink-0 text-[10px] text-muted">字幕</span>
          <select
            aria-label="烧录 ASS 字幕"
            value={pipelineConfig.burnSubtitles}
            disabled={isPipelineRunning}
            onChange={(e) =>
              updatePipelineConfig({ burnSubtitles: e.target.value as SubtitleBurnMode })
            }
            className={selectCls}
          >
            <option value="none">无</option>
            <option value="source">原文（识别）</option>
            <option value="target">译文</option>
            <option value="bilingual">双语</option>
          </select>
        </div>

        <div className="flex items-center gap-1.5">
          <span className="w-7 shrink-0 text-[10px] text-muted">外挂</span>
          <select
            aria-label="同步导出外挂 ASS 字幕"
            value={pipelineConfig.exportAssSidecar}
            disabled={isPipelineRunning}
            onChange={(e) =>
              updatePipelineConfig({ exportAssSidecar: e.target.value as SubtitleBurnMode })
            }
            className={selectCls}
          >
            <option value="none">无外挂 ASS</option>
            <option value="source">原文 ASS</option>
            <option value="target">译文 ASS</option>
            <option value="bilingual">双语 ASS</option>
          </select>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5 text-[10px] text-secondary">
          <label className="flex cursor-pointer items-center gap-1">
            <input
              type="checkbox"
              disabled={!script || disabled}
              checked={script?.media.auto_ducking ?? true}
              onChange={(e) => updateAutoDucking(e.target.checked)}
              className="h-3 w-3"
            />
            <span>闪避</span>
          </label>
          <label
            className="flex cursor-pointer items-center gap-1"
            title="导出时烧录“AI 合成语音”水印（重编码）"
          >
            <input
              type="checkbox"
              disabled={isPipelineRunning}
              checked={pipelineConfig.burnWatermark}
              onChange={(e) => updatePipelineConfig({ burnWatermark: e.target.checked })}
              className="h-3 w-3"
            />
            <span>水印</span>
          </label>
          <label
            className="flex cursor-pointer items-center gap-1"
            title="导出时对轻微超长侵入下一句的配音自动温和变速贴合（最高 1.35x）"
          >
            <input
              type="checkbox"
              aria-label="溢出自动变速贴合"
              disabled={isPipelineRunning}
              checked={pipelineConfig.autoFitOverflow}
              onChange={(e) => updatePipelineConfig({ autoFitOverflow: e.target.checked })}
              className="h-3 w-3"
            />
            <span>防超长</span>
          </label>
        </div>

        <div className="flex items-center justify-between gap-2 pt-0.5 text-[10px]">
          {stems ? (
            <details className="text-[10px] text-muted">
              <summary className="cursor-pointer select-none hover:text-primary">四轨</summary>
              <div className="mt-1.5 space-y-1">
                {stemItems.map((item) => {
                  const val = script?.media.stem_volumes?.[item.key] ?? 1;
                  return (
                    <div key={item.key} className="flex items-center gap-1">
                      <span className="w-4 shrink-0 text-secondary">{item.label}</span>
                      <input
                        aria-label={`${item.label}轨`}
                        type="range"
                        min={0}
                        max={2}
                        step={0.05}
                        disabled={disabled}
                        value={val}
                        onChange={(e) => updateStemVolume(item.key, Number(e.target.value))}
                        className="w-24"
                      />
                      <span className="w-7 text-right font-mono tabular-nums">
                        {Math.round(val * 100)}%
                      </span>
                    </div>
                  );
                })}
              </div>
            </details>
          ) : (
            <span />
          )}
          <button
            type="button"
            disabled={!script || !hasReadyDub || disabled || matchingLoudness}
            onClick={() => void handleMatchLoudness()}
            title="将已就绪配音切片响度对齐到源对白轨道"
            className="rounded-[3px] border border-white/[0.08] bg-[#242424] px-2 py-0.5 text-[10px] text-secondary transition-colors hover:bg-[#303030] hover:text-primary disabled:opacity-45"
          >
            {matchingLoudness ? "对齐中..." : "响度对齐"}
          </button>
        </div>
        {nodeNote && <p className="text-[10px] leading-snug text-secondary">{nodeNote}</p>}
      </div>
    );
  }

  return null;
};

/**
 * ComfyUI 极简中性节点卡片（无分类色标记，仅保留状态指示与连线配色）。
 */
export const StageNode: React.FC<NodeProps<StageFlowNode>> = memo(({ id, data, selected }) => {
  const rowCount = Math.max(data.inputs.length, data.outputs.length, 1);
  const borderColor =
    data.status === "running"
      ? "#4FA882"
      : data.status === "error"
        ? "#C95252"
        : selected
          ? "rgba(255, 255, 255, 0.45)"
          : "rgba(255, 255, 255, 0.1)";

  return (
    <div
      style={{
        borderColor,
        boxShadow: selected ? "0 0 0 1px rgba(255, 255, 255, 0.28)" : undefined,
      }}
      className="w-[260px] overflow-hidden rounded-[6px] border bg-[#181818] transition-colors"
    >
      {/* 顶栏（#1E1E1E 中性暗灰 + 状态点 + VRAM 数值） */}
      <div className="flex items-center justify-between border-b border-white/[0.06] bg-[#1E1E1E] px-2.5 py-1.5">
        <div className="flex min-w-0 items-center gap-1.5">
          <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${STATUS_DOT[data.status]}`} />
          <span className="truncate text-[12px] font-medium text-primary">{data.title}</span>
        </div>
        <span className="ml-2 shrink-0 rounded-[3px] bg-white/[0.05] px-1.5 py-0.5 font-mono tabular-nums text-[10px] text-secondary">
          {data.vramGb === null ? "—" : data.vramGb > 0 ? `${data.vramGb.toFixed(1)}G` : "CPU"}
        </span>
      </div>

      {/* 左右端口区 */}
      <div className="space-y-1.5 py-2 text-[11px]">
        {Array.from({ length: rowCount }).map((_, idx) => {
          const inputPort = data.inputs[idx];
          const outputPort = data.outputs[idx];
          return (
            <div
              key={`${inputPort?.id ?? "in"}-${outputPort?.id ?? "out"}-${idx}`}
              className="relative flex min-h-[18px] items-center justify-between px-3"
            >
              {inputPort ? (
                <div className="flex items-center gap-1.5">
                  <Handle
                    id={inputPort.id}
                    type="target"
                    position={Position.Left}
                    className={NEUTRAL_PORT_CLASS}
                  />
                  <span className="text-secondary">{inputPort.label}</span>
                </div>
              ) : (
                <span />
              )}

              {outputPort ? (
                <div className="flex items-center gap-1.5 text-right">
                  <span className="text-primary">{outputPort.label}</span>
                  <Handle
                    id={outputPort.id}
                    type="source"
                    position={Position.Right}
                    className={NEUTRAL_PORT_CLASS}
                  />
                </div>
              ) : (
                <span />
              )}
            </div>
          );
        })}
      </div>

      <NodeInlineOptions nodeId={id} />
    </div>
  );
});

StageNode.displayName = "StageNode";
