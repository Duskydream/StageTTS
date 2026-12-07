import { ShieldCheck, Sparkles, Trash2, Upload, Wand2 } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { LIVE2D_MODELS } from "../../lib/live2dModels";
import {
  type SpeakerVerifyResponse,
  autoMatchEmotionRefs,
  createVoicePreset,
  deleteVoicePreset,
  fetchFinetuneStatus,
  fetchProjectScript,
  fetchVoicePresets,
  previewAutomaticReference,
  reanalyzeAcoustics,
  startCharacterFinetune,
  uploadReference,
  verifySpeakers,
} from "../../services/api";
import { useProjectStore } from "../../store/useProjectStore";
import { useWorkflowStore } from "../../store/useWorkflowStore";
import type {
  CharacterConfig,
  EmotionRef,
  EmotionType,
  FinetuneJobStatus,
  ProjectScript,
  VoicePreset,
} from "../../types/script";
import { isSegmentConfirmableReview } from "../../utils/segmentReview";
import { SPEAKER_COLOR_PALETTE, normalizeSpeakerColor } from "../../utils/speakerColor";
import { confirmAction } from "../modals/ConfirmDialog";

const emotions: Record<EmotionType, string> = {
  neutral: "平淡",
  angry: "愤怒",
  happy: "喜悦",
  sad: "悲伤",
  whisper: "低语",
};

const FINETUNE_STAGE_LABELS: Record<string, string> = {
  idle: "空闲",
  preparing: "切分干声",
  step_1a_text: "文本特征",
  step_1b_ssl_sv: "声纹与SSL",
  step_1c_semantic: "语义编码",
  step_2_sovits: "微调 SoVITS",
  step_3_gpt: "微调 GPT",
  registering_preset: "存为预设",
  completed: "已完成",
  error: "失败",
};

const field =
  "min-w-0 w-full rounded border border-white/10 bg-[#181818] px-2 py-1 text-[11px] text-primary";
const button =
  "rounded bg-[#333333] px-2 py-1 text-[11px] text-primary hover:bg-[#404040] disabled:opacity-40";

function referenceUrl(wav: string): string | undefined {
  if (wav.startsWith("/assets/") || wav.startsWith("/workspace/")) return wav;
  if (wav.startsWith("assets/") || wav.startsWith("workspace/")) return `/${wav}`;
  if (wav.startsWith("refs/")) return `/assets/${wav}`;
}

function ReferenceEditor({
  script,
  speaker,
  emotion,
  character,
  busy,
}: {
  script: ProjectScript;
  speaker: string;
  emotion: EmotionType;
  character: CharacterConfig;
  busy: boolean;
}) {
  const [draft, setDraft] = useState<EmotionRef>(
    character.emotion_refs[emotion] ?? { wav: "", text: "", lang: script.source_lang ?? "" },
  );
  const [inFlight, setInFlight] = useState(false);
  const [message, setMessage] = useState("");
  const updateCharacter = useProjectStore((s) => s.updateCharacter);
  const audioUrl = referenceUrl(draft.wav);

  const boundRef = character.emotion_refs[emotion];
  const boundWav = boundRef?.wav ?? "";
  const boundText = boundRef?.text ?? "";
  const boundLang = boundRef?.lang ?? script.source_lang ?? "";
  useEffect(() => {
    setDraft({ wav: boundWav, text: boundText, lang: boundLang });
  }, [boundWav, boundText, boundLang]);

  async function loadAudio(file?: File) {
    setInFlight(true);
    setMessage("");
    try {
      if (file) {
        const { wav } = await uploadReference(script.project_id, file);
        setDraft((old) => ({ ...old, wav, text: "" }));
        setMessage("已上传，请补全逐字稿");
        return;
      }
      const state = useProjectStore.getState();
      if (state.isDirty) await state.saveProjectScript();
      if (useProjectStore.getState().script?.project_id !== script.project_id) return;
      const saved = useProjectStore.getState();
      if (saved.error || saved.isDirty || saved.backendStatus !== "online") {
        throw new Error(saved.error ?? "请先保存");
      }
      const { wav, text, lang, segment_ids } = await previewAutomaticReference(
        script.project_id,
        speaker,
      );
      setDraft({ wav, text, lang });
      setMessage(`已取自 #${segment_ids.join(",#")}`);
    } catch (err) {
      setMessage(err instanceof Error ? err.message : "加载失败");
    } finally {
      setInFlight(false);
    }
  }

  const refs = character.emotion_refs;
  return (
    <div className="space-y-1.5">
      <div className="flex flex-wrap gap-1">
        <label
          title="上传 3–10 秒参考音"
          className={`flex items-center gap-1 ${button} ${busy || inFlight ? "pointer-events-none opacity-40" : "cursor-pointer"}`}
        >
          <Upload className="h-3 w-3" strokeWidth={1.6} />
          <span>上传</span>
          <input
            className="sr-only"
            type="file"
            accept="audio/*,.wav,.flac,.m4a,.mp3,.opus"
            disabled={busy || inFlight}
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) void loadAudio(file);
              e.target.value = "";
            }}
          />
        </label>
        <button
          className={button}
          type="button"
          disabled={busy || inFlight}
          onClick={() => void loadAudio()}
        >
          提取参考
        </button>
      </div>
      {audioUrl && (
        <audio
          className="h-8 w-full"
          src={audioUrl}
          controls
          preload="none"
          onError={() => setMessage("音频不可播放")}
        />
      )}
      <textarea
        aria-label="参考音逐字稿"
        placeholder="参考音逐字稿"
        className={field}
        rows={2}
        value={draft.text}
        onChange={(e) => setDraft({ ...draft, text: e.target.value })}
      />
      <div className="flex items-center gap-1.5">
        <input
          aria-label="参考音语种"
          className={`${field} w-20`}
          placeholder="语种 ja/zh"
          value={draft.lang}
          onChange={(e) => setDraft({ ...draft, lang: e.target.value })}
        />
        <button
          className={button}
          type="button"
          disabled={inFlight || !draft.wav || !draft.text.trim() || !draft.lang.trim()}
          onClick={() => {
            updateCharacter(speaker, {
              emotion_refs: {
                ...refs,
                [emotion]: {
                  ...draft,
                  text: draft.text.trim(),
                  lang: draft.lang.trim().toLowerCase(),
                },
              },
            });
            setMessage("已应用");
          }}
        >
          应用
        </button>
        {refs[emotion] && (
          <button
            className={button}
            type="button"
            disabled={inFlight}
            onClick={() => {
              const { [emotion]: _removed, ...remaining } = refs;
              updateCharacter(speaker, { emotion_refs: remaining });
              setDraft({ wav: "", text: "", lang: script.source_lang ?? "" });
              setMessage("已移除");
            }}
          >
            移除
          </button>
        )}
      </div>
      {(inFlight || message) && (
        <p role="status" className="text-[10px]">
          {inFlight ? "处理中…" : message}
        </p>
      )}
    </div>
  );
}

function VoicePresetLibrary({
  speaker,
  character,
  busy,
  refreshKey = 0,
}: {
  speaker: string;
  character: CharacterConfig;
  busy: boolean;
  refreshKey?: number;
}) {
  const backendStatus = useProjectStore((s) => s.backendStatus);
  const script = useProjectStore((s) => s.script);
  const isDirty = useProjectStore((s) => s.isDirty);
  const applyVoicePresetToCharacter = useProjectStore((s) => s.applyVoicePresetToCharacter);
  const [presets, setPresets] = useState<VoicePreset[]>([]);
  const [presetName, setPresetName] = useState("");
  const [loading, setLoading] = useState(false);
  const [note, setNote] = useState("");

  const loadPresets = useCallback(async () => {
    if (backendStatus !== "online") return;
    setLoading(true);
    try {
      const res = await fetchVoicePresets();
      setPresets(res.presets);
    } catch (err) {
      setNote(err instanceof Error ? err.message : "加载失败");
    } finally {
      setLoading(false);
    }
  }, [backendStatus]);

  useEffect(() => {
    if (refreshKey < 0) return;
    void loadPresets();
  }, [loadPresets, refreshKey]);

  const handleSavePreset = async () => {
    const cleanName = presetName.trim() || character.display_name || speaker;
    setLoading(true);
    setNote("");
    try {
      const created = await createVoicePreset({
        name: cleanName,
        speaking_style: character.speaking_style ?? "",
        gpt_weights: character.gpt_weights ?? null,
        sovits_weights: character.sovits_weights ?? null,
        emotion_refs: character.emotion_refs,
      });
      setPresets((prev) => [created, ...prev]);
      setPresetName("");
      setNote(`已存“${created.name}”`);
    } catch (err) {
      setNote(err instanceof Error ? err.message : "保存失败");
    } finally {
      setLoading(false);
    }
  };

  const handleDeletePreset = async (preset: VoicePreset) => {
    const prefix = `/assets/refs/presets/${preset.preset_id}/`;
    const referencedLocally = Object.values(script?.characters ?? {}).some((char) =>
      Object.values(char.emotion_refs).some((ref) => ref?.wav.startsWith(prefix)),
    );
    const ok = await confirmAction({
      title: `删除预设“${preset.name}”？`,
      message: referencedLocally
        ? isDirty
          ? "当前项目正在引用该预设，建议先保存当前项目后再删除。"
          : "已保存项目音频仍会保留，确定从全局预设库删除吗？"
        : "删除后将无法恢复该全局音色预设。",
      confirmLabel: "删除预设",
      tone: "danger",
    });
    if (!ok) return;
    setLoading(true);
    setNote("");
    try {
      await deleteVoicePreset(preset.preset_id);
      setPresets((prev) => prev.filter((item) => item.preset_id !== preset.preset_id));
    } catch (err) {
      setNote(err instanceof Error ? err.message : "删除失败");
    } finally {
      setLoading(false);
    }
  };

  return (
    <details className="space-y-2 border-t border-white/10 pt-2 text-[11px]">
      <summary className="cursor-pointer select-none text-primary">预设 ({presets.length})</summary>
      <div className="flex gap-1">
        <input
          className={field}
          aria-label="预设名称"
          placeholder={character.display_name || speaker}
          value={presetName}
          onChange={(e) => setPresetName(e.target.value)}
        />
        <button
          className={`${button} shrink-0`}
          type="button"
          disabled={busy || loading || backendStatus !== "online"}
          onClick={() => void handleSavePreset()}
        >
          存预设
        </button>
      </div>
      {note && <div className="text-[10px] text-secondary">{note}</div>}
      {presets.length === 0 ? (
        <div className="text-[10px] text-muted">
          {backendStatus === "online" ? "暂无预设" : "未连接"}
        </div>
      ) : (
        <ul className="max-h-36 space-y-1 overflow-y-auto">
          {presets.map((preset) => (
            <li
              key={preset.preset_id}
              className="flex items-center justify-between gap-1 rounded bg-[#181818] px-2 py-1"
            >
              <div className="min-w-0 flex-1">
                <div className="truncate font-medium text-primary">{preset.name}</div>
                <div className="truncate font-mono text-[10px] text-muted">
                  {Object.keys(preset.emotion_refs).length} 参
                  {preset.gpt_weights || preset.sovits_weights ? " · 权重" : ""}
                </div>
              </div>
              <div className="flex shrink-0 items-center gap-1">
                <button
                  type="button"
                  disabled={busy || loading}
                  onClick={() => {
                    applyVoicePresetToCharacter(speaker, preset);
                    setNote(`已套用“${preset.name}”`);
                  }}
                  className={button}
                >
                  套用
                </button>
                <button
                  type="button"
                  title="删除预设"
                  disabled={busy || loading}
                  onClick={() => void handleDeletePreset(preset)}
                  className="rounded bg-[#2C2C2C] p-1 text-status-error hover:bg-[#3A2828] disabled:opacity-40"
                >
                  <Trash2 className="h-3 w-3" strokeWidth={1.6} />
                </button>
              </div>
            </li>
          ))}
        </ul>
      )}
    </details>
  );
}

const handledFinetuneJobIds = new Set<string>();

function SpeakerEditor({
  script,
  speaker,
  busy,
}: { script: ProjectScript; speaker: string; busy: boolean }) {
  const character = script.characters[speaker];
  const updateCharacter = useProjectStore((s) => s.updateCharacter);
  const setScript = useProjectStore((s) => s.setScript);
  const mergeCharacters = useProjectStore((s) => s.mergeCharacters);
  const clearDubbing = useProjectStore((s) => s.clearDubbing);
  const batchUpdateSegments = useProjectStore((s) => s.batchUpdateSegmentsLocal);
  const confirmAllPendingReviews = useProjectStore((s) => s.confirmAllPendingReviews);
  const focusSegment = useProjectStore((s) => s.focusSegment);

  const [emotion, setEmotion] = useState<EmotionType>("neutral");
  const [destination, setDestination] = useState("");
  const [selected, setSelected] = useState<number[]>([]);
  const [matchingRefs, setMatchingRefs] = useState(false);
  const [matchMsg, setMatchMsg] = useState("");
  const [allowUnreviewed, setAllowUnreviewed] = useState(false);
  const [presetName, setPresetName] = useState("");
  const [startingFinetune, setStartingFinetune] = useState(false);
  const [clearingDub, setClearingDub] = useState(false);
  const [finetuneMsg, setFinetuneMsg] = useState("");
  const [finetuneStatus, setFinetuneStatus] = useState<FinetuneJobStatus | null>(null);
  const [presetRefreshKey, setPresetRefreshKey] = useState(0);

  const segments = script.segments.filter((seg) => seg.speaker === speaker);
  const ids = segments.filter((seg) => selected.includes(seg.id)).map((seg) => seg.id);

  const clipStats = useMemo(() => {
    const clean = segments.filter((seg) => {
      const dur = seg.end - seg.start;
      if (seg.keep_original || !seg.orig_text.trim() || dur < 1.0) return false;
      return !script.segments.some(
        (other) => other.id !== seg.id && other.start < seg.end && other.end > seg.start,
      );
    });
    const confirmed = clean.filter((seg) => seg.speaker_needs_review === false);
    const totalSec = clean.reduce((sum, seg) => sum + (seg.end - seg.start), 0);
    return {
      cleanCount: clean.length,
      confirmedCount: confirmed.length,
      unreviewedCount: clean.length - confirmed.length,
      totalSeconds: totalSec,
      isFewShotCandidate: totalSec >= 6.0 && (totalSec < 20.0 || clean.length < 6),
      belowMinimum: clean.length < 2 || totalSec < 6.0,
    };
  }, [script.segments, segments]);

  const flushDirtyIfNeeded = async () => {
    const state = useProjectStore.getState();
    if (state.isDirty) await state.saveProjectScript();
    const saved = useProjectStore.getState();
    if (saved.script?.project_id !== script.project_id) throw new Error("项目已切换");
    if (saved.error || saved.isDirty || saved.backendStatus !== "online") {
      throw new Error(saved.error ?? "请先保存");
    }
  };

  useEffect(() => {
    let cancelled = false;
    const syncStatus = async () => {
      try {
        const status = await fetchFinetuneStatus(script.project_id, speaker);
        if (cancelled) return;
        setFinetuneStatus(status);
        const completionKey = status.job_id
          ? `${script.project_id}:${speaker}:${status.job_id}`
          : "";
        if (
          status.stage === "completed" &&
          completionKey &&
          !handledFinetuneJobIds.has(completionKey)
        ) {
          handledFinetuneJobIds.add(completionKey);
          const latest = await fetchProjectScript(script.project_id);
          const currentState = useProjectStore.getState();
          if (!cancelled && currentState.script?.project_id === script.project_id) {
            if (currentState.isDirty) {
              const updatedChar = latest.characters[speaker];
              if (updatedChar) {
                updateCharacter(speaker, {
                  gpt_weights: updatedChar.gpt_weights,
                  sovits_weights: updatedChar.sovits_weights,
                });
              }
              setFinetuneMsg("微调完成（已绑定权重，保留未保存修改）");
            } else {
              setScript(latest);
              setFinetuneMsg("微调完成");
            }
            setPresetRefreshKey((prev) => prev + 1);
          }
        }
      } catch {
        // Ignore transient polling failures
      }
    };
    void syncStatus();
    if (!finetuneStatus?.active) {
      return () => {
        cancelled = true;
      };
    }
    const timer = window.setInterval(() => void syncStatus(), 1500);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [finetuneStatus?.active, script.project_id, setScript, speaker, updateCharacter]);

  const handleAutoMatchEmotionRefs = async () => {
    const targetProjectId = script.project_id;
    setMatchingRefs(true);
    setMatchMsg("");
    try {
      await flushDirtyIfNeeded();
      const res = await autoMatchEmotionRefs(targetProjectId, speaker, false);
      if (useProjectStore.getState().script?.project_id !== targetProjectId) return;
      setScript(res.script);
      const populated = res.populated_emotions ?? [];
      if (populated.length > 0) {
        const labels = populated.map((key) => emotions[key as EmotionType] ?? key);
        setMatchMsg(`已配 ${labels.join("、")}`);
      } else {
        setMatchMsg("无新增匹配");
      }
    } catch (err) {
      setMatchMsg(err instanceof Error ? err.message : "匹配失败");
    } finally {
      setMatchingRefs(false);
    }
  };

  const handleStartFinetune = async () => {
    setStartingFinetune(true);
    setFinetuneMsg("");
    try {
      await flushDirtyIfNeeded();
      const status = await startCharacterFinetune(script.project_id, speaker, {
        preset_name: presetName.trim() || null,
        allow_unreviewed: allowUnreviewed,
        bind_to_character: true,
        save_as_preset: true,
      });
      setFinetuneStatus(status);
    } catch (err) {
      setFinetuneMsg(err instanceof Error ? err.message : "启动失败");
    } finally {
      setStartingFinetune(false);
    }
  };

  const configuredRefCount = Object.values(character.emotion_refs).filter(
    (ref) => ref?.wav && ref.text?.trim() && ref.lang?.trim(),
  ).length;
  const pendingReviewCount = segments.filter((seg) => isSegmentConfirmableReview(seg)).length;
  const hasCustomWeights = Boolean(
    character.gpt_weights ||
      character.sovits_weights ||
      character.gpt_v5_weights ||
      character.sovits_v5_weights,
  );
  const readySpeakerCount = segments.filter(
    (seg) => !seg.keep_original && (seg.status === "ready" || Boolean(seg.tts_wav)),
  ).length;

  return (
    <div className="space-y-2 text-[11px]">
      <div className="grid grid-cols-2 gap-1.5">
        <input
          aria-label="角色名"
          placeholder="角色名"
          className={field}
          value={character.display_name}
          onChange={(e) => updateCharacter(speaker, { display_name: e.target.value })}
        />
        <input
          aria-label="说话语气"
          placeholder="语气描述"
          className={field}
          value={character.speaking_style ?? ""}
          onChange={(e) => updateCharacter(speaker, { speaking_style: e.target.value })}
        />
      </div>

      {/* 哑光角色配色板（在时间轴左侧色条直观区分角色） */}
      <div className="flex items-center justify-between gap-2">
        <span className="text-[10px] text-muted">轨道色标</span>
        <div className="flex items-center gap-1.5">
          {SPEAKER_COLOR_PALETTE.map((hex) => {
            const active =
              normalizeSpeakerColor(character.color).toLowerCase() === hex.toLowerCase();
            return (
              <button
                key={hex}
                type="button"
                title={`选择色标 ${hex}`}
                aria-label={`选择色标 ${hex}`}
                onClick={() => updateCharacter(speaker, { color: hex })}
                style={{ backgroundColor: hex }}
                className={`h-3.5 w-3.5 rounded-full transition-transform ${
                  active
                    ? "scale-110 ring-2 ring-white/80 ring-offset-1 ring-offset-[#222222]"
                    : "opacity-65 hover:opacity-100"
                }`}
              />
            );
          })}
        </div>
      </div>

      <label className="block space-y-1">
        <span className="text-[10px] text-muted">形象模型（虚拟舞台）</span>
        <select
          className={field}
          value={character.avatar?.model_url ?? ""}
          onChange={(event) => {
            const url = event.target.value;
            updateCharacter(speaker, {
              avatar: url
                ? {
                    type: "live2d",
                    model_url: url,
                    sprite_pack: character.avatar?.sprite_pack ?? null,
                    expression_overrides: character.avatar?.expression_overrides ?? {},
                    motion_overrides: character.avatar?.motion_overrides ?? {},
                  }
                : null,
            });
          }}
        >
          <option value="">不设置（用默认模型）</option>
          {character.avatar?.model_url &&
            !LIVE2D_MODELS.some((model) => model.url === character.avatar?.model_url) && (
              <option value={character.avatar.model_url}>
                自定义模型（{character.avatar.model_url.split("/").slice(-2).join("/")}）
              </option>
            )}
          {LIVE2D_MODELS.map((model) => (
            <option key={model.url} value={model.url}>
              {model.label}
            </option>
          ))}
        </select>
        <span className="block text-[10px] text-muted">
          {LIVE2D_MODELS.find((model) => model.url === character.avatar?.model_url)?.note ??
            "选择该角色在虚拟舞台中使用的 Live2D 模型"}
        </span>
      </label>

      <div className="flex items-center justify-between gap-1.5">
        <button
          className={`flex flex-1 items-center justify-center gap-1 ${button}`}
          type="button"
          title="将该角色下所有待校对句子的时间、原文与说话人一次性标为已确认"
          disabled={busy || speaker === "UNKNOWN" || pendingReviewCount === 0}
          onClick={() => confirmAllPendingReviews(speaker)}
        >
          <span>
            {pendingReviewCount > 0 ? `一键确认本角色 (${pendingReviewCount})` : "本角色已确认"}
          </span>
        </button>
      </div>

      <details className="space-y-2 border-t border-white/10 pt-2" open>
        <summary className="flex cursor-pointer select-none items-center justify-between text-primary">
          <span>参考音</span>
          <span className="font-mono text-[10px] text-muted">{configuredRefCount}/5</span>
        </summary>
        <div className="flex items-center gap-1.5">
          <button
            className={`flex items-center gap-1 ${button}`}
            type="button"
            title="声学分析并自动匹配五种情绪参考音"
            disabled={busy || matchingRefs || speaker === "UNKNOWN"}
            onClick={() => void handleAutoMatchEmotionRefs()}
          >
            <Wand2 className="h-3 w-3" strokeWidth={1.6} />
            <span>{matchingRefs ? "匹配中…" : "自动匹配"}</span>
          </button>
          {matchMsg && <span className="truncate text-[10px] text-secondary">{matchMsg}</span>}
        </div>
        <select
          className={field}
          aria-label="参考音情绪"
          value={emotion}
          onChange={(e) => setEmotion(e.target.value as EmotionType)}
        >
          {Object.entries(emotions).map(([key, label]) => (
            <option key={key} value={key}>
              {label}
              {character.emotion_refs[key as EmotionType] ? " · 已配置" : ""}
            </option>
          ))}
        </select>
        <ReferenceEditor
          key={emotion}
          script={script}
          speaker={speaker}
          emotion={emotion}
          character={character}
          busy={busy}
        />
        <details className="pt-1 text-[10px] text-muted">
          <summary className="cursor-pointer select-none hover:text-primary">自定义权重</summary>
          <div className="mt-1.5 space-y-1.5">
            <input
              aria-label="GPT-SoVITS 原版 GPT 权重路径"
              placeholder="原版 GPT .ckpt"
              className={field}
              value={character.gpt_weights ?? ""}
              onChange={(e) => updateCharacter(speaker, { gpt_weights: e.target.value || null })}
            />
            <input
              aria-label="GPT-SoVITS 原版 SoVITS 权重路径"
              placeholder="原版 SoVITS .pth"
              className={field}
              value={character.sovits_weights ?? ""}
              onChange={(e) => updateCharacter(speaker, { sovits_weights: e.target.value || null })}
            />
            <input
              aria-label="GPT-SoVITS V5 GPT 权重路径"
              placeholder="V5 GPT .ckpt"
              className={field}
              value={character.gpt_v5_weights ?? ""}
              onChange={(e) => updateCharacter(speaker, { gpt_v5_weights: e.target.value || null })}
            />
            <input
              aria-label="GPT-SoVITS V5 SoVITS 权重路径"
              placeholder="V5 SoVITS .pth"
              className={field}
              value={character.sovits_v5_weights ?? ""}
              onChange={(e) =>
                updateCharacter(speaker, { sovits_v5_weights: e.target.value || null })
              }
            />
          </div>
        </details>
      </details>

      <details
        className="space-y-2 border-t border-white/10 pt-2"
        open={Boolean(finetuneStatus && finetuneStatus.stage !== "idle")}
      >
        <summary className="flex cursor-pointer select-none items-center justify-between text-primary">
          <span className="flex items-center gap-1">
            <Sparkles className="h-3 w-3 text-secondary" strokeWidth={1.6} />
            <span>角色微调</span>
          </span>
          <span className="font-mono text-[10px] text-muted">
            {clipStats.cleanCount}句/{clipStats.totalSeconds.toFixed(0)}s
          </span>
        </summary>
        <label
          className="flex items-center gap-1.5 text-[11px] text-secondary"
          title="未校对片段可能混入串角声音"
        >
          <input
            type="checkbox"
            checked={allowUnreviewed}
            disabled={busy || startingFinetune || Boolean(finetuneStatus?.active)}
            onChange={(e) => setAllowUnreviewed(e.target.checked)}
          />
          <span>
            含未校对片段 ({clipStats.confirmedCount}/{clipStats.cleanCount})
          </span>
        </label>
        <div className="flex gap-1">
          <input
            className={field}
            aria-label="微调预设名称"
            placeholder={character.display_name || speaker}
            value={presetName}
            disabled={busy || startingFinetune || Boolean(finetuneStatus?.active)}
            onChange={(e) => setPresetName(e.target.value)}
          />
          <button
            className="shrink-0 rounded bg-[#3A6EA5] px-2.5 py-1 text-white hover:bg-[#467CB5] disabled:opacity-40"
            type="button"
            disabled={
              busy || startingFinetune || speaker === "UNKNOWN" || Boolean(finetuneStatus?.active)
            }
            onClick={() => void handleStartFinetune()}
          >
            {finetuneStatus?.active ? "训练中" : startingFinetune ? "准备中" : "开始微调"}
          </button>
        </div>
        {clipStats.isFewShotCandidate && (
          <div className="text-[10px] text-secondary">
            少样本防过拟合模式：自动冻结 GPT 仅微调 SoVITS 音色
          </div>
        )}
        {clipStats.belowMinimum && (
          <div className="text-[10px] text-muted">微调至少需 2 句且累计 ≥ 6s 无重叠干声</div>
        )}
        {(hasCustomWeights || readySpeakerCount > 0) && (
          <div className="flex flex-wrap gap-1 pt-0.5">
            {hasCustomWeights && (
              <button
                type="button"
                disabled={busy || clearingDub}
                onClick={async () => {
                  const displayName = character.display_name || speaker;
                  const ok = await confirmAction({
                    title: "清空角色微调权重？",
                    message: `将解绑「${displayName}」绑定的 GPT-SoVITS 微调权重（恢复使用参考音合成）并清除其名下已生成配音。`,
                    confirmLabel: "清空权重",
                    tone: "danger",
                  });
                  if (!ok) return;
                  setClearingDub(true);
                  try {
                    await clearDubbing({ speaker, clearFinetuneWeights: true });
                    setFinetuneMsg("已解绑微调权重并清空本角色配音");
                  } finally {
                    setClearingDub(false);
                  }
                }}
                className="rounded bg-[#2C2C2C] px-2 py-1 text-[10px] text-status-warning hover:bg-[#3A2828] hover:text-status-error disabled:opacity-40"
              >
                {clearingDub ? "处理中…" : "清空微调权重"}
              </button>
            )}
            {readySpeakerCount > 0 && (
              <button
                type="button"
                disabled={busy || clearingDub}
                onClick={async () => {
                  const displayName = character.display_name || speaker;
                  const ok = await confirmAction({
                    title: "清除本角色配音？",
                    message: `清除「${displayName}」名下 ${readySpeakerCount} 条已生成的配音音频并重置为待合成状态？`,
                    confirmLabel: "清除配音",
                    tone: "danger",
                  });
                  if (!ok) return;
                  setClearingDub(true);
                  try {
                    await clearDubbing({ speaker });
                    setFinetuneMsg(`已清除 ${readySpeakerCount} 条配音`);
                  } finally {
                    setClearingDub(false);
                  }
                }}
                className="rounded bg-[#2C2C2C] px-2 py-1 text-[10px] text-secondary hover:bg-[#3A2828] hover:text-status-error disabled:opacity-40"
              >
                清除本角色配音 ({readySpeakerCount})
              </button>
            )}
          </div>
        )}
        {finetuneMsg && <div className="text-[10px] text-secondary">{finetuneMsg}</div>}
        {finetuneStatus && finetuneStatus.stage !== "idle" && (
          <div className="space-y-1 rounded bg-[#181818] p-2 text-[10px]">
            <div className="flex items-center justify-between">
              <span className="font-medium text-primary">
                {FINETUNE_STAGE_LABELS[finetuneStatus.stage] ?? finetuneStatus.stage}
              </span>
              <span className="font-mono tabular-nums text-muted">
                {finetuneStatus.progress_pct}%
              </span>
            </div>
            <div className="h-1 w-full overflow-hidden rounded bg-[#2A2A2A]">
              <div
                className="h-full bg-[#3A6EA5] transition-all"
                style={{ width: `${Math.min(100, Math.max(0, finetuneStatus.progress_pct))}%` }}
              />
            </div>
            {finetuneStatus.error && (
              <div className="break-all text-status-error">{finetuneStatus.error}</div>
            )}
            {(finetuneStatus.logs?.length ?? 0) > 0 && (
              <div className="max-h-16 overflow-y-auto font-mono text-muted">
                {(finetuneStatus.logs ?? []).slice(-3).map((line, offset) => (
                  <div
                    key={`${(finetuneStatus.logs?.length ?? 0) - 3 + offset}-${line}`}
                    className="truncate"
                  >
                    {line}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </details>

      <VoicePresetLibrary
        speaker={speaker}
        character={character}
        busy={busy}
        refreshKey={presetRefreshKey}
      />

      <details className="space-y-2 border-t border-white/10 pt-2">
        <summary className="cursor-pointer select-none text-primary">
          说话人校对 ({segments.length})
        </summary>
        {segments.length > 0 && (
          <>
            <label className="flex items-center gap-2 text-secondary">
              <input
                type="checkbox"
                checked={ids.length === segments.length}
                onChange={(e) => setSelected(e.target.checked ? segments.map((seg) => seg.id) : [])}
              />
              全选
            </label>
            <ul className="max-h-36 space-y-1 overflow-y-auto">
              {segments.map((seg) => (
                <li key={seg.id} className="flex items-center gap-2">
                  <input
                    type="checkbox"
                    aria-label={`选择片段 ${seg.id}`}
                    checked={selected.includes(seg.id)}
                    onChange={(e) =>
                      setSelected(
                        e.target.checked
                          ? [...selected, seg.id]
                          : selected.filter((id) => id !== seg.id),
                      )
                    }
                  />
                  <button
                    type="button"
                    className="min-w-0 flex-1 truncate text-left hover:text-primary"
                    onClick={() => focusSegment(seg.id)}
                  >
                    #{seg.id} {seg.speaker_needs_review !== false ? "· " : ""}
                    {seg.orig_text}
                  </button>
                </li>
              ))}
            </ul>
          </>
        )}
        <select
          aria-label="目标角色"
          className={field}
          value={destination || speaker}
          onChange={(e) => setDestination(e.target.value)}
        >
          {Object.entries(script.characters).map(([id, item]) => (
            <option key={id} value={id}>
              {item.display_name || id}
            </option>
          ))}
        </select>
        <div className="flex flex-wrap gap-1">
          <button
            className={button}
            type="button"
            disabled={!ids.length}
            onClick={() => {
              batchUpdateSegments(ids.map((id) => ({ id, speaker: destination || speaker })));
              setSelected([]);
            }}
          >
            {!destination || destination === speaker ? "确认" : "改派"}
          </button>
          <button
            className={button}
            type="button"
            disabled={busy || !destination || destination === speaker}
            onClick={async () => {
              const sourceName = character.display_name || speaker;
              const destName = script.characters[destination]?.display_name || destination;
              const ok = await confirmAction({
                title: "合并角色？",
                message: `将角色「${sourceName}」的全部台词合并到「${destName}」并移除前者（可通过 Ctrl+Z 撤销）。`,
                confirmLabel: "合并角色",
                tone: "danger",
              });
              if (ok) mergeCharacters(speaker, destination);
            }}
          >
            合并角色
          </button>
        </div>
      </details>
    </div>
  );
}

export function CharacterPanel({ script }: { script: ProjectScript }) {
  const [speakerKey, setSpeakerKey] = useState("");
  const [name, setName] = useState("");
  const [verifying, setVerifying] = useState(false);
  const [verifyMsg, setVerifyMsg] = useState("");
  const [verifyResult, setVerifyResult] = useState<SpeakerVerifyResponse | null>(null);
  const addCharacter = useProjectStore((s) => s.addCharacter);
  const deleteCharacter = useProjectStore((s) => s.deleteCharacter);
  const setScript = useProjectStore((s) => s.setScript);
  const mergeCharacters = useProjectStore((s) => s.mergeCharacters);
  const batchUpdateSegments = useProjectStore((s) => s.batchUpdateSegmentsLocal);
  const focusSegment = useProjectStore((s) => s.focusSegment);
  const offline = useProjectStore((s) => s.backendStatus !== "online");
  const isLoading = useProjectStore((s) => s.isLoading || s.isSynthesizing || s.isExporting);
  const pipelineRunning = useWorkflowStore((s) => s.isPipelineRunning);
  const speaker = script.characters[speakerKey] ? speakerKey : Object.keys(script.characters)[0];
  const panelBusy = offline || isLoading || pipelineRunning;

  const flushProjectDirtyIfNeeded = async () => {
    const state = useProjectStore.getState();
    if (state.isDirty) await state.saveProjectScript();
    const saved = useProjectStore.getState();
    if (saved.script?.project_id !== script.project_id) throw new Error("项目已切换");
    if (saved.error || saved.isDirty || saved.backendStatus !== "online") {
      throw new Error(saved.error ?? "请先保存");
    }
  };

  const validMerges = useMemo(
    () =>
      (verifyResult?.merge_candidates ?? []).filter(
        (pair) => pair.length >= 2 && script.characters[pair[0]] && script.characters[pair[1]],
      ),
    [script.characters, verifyResult],
  );
  const suspiciousSegments = useMemo(() => {
    if (!verifyResult?.segments?.length) return [];
    const segById = new Map(script.segments.map((seg) => [seg.id, seg]));
    return verifyResult.segments
      .filter((item) => item.suspicious && segById.has(item.segment_id))
      .map((item) => ({ item, liveSeg: segById.get(item.segment_id) }));
  }, [script.segments, verifyResult]);

  return (
    <fieldset
      className="min-w-0 space-y-2.5 p-3 text-secondary"
      disabled={isLoading || pipelineRunning}
    >
      <form
        className="flex gap-1"
        onSubmit={(e) => {
          e.preventDefault();
          const key = addCharacter(name);
          if (key) {
            setSpeakerKey(key);
            setName("");
          }
        }}
      >
        <input
          className={field}
          aria-label="新角色名称"
          placeholder="新建角色"
          value={name}
          onChange={(e) => setName(e.target.value)}
        />
        <button className={`${button} shrink-0`} type="submit" disabled={!name.trim()}>
          +
        </button>
      </form>

      {/* 项目级声纹校验与声学分析（独立于角色切换，避免切换角色或自合并时丢失报告） */}
      <div className="space-y-1.5 border-b border-white/[0.08] pb-2 text-[11px]">
        <div className="flex items-center gap-1.5">
          <button
            className={`flex items-center gap-1 ${button}`}
            type="button"
            title="用捆绑声纹模型复核说话人归属与参考音纯度，低置信片段标待校对"
            disabled={panelBusy || verifying}
            onClick={async () => {
              const targetProjectId = script.project_id;
              setVerifying(true);
              setVerifyMsg("");
              setVerifyResult(null);
              try {
                await flushProjectDirtyIfNeeded();
                const res = await verifySpeakers(targetProjectId);
                if (useProjectStore.getState().script?.project_id !== targetProjectId) return;
                if (res.script) setScript(res.script);
                setVerifyResult(res);
                const suspicious = (res.segments ?? []).filter((s) => s.suspicious).length;
                const badRefs = (res.references ?? []).filter((r) => r.suspicious).length;
                const merges = res.merge_candidates?.length ?? 0;
                setVerifyMsg(
                  res.status === "ok"
                    ? `校验完成：${suspicious} 句存疑、${badRefs} 条参考不纯${merges ? `、${merges} 组建议合并` : ""}`
                    : (res.errors?.[0] ?? "无法校验"),
                );
              } catch (err) {
                if (useProjectStore.getState().script?.project_id === targetProjectId) {
                  setVerifyMsg(err instanceof Error ? err.message : "校验失败");
                }
              } finally {
                setVerifying(false);
              }
            }}
          >
            <ShieldCheck className="h-3 w-3" strokeWidth={1.6} />
            <span>{verifying ? "校验中…" : "声纹校验"}</span>
          </button>
          <button
            className={`flex items-center gap-1 ${button}`}
            type="button"
            title="刷新声学/情绪分析缓存（含已配置的本地情绪模型）"
            disabled={panelBusy || verifying}
            onClick={async () => {
              const targetProjectId = script.project_id;
              setVerifying(true);
              setVerifyMsg("");
              try {
                await flushProjectDirtyIfNeeded();
                const res = await reanalyzeAcoustics(targetProjectId);
                if (useProjectStore.getState().script?.project_id !== targetProjectId) return;
                setVerifyMsg(
                  `已分析 ${res.analyzed_segments} 句${res.ser_active ? "（情绪模型生效）" : "（情绪模型未启用）"}`,
                );
              } catch (err) {
                if (useProjectStore.getState().script?.project_id === targetProjectId) {
                  setVerifyMsg(err instanceof Error ? err.message : "分析失败");
                }
              } finally {
                setVerifying(false);
              }
            }}
          >
            <span>重析声学</span>
          </button>
        </div>
        {verifyMsg && (
          <div className="truncate text-[10px] text-secondary" title={verifyMsg}>
            {verifyMsg}
          </div>
        )}
        {(validMerges.length > 0 || suspiciousSegments.length > 0) && (
          <div className="space-y-1.5 rounded-[4px] border border-white/[0.08] bg-[#181818] p-2 text-[10px]">
            {validMerges.map((pair) => {
              const [keepSpk, dropSpk] = pair;
              const keepName = script.characters[keepSpk]?.display_name || keepSpk;
              const dropName = script.characters[dropSpk]?.display_name || dropSpk;
              return (
                <div
                  key={`${keepSpk}-${dropSpk}`}
                  className="flex items-center justify-between gap-1.5"
                >
                  <span
                    className="truncate text-status-warning"
                    title={`建议将 ${dropName} 合并至 ${keepName}`}
                  >
                    建议合并：{dropName} → {keepName}
                  </span>
                  <button
                    type="button"
                    disabled={panelBusy}
                    onClick={async () => {
                      const ok = await confirmAction({
                        title: "合并相似声纹角色？",
                        message: `将角色「${dropName}」的全部台词合并到「${keepName}」并移除前者。`,
                        confirmLabel: "合并角色",
                      });
                      if (ok) mergeCharacters(dropSpk, keepSpk);
                    }}
                    className="shrink-0 rounded-[3px] bg-[#2C2C2C] px-1.5 py-0.5 text-primary hover:bg-[#3A3A3A] disabled:opacity-40"
                  >
                    合并
                  </button>
                </div>
              );
            })}
            {suspiciousSegments.slice(0, 8).map(({ item, liveSeg }) => {
              const alreadyReassigned = liveSeg?.speaker === item.best_speaker;
              const targetName =
                script.characters[item.best_speaker]?.display_name || item.best_speaker;
              return (
                <div
                  key={item.segment_id}
                  className="flex items-center justify-between gap-1 text-secondary"
                >
                  <button
                    type="button"
                    onClick={() => focusSegment(item.segment_id)}
                    className="min-w-0 flex-1 truncate text-left hover:text-primary"
                    title={`定位到 #${item.segment_id}（置信差 ${item.margin.toFixed(2)}）`}
                  >
                    <span className="font-mono text-status-warning">#{item.segment_id}</span> 疑似{" "}
                    {targetName}
                  </button>
                  {script.characters[item.best_speaker] &&
                    item.best_speaker !== item.speaker &&
                    (alreadyReassigned ? (
                      <span className="shrink-0 font-mono text-[10px] text-status-ready">
                        已改派
                      </span>
                    ) : (
                      <button
                        type="button"
                        disabled={panelBusy}
                        onClick={() =>
                          batchUpdateSegments([{ id: item.segment_id, speaker: item.best_speaker }])
                        }
                        className="shrink-0 rounded-[3px] bg-[#2C2C2C] px-1.5 py-0.5 text-primary hover:bg-[#3A3A3A] disabled:opacity-40"
                      >
                        改派
                      </button>
                    ))}
                </div>
              );
            })}
            {suspiciousSegments.length > 8 && (
              <div className="text-[10px] text-muted">
                另有 {suspiciousSegments.length - 8} 句存疑，请结合「待校对」筛选查看
              </div>
            )}
          </div>
        )}
      </div>

      {speaker && (
        <>
          <div className="flex items-center gap-1">
            <select
              className={field}
              aria-label="选择要编辑的角色"
              value={speaker}
              onChange={(e) => setSpeakerKey(e.target.value)}
            >
              {Object.entries(script.characters).map(([id, character]) => (
                <option key={id} value={id}>
                  {character.display_name || id}
                </option>
              ))}
            </select>
            <button
              type="button"
              title={speaker === "UNKNOWN" ? "保留默认待确认说话人，不可删除" : "删除当前角色"}
              aria-label="删除当前角色"
              disabled={panelBusy || speaker === "UNKNOWN"}
              onClick={async () => {
                const segCount = script.segments.filter((seg) => seg.speaker === speaker).length;
                const displayName = script.characters[speaker]?.display_name || speaker;
                const ok = await confirmAction({
                  title: "删除角色？",
                  message:
                    segCount === 0
                      ? `确定删除空角色「${displayName}」吗？（可通过 Ctrl+Z 撤销）`
                      : `角色「${displayName}」名下仍有 ${segCount} 条台词。删除后这些台词将移交至「待确认说话人」（如需并入其他角色，请使用下方「合并角色」；可通过 Ctrl+Z 撤销）。`,
                  confirmLabel: "删除角色",
                  tone: "danger",
                });
                if (ok && deleteCharacter(speaker)) {
                  setSpeakerKey("");
                }
              }}
              className="shrink-0 rounded bg-[#2C2C2C] p-1.5 text-status-error hover:bg-[#3A2828] disabled:opacity-40"
            >
              <Trash2 className="h-3.5 w-3.5" strokeWidth={1.6} />
            </button>
          </div>
          <SpeakerEditor key={speaker} script={script} speaker={speaker} busy={panelBusy} />
        </>
      )}
    </fieldset>
  );
}
