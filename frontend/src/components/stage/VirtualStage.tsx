import { Loader2, Maximize2, Minimize2, Pause, Play, Sparkles } from "lucide-react";
import type React from "react";
import { useEffect, useMemo, useRef, useState } from "react";
import { LIVE2D_MODELS } from "../../lib/live2dModels";
import {
  type AvatarCuesResponse,
  autoDirectStage,
  fetchAvatarCatalog,
  fetchAvatarCues,
  fetchStageAssets,
  fetchStagePresets,
} from "../../services/avatarApi";
import { StageEngine } from "../../stage/StageEngine";
import {
  BUILTIN_STAGE_PRESETS,
  createDefaultStageForProject,
  getAspectDimensions,
} from "../../stage/stageTemplates";
import type {
  ForcedStageAction,
  StageEngineDiagnostics,
  StageFrameSummary,
} from "../../stage/types";
import { getCacheBustedUrl, useProjectStore } from "../../store/useProjectStore";
import { useWorkflowStore } from "../../store/useWorkflowStore";
import type { ActorLayer, StageConfig, StageLive2DAsset, StagePreset } from "../../types/script";
import { TimelineAudio, useDubClips } from "../TimelineAudio";
import { StageGizmoOverlay } from "./StageGizmoOverlay";

const EMOTION_LABEL: Record<string, string> = {
  neutral: "平静",
  happy: "喜悦",
  angry: "愤怒",
  sad: "悲伤",
  whisper: "低语",
};

const QUICK_ACTIONS = [
  ["nod", "点头"],
  ["shake_head", "摇头"],
  ["wave", "挥手"],
  ["bow", "鞠躬"],
  ["clap", "鼓掌"],
  ["laugh", "笑"],
  ["cry", "哭"],
  ["angry", "生气"],
  ["surprised", "惊讶"],
  ["think", "思考"],
  ["tilt_left", "歪头"],
  ["look_left", "看左"],
  ["look_right", "看右"],
  ["stretch", "伸展"],
  ["point", "指向"],
  ["step_back", "后退"],
  ["breath", "呼吸"],
] as const;

const ASPECT_OPTIONS: Array<{ value: StageConfig["aspect_ratio"]; label: string }> = [
  { value: "16:9", label: "16:9 横屏" },
  { value: "9:16", label: "9:16 竖屏" },
  { value: "1:1", label: "1:1 方屏" },
];

export const VirtualStage: React.FC = () => {
  const script = useProjectStore((s) => s.script);
  const currentTime = useProjectStore((s) => s.currentTime);
  const isPlaying = useProjectStore((s) => s.isPlaying);
  const trackStates = useProjectStore((s) => s.trackStates);
  const mediaVersion = useProjectStore((s) => s.mediaVersion);
  const audioVersionMap = useProjectStore((s) => s.audioVersionMap);
  const backendStatus = useProjectStore((s) => s.backendStatus);
  const setCurrentTime = useProjectStore((s) => s.setCurrentTime);
  const setIsPlaying = useProjectStore((s) => s.setIsPlaying);
  const ensureStageInitialized = useProjectStore((s) => s.ensureStageInitialized);
  const updateStage = useProjectStore((s) => s.updateStage);
  const applyStageTemplate = useProjectStore((s) => s.applyStageTemplate);
  const updateCharacter = useProjectStore((s) => s.updateCharacter);
  const saveProjectScript = useProjectStore((s) => s.saveProjectScript);
  const commitHistoryCheckpoint = useProjectStore((s) => s.commitHistoryCheckpoint);
  const setScript = useProjectStore((s) => s.setScript);
  const bumpMediaVersion = useProjectStore((s) => s.bumpMediaVersion);
  const appendLog = useWorkflowStore((s) => s.appendLog);

  const canvasHostRef = useRef<HTMLDivElement | null>(null);
  const stageRootRef = useRef<HTMLDivElement | null>(null);
  const engineRef = useRef<StageEngine | null>(null);

  const [cuesResponse, setCuesResponse] = useState<AvatarCuesResponse | null>(null);
  const [cueError, setCueError] = useState<string | null>(null);
  const [presets, setPresets] = useState<StagePreset[]>(BUILTIN_STAGE_PRESETS);
  const [live2dAssets, setLive2dAssets] = useState<StageLive2DAsset[]>([]);
  const [catalog, setCatalog] = useState<
    Record<string, { params: Record<string, Array<[number, number]>>; duration: number }>
  >({});

  const [controlsOpen, setControlsOpen] = useState(false);
  const [cleanPresentMode, setCleanPresentMode] = useState(false);
  const [directing, setDirecting] = useState(false);
  const [directorNotice, setDirectorNotice] = useState<string | null>(null);
  const [gizmoEnabled, setGizmoEnabled] = useState(true);
  const [showGrid, setShowGrid] = useState(false);
  const [snapEnabled, setSnapEnabled] = useState(true);
  const [mouthTest, setMouthTest] = useState(false);
  const [motionsOff, setMotionsOff] = useState(false);
  const [forceAction, setForceAction] = useState<ForcedStageAction | null>(null);
  const [frameSummary, setFrameSummary] = useState<StageFrameSummary | null>(null);
  const [diagnostics, setDiagnostics] = useState<StageEngineDiagnostics>({
    runtimeReady: false,
    layerCount: 0,
    actorDiagnostics: [],
    warnings: [],
  });

  const projectId = script?.project_id ?? null;
  const dubClips = useDubClips(currentTime);

  // 为尚未持久化 stage 的旧项目自动初始化默认舞台配置
  useEffect(() => {
    if (script && !script.stage) {
      ensureStageInitialized();
    }
  }, [script, ensureStageInitialized]);

  const effectiveStage = useMemo<StageConfig | null>(() => {
    if (!script) return null;
    return script.stage ?? createDefaultStageForProject(script);
  }, [script]);

  const actorLayers = useMemo<ActorLayer[]>(() => {
    if (!effectiveStage) return [];
    return effectiveStage.layers.filter((layer): layer is ActorLayer => layer.type === "actor");
  }, [effectiveStage]);

  // 汇总音频版本签名，单句重合成后自动刷新口型与 16 频段频谱包络
  const audioRefreshKey = useMemo(() => {
    const segCount = script?.segments.length ?? 0;
    const readyCount = script?.segments.filter((seg) => seg.status === "ready").length ?? 0;
    const maxVer = Object.values(audioVersionMap).reduce((acc, val) => Math.max(acc, val), 0);
    return `${projectId ?? ""}:${segCount}:${readyCount}:${mediaVersion}:${maxVer}`;
  }, [projectId, script?.segments, mediaVersion, audioVersionMap]);

  // 拉取舞台 Cue（口型包络 + 确定性 16 频段频谱）
  useEffect(() => {
    if (!projectId || !audioRefreshKey) {
      setCuesResponse(null);
      return;
    }
    let cancelled = false;
    fetchAvatarCues(projectId, { includeMouth: true, includeSpectrum: true, fps: 25 })
      .then((data) => {
        if (!cancelled) {
          setCuesResponse(data);
          setCueError(null);
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setCueError(err instanceof Error ? err.message : "舞台时间轴读取失败");
        }
      });
    return () => {
      cancelled = true;
    };
  }, [projectId, audioRefreshKey]);

  // 拉取模板列表、资产库与动作目录
  useEffect(() => {
    let cancelled = false;
    fetchStagePresets()
      .then((list) => {
        if (!cancelled && list.length > 0) {
          setPresets(list);
        }
      })
      .catch(() => undefined);

    fetchStageAssets(projectId)
      .then((assets) => {
        if (!cancelled) {
          setLive2dAssets(assets.live2d ?? []);
        }
      })
      .catch(() => undefined);

    fetchAvatarCatalog()
      .then((data) => {
        if (cancelled) return;
        const map: Record<
          string,
          { params: Record<string, Array<[number, number]>>; duration: number }
        > = {};
        for (const action of data.actions) {
          map[action.id] = { params: action.params, duration: action.duration };
        }
        setCatalog(map);
      })
      .catch(() => undefined);

    return () => {
      cancelled = true;
    };
  }, [projectId]);

  // 初始化统一 2.5D PixiJS StageEngine（组件卸载时彻底销毁 WebGL 与视频资源）
  useEffect(() => {
    const host = canvasHostRef.current;
    if (!host) {
      return;
    }
    const engine = new StageEngine({ width: 1920, height: 1080 });
    engine.mount(host);
    engineRef.current = engine;
    return () => {
      engine.destroy();
      engineRef.current = null;
    };
  }, []);

  // 同步 stage 与 script 到 StageEngine
  useEffect(() => {
    if (!engineRef.current || !effectiveStage || !script) {
      return;
    }
    engineRef.current.setStageConfig(effectiveStage, script);
  }, [effectiveStage, script]);

  // 同步 cues 到 StageEngine
  useEffect(() => {
    if (!engineRef.current) {
      return;
    }
    engineRef.current.setCues(cuesResponse?.cues ?? []);
  }, [cuesResponse]);

  // 同步调试开关到 StageEngine
  useEffect(() => {
    if (!engineRef.current) {
      return;
    }
    engineRef.current.setDebugOptions({ mouthTest, motionsOff, forceAction });
  }, [mouthTest, motionsOff, forceAction]);

  // 纯净演播窗口快捷键（Esc 退出，同步监听浏览器原生全屏退出）
  useEffect(() => {
    if (!cleanPresentMode) {
      return;
    }
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        setCleanPresentMode(false);
        if (document.fullscreenElement) {
          void document.exitFullscreen().catch(() => undefined);
        }
      }
    };
    const onFullscreenChange = () => {
      if (!document.fullscreenElement) {
        setCleanPresentMode(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    document.addEventListener("fullscreenchange", onFullscreenChange);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      document.removeEventListener("fullscreenchange", onFullscreenChange);
    };
  }, [cleanPresentMode]);

  const enterCleanPresentMode = () => {
    setCleanPresentMode(true);
    const root = stageRootRef.current;
    if (root && typeof root.requestFullscreen === "function" && !document.fullscreenElement) {
      void root.requestFullscreen().catch(() => undefined);
    }
  };

  const exitCleanPresentMode = () => {
    setCleanPresentMode(false);
    if (document.fullscreenElement) {
      void document.exitFullscreen().catch(() => undefined);
    }
  };

  const handleAutoDirect = async () => {
    if (!projectId || directing || backendStatus !== "online") {
      return;
    }
    setDirecting(true);
    setDirectorNotice(null);
    try {
      const store = useProjectStore.getState();
      if (store.isDirty) {
        await saveProjectScript();
      }
      const res = await autoDirectStage(projectId, {
        replace_cues: true,
        update_actions: true,
        min_camera_hold_sec: 3.0,
      });
      if (useProjectStore.getState().script?.project_id === projectId) {
        commitHistoryCheckpoint();
        setScript(res.script);
        bumpMediaVersion();
      }
      setDirectorNotice(res.summary);
      appendLog("env_backend", res.summary, "success");
    } catch (err) {
      const msg = err instanceof Error ? err.message : "AI 导演排演失败";
      setDirectorNotice(msg);
      appendLog("env_backend", msg, "error");
    } finally {
      setDirecting(false);
    }
  };

  // 统一 RAF 渲染循环：实时预览驱动 StageEngine.renderAt(currentTime, deltaMs)
  useEffect(() => {
    let rafId = 0;
    let lastNow = performance.now();
    let lastUiSync = 0;
    let rendering = false;

    const tick = (now: number) => {
      const deltaMs = Math.min(100, Math.max(1, now - lastNow));
      lastNow = now;
      const engine = engineRef.current;
      if (engine && !rendering) {
        const store = useProjectStore.getState();
        rendering = true;
        void engine
          .renderAt(store.currentTime, deltaMs, {
            isPlaying: store.isPlaying,
            isExportMode: false,
          })
          .then((summary) => {
            if (summary && now - lastUiSync >= 120) {
              lastUiSync = now;
              setFrameSummary(summary);
              setDiagnostics(engine.getDiagnostics());
            }
          })
          .finally(() => {
            rendering = false;
          });
      }
      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, []);

  const modelOptions = useMemo(() => {
    if (live2dAssets.length > 0) {
      return live2dAssets.map((item) => ({
        label: item.label,
        url: item.url,
        note: `${item.size_mb} MB`,
      }));
    }
    return LIVE2D_MODELS;
  }, [live2dAssets]);

  if (!script || !effectiveStage) {
    return (
      <div className="flex h-full items-center justify-center bg-[#141414] text-[12px] text-neutral-500">
        载入项目后显示 2.5D 虚拟舞台
      </div>
    );
  }

  const duration = Math.max(
    1,
    script.media.duration ?? 1,
    ...script.segments.map((seg) => seg.end),
  );
  const activeCue = frameSummary?.activeCue ?? null;
  const activeSpeakerKey = frameSummary?.activeSpeaker ?? activeCue?.speaker ?? null;
  const activeSpeakerName = activeSpeakerKey
    ? (script.characters[activeSpeakerKey]?.display_name ?? activeSpeakerKey)
    : "句间";
  const emotionLabel = activeCue ? (EMOTION_LABEL[activeCue.emotion] ?? activeCue.emotion) : "—";
  const actionLabel = activeCue?.action ?? "—";
  const activeCameraLabel = frameSummary?.camera.label ?? "全景";

  const firstLive2DDiag = diagnostics.actorDiagnostics.find(
    (item) =>
      item.avatarType === "live2d" &&
      ((item.motionGroups?.length ?? 0) > 0 || (item.expressions?.length ?? 0) > 0),
  );

  const aspectRatioCss =
    effectiveStage.aspect_ratio === "9:16"
      ? "9 / 16"
      : effectiveStage.aspect_ratio === "1:1"
        ? "1 / 1"
        : "16 / 9";

  const handleSelectTemplate = (presetId: string) => {
    const preset = presets.find((item) => item.preset_id === presetId);
    if (preset) {
      applyStageTemplate(preset.stage, effectiveStage.aspect_ratio);
    }
  };

  const handleAspectChange = (aspect: StageConfig["aspect_ratio"]) => {
    const dims = getAspectDimensions(aspect);
    updateStage({
      aspect_ratio: aspect,
      width: dims.width,
      height: dims.height,
    });
  };

  const handleSelectCamera = (cameraId: string) => {
    updateStage({ active_camera_id: cameraId });
  };

  const handleSeekBarClick = (event: React.MouseEvent<HTMLDivElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
    setCurrentTime(Number((ratio * duration).toFixed(2)));
  };

  const bgmUrl = getCacheBustedUrl(script.media.bgm_wav, mediaVersion);
  const stems = script.media.cinematic_stems
    ? {
        dialogue:
          getCacheBustedUrl(script.media.cinematic_stems.dialogue, mediaVersion) ??
          script.media.cinematic_stems.dialogue,
        singing:
          getCacheBustedUrl(script.media.cinematic_stems.singing, mediaVersion) ??
          script.media.cinematic_stems.singing,
        music:
          getCacheBustedUrl(script.media.cinematic_stems.music, mediaVersion) ??
          script.media.cinematic_stems.music,
        effects:
          getCacheBustedUrl(script.media.cinematic_stems.effects, mediaVersion) ??
          script.media.cinematic_stems.effects,
      }
    : null;

  return (
    <div
      ref={stageRootRef}
      className={
        cleanPresentMode
          ? "fixed inset-0 z-50 flex flex-col overflow-hidden bg-[#0d0d0d] text-[#e5e5e5]"
          : "relative flex h-full min-w-0 flex-col overflow-hidden bg-[#141414] text-[#e5e5e5]"
      }
    >
      {/* 顶栏（36px NLE 紧凑工具条；纯净演播窗口下完全隐藏便于 OBS 采集） */}
      {!cleanPresentMode && (
        <div className="flex h-9 shrink-0 items-center justify-between gap-2 overflow-hidden border-b border-[#2a2a2a] bg-[#1a1a1a] px-2.5 text-[11px] text-[#a3a3a3]">
          <div className="flex min-w-0 items-center gap-1.5 overflow-hidden">
            <span className="shrink-0 whitespace-nowrap rounded-[3px] border border-[#2f2f2f] bg-[#212121] px-1.5 py-0.5 text-[10px] font-medium text-[#e5e5e5]">
              2.5D 舞台
            </span>
            <select
              aria-label="舞台模板"
              value={effectiveStage.template_id ?? ""}
              onChange={(event) => handleSelectTemplate(event.target.value)}
              className="h-6 max-w-[140px] shrink-0 truncate rounded-[3px] border border-[#2e2e2e] bg-[#141414] px-1.5 text-[11px] text-[#d4d4d4] outline-none focus:border-[#525252]"
            >
              {presets.map((preset) => (
                <option key={preset.preset_id} value={preset.preset_id}>
                  {preset.name}
                </option>
              ))}
              {effectiveStage.template_id &&
                !presets.some((item) => item.preset_id === effectiveStage.template_id) && (
                  <option value={effectiveStage.template_id}>自定义舞台</option>
                )}
            </select>

            <select
              aria-label="画幅比例"
              value={effectiveStage.aspect_ratio}
              onChange={(event) =>
                handleAspectChange(event.target.value as StageConfig["aspect_ratio"])
              }
              className="h-6 shrink-0 rounded-[3px] border border-[#2e2e2e] bg-[#141414] px-1.5 text-[11px] text-[#d4d4d4] outline-none focus:border-[#525252]"
            >
              {ASPECT_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>

            {effectiveStage.cameras.length > 0 && (
              <select
                aria-label="当前机位"
                value={effectiveStage.active_camera_id}
                onChange={(event) => handleSelectCamera(event.target.value)}
                className="h-6 max-w-[125px] shrink-0 truncate rounded-[3px] border border-[#2e2e2e] bg-[#141414] px-1.5 text-[11px] text-[#d4d4d4] outline-none focus:border-[#525252]"
              >
                {effectiveStage.cameras.map((cam) => (
                  <option key={cam.id} value={cam.id}>
                    机位：{cam.label}
                  </option>
                ))}
              </select>
            )}

            <button
              type="button"
              onClick={() =>
                updateStage({ auto_focus_speaker: !effectiveStage.auto_focus_speaker })
              }
              className={`h-6 shrink-0 whitespace-nowrap rounded-[3px] border px-2 text-[10px] transition-colors ${
                effectiveStage.auto_focus_speaker
                  ? "border-[#525252] bg-[#2a2a2a] text-[#f5f5f5]"
                  : "border-[#2a2a2a] bg-[#161616] text-[#8a8a8a] hover:text-[#d4d4d4]"
              }`}
              title="自动平滑推近当前说话人"
            >
              跟焦：{effectiveStage.auto_focus_speaker ? "开" : "关"}
            </button>

            <button
              type="button"
              onClick={() => setGizmoEnabled((v) => !v)}
              className={`h-6 shrink-0 whitespace-nowrap rounded-[3px] border px-2 text-[10px] transition-colors ${
                gizmoEnabled
                  ? "border-[#525252] bg-[#2a2a2a] text-[#f5f5f5]"
                  : "border-[#2a2a2a] bg-[#161616] text-[#8a8a8a] hover:text-[#d4d4d4]"
              }`}
              title="开启或关闭画布拖拽/缩放框选"
            >
              框选：{gizmoEnabled ? "开" : "关"}
            </button>

            <button
              type="button"
              onClick={() => setShowGrid((v) => !v)}
              className={`h-6 shrink-0 whitespace-nowrap rounded-[3px] border px-2 text-[10px] transition-colors ${
                showGrid
                  ? "border-[#525252] bg-[#2a2a2a] text-[#f5f5f5]"
                  : "border-[#2a2a2a] bg-[#161616] text-[#8a8a8a] hover:text-[#d4d4d4]"
              }`}
              title="显示三分线与中心构图网格"
            >
              网格
            </button>

            <button
              type="button"
              onClick={() => setSnapEnabled((v) => !v)}
              className={`h-6 shrink-0 whitespace-nowrap rounded-[3px] border px-2 text-[10px] transition-colors ${
                snapEnabled
                  ? "border-[#525252] bg-[#2a2a2a] text-[#f5f5f5]"
                  : "border-[#2a2a2a] bg-[#161616] text-[#8a8a8a] hover:text-[#d4d4d4]"
              }`}
              title="拖动图层时自动吸附中线、三分线与其他图层（按住 Alt 可临时关闭）"
            >
              吸附：{snapEnabled ? "开" : "关"}
            </button>

            <button
              type="button"
              disabled={directing || backendStatus !== "online"}
              onClick={() => void handleAutoDirect()}
              className="flex h-6 shrink-0 items-center gap-1 whitespace-nowrap rounded-[3px] border border-[#3a3a3a] bg-[#242424] px-2 text-[10px] text-[#e5e5e5] transition-colors hover:bg-[#303030] disabled:opacity-45"
              title="结合剧本设定、台词情绪与大屏素材备注，一键生成全片动作、克制切镜与切图编排（支持 Ctrl+Z 撤回）"
            >
              {directing ? (
                <Loader2 className="h-3 w-3 animate-spin" strokeWidth={1.5} />
              ) : (
                <Sparkles className="h-3 w-3 text-[#a3a3a3]" strokeWidth={1.5} />
              )}
              <span>{directing ? "排演中…" : "AI 导演排演"}</span>
            </button>

            <button
              type="button"
              onClick={enterCleanPresentMode}
              className="flex h-6 shrink-0 items-center gap-1 whitespace-nowrap rounded-[3px] border border-[#2a2a2a] bg-[#161616] px-2 text-[10px] text-[#a3a3a3] transition-colors hover:border-[#444444] hover:text-[#e5e5e5]"
              title="进入无边框纯净演播窗口（适合演示与 OBS 采集，按 Esc 退出）"
            >
              <Maximize2 className="h-3 w-3" strokeWidth={1.5} />
              <span>纯净窗口</span>
            </button>
          </div>

          <div className="flex shrink-0 items-center gap-2.5 whitespace-nowrap text-[10px]">
            <span className="text-[#8a8a8a]">图层 {diagnostics.layerCount}</span>
            <span>情绪：{emotionLabel}</span>
            <span>动作：{actionLabel}</span>
            <span className="font-mono tabular-nums text-[#d4d4d4]">{currentTime.toFixed(2)}s</span>
          </div>
        </div>
      )}

      {/* 居中按画幅自适应的统一 PixiJS 画布区 */}
      <div
        className={`relative flex min-h-0 flex-1 items-center justify-center overflow-hidden ${
          cleanPresentMode ? "bg-[#0d0d0d] p-0" : "bg-[#111111] p-2"
        }`}
      >
        <div
          className={
            cleanPresentMode
              ? "relative max-h-full max-w-full overflow-hidden bg-[#0d0d0d]"
              : "relative max-h-full max-w-full overflow-hidden rounded-[3px] border border-[#262626] bg-[#0d0d0d]"
          }
          style={{
            aspectRatio: aspectRatioCss,
            height: effectiveStage.aspect_ratio === "9:16" ? "100%" : undefined,
            width: effectiveStage.aspect_ratio === "9:16" ? undefined : "100%",
          }}
        >
          <div ref={canvasHostRef} className="h-full w-full" />
          {!cleanPresentMode && (
            <StageGizmoOverlay
              stage={effectiveStage}
              camera={
                frameSummary?.camera ?? {
                  x: 0.5,
                  y: 0.5,
                  zoom: 1.0,
                  cameraId: effectiveStage.active_camera_id,
                  label: "全景",
                }
              }
              enabled={gizmoEnabled}
              showGrid={showGrid}
              snapEnabled={snapEnabled}
            />
          )}
        </div>

        {/* 纯净窗口悬停右上角才显露的极简播控/退出条（不干扰 OBS 采集） */}
        {cleanPresentMode && (
          <div className="absolute right-3 top-3 z-50 flex items-center gap-1.5 rounded-[4px] border border-white/[0.12] bg-[#141414]/85 px-2 py-1 opacity-0 transition-opacity hover:opacity-100">
            <button
              type="button"
              onClick={() => setIsPlaying(!isPlaying)}
              className="flex h-6 items-center gap-1 rounded-[3px] bg-[#2a2a2a] px-2 text-[11px] text-[#e5e5e5] hover:bg-[#383838]"
            >
              {isPlaying ? (
                <Pause className="h-3 w-3" strokeWidth={1.5} />
              ) : (
                <Play className="h-3 w-3" strokeWidth={1.5} />
              )}
              <span>{isPlaying ? "暂停" : "播放"}</span>
            </button>
            <button
              type="button"
              onClick={exitCleanPresentMode}
              className="flex h-6 items-center gap-1 rounded-[3px] bg-[#2a2a2a] px-2 text-[11px] text-[#e5e5e5] hover:bg-[#383838]"
            >
              <Minimize2 className="h-3 w-3" strokeWidth={1.5} />
              <span>退出 (Esc)</span>
            </button>
          </div>
        )}

        {directorNotice && !cleanPresentMode && (
          <div className="absolute left-3 top-3 z-30 flex items-center gap-2 rounded-[3px] border border-[#3f3f3f] bg-[#1a1a1a]/95 px-2.5 py-1 text-[10px] text-[#e4e4e4]">
            <span>{directorNotice}</span>
            <button
              type="button"
              onClick={() => setDirectorNotice(null)}
              className="text-[#888888] hover:text-[#e4e4e4]"
            >
              ×
            </button>
          </div>
        )}

        {cueError && (
          <div className="absolute right-3 bottom-3 rounded-[3px] border border-[#3a3a3a] bg-[#1a1a1a]/90 px-2 py-1 text-[10px] text-amber-300">
            {cueError}
          </div>
        )}

        {diagnostics.warnings.length > 0 && (
          <div className="absolute bottom-3 left-3 max-w-md rounded-[3px] border border-[#3a3a3a] bg-[#1a1a1a]/90 px-2 py-1 text-[10px] text-amber-300">
            {diagnostics.warnings[0]}
          </div>
        )}
      </div>

      {/* 底部播控条 */}
      {!cleanPresentMode && (
        <div className="flex h-9 shrink-0 items-center gap-2 border-t border-[#2a2a2a] bg-[#1a1a1a] px-2.5">
          <button
            type="button"
            onClick={() => setIsPlaying(!isPlaying)}
            className="h-6 shrink-0 whitespace-nowrap rounded-[3px] border border-[#383838] bg-[#2a2a2a] px-2.5 text-[11px] text-[#f5f5f5] hover:bg-[#333333]"
          >
            {isPlaying ? "暂停" : "播放"}
          </button>
          <button
            type="button"
            onClick={() => setCurrentTime(0)}
            className="h-6 shrink-0 whitespace-nowrap rounded-[3px] border border-[#2a2a2a] bg-[#1f1f1f] px-2 text-[11px] text-[#a3a3a3] hover:bg-[#2a2a2a] hover:text-[#e5e5e5]"
          >
            归零
          </button>

          <div
            role="slider"
            aria-label="舞台进度"
            aria-valuemin={0}
            aria-valuemax={duration}
            aria-valuenow={currentTime}
            tabIndex={0}
            onClick={handleSeekBarClick}
            className="relative h-1.5 min-w-[48px] flex-1 cursor-pointer overflow-hidden rounded-[2px] bg-[#262626]"
          >
            <div
              className="absolute inset-y-0 left-0 bg-[#d4d4d4]"
              style={{ width: `${Math.min(100, (currentTime / duration) * 100)}%` }}
            />
          </div>

          <span className="shrink-0 whitespace-nowrap text-[10px] text-[#a3a3a3]">
            {activeCue ? `#${activeCue.segment_id} ${activeSpeakerName}` : "待机"}
          </span>
          <span className="shrink-0 whitespace-nowrap rounded-[3px] border border-[#2c2c2c] bg-[#151515] px-1.5 py-0.5 text-[10px] text-[#8a8a8a]">
            {activeCameraLabel}
          </span>

          <button
            type="button"
            onClick={() => setControlsOpen((value) => !value)}
            className={`h-6 shrink-0 whitespace-nowrap rounded-[3px] border px-2 text-[10px] transition-colors ${
              controlsOpen
                ? "border-[#525252] bg-[#303030] text-[#ffffff]"
                : "border-[#2a2a2a] bg-[#1f1f1f] text-[#a3a3a3] hover:bg-[#2a2a2a] hover:text-[#e5e5e5]"
            }`}
          >
            动作与调试
          </button>
        </div>
      )}

      {/* 折叠式调试与形象速配抽屉 */}
      {!cleanPresentMode && controlsOpen && (
        <div className="shrink-0 space-y-2 border-t border-[#2a2a2a] bg-[#141414] px-3 py-2 text-[10px]">
          {/* 各演员角色形象速配（直接持久化至 script.characters，彻底替代旧 localStorage） */}
          {actorLayers.length > 0 && (
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-[#737373]">演员形象：</span>
              {actorLayers.map((actor) => {
                const char = script.characters[actor.speaker];
                const avatar = actor.avatar_override ?? char?.avatar ?? null;
                const currentUrl = avatar?.type === "live2d" ? avatar.model_url : "";
                return (
                  <label
                    key={actor.id}
                    className="flex items-center gap-1 rounded-[3px] border border-[#2a2a2a] bg-[#1a1a1a] px-1.5 py-0.5 text-[#a3a3a3]"
                  >
                    <span className="max-w-[72px] truncate text-[#d4d4d4]">
                      {char?.display_name ?? actor.name}
                    </span>
                    <select
                      value={currentUrl}
                      onChange={(event) => {
                        const url = event.target.value;
                        updateCharacter(actor.speaker, {
                          avatar: url
                            ? {
                                type: "live2d",
                                model_url: url,
                                sprite_pack: char?.avatar?.sprite_pack ?? null,
                                expression_overrides: char?.avatar?.expression_overrides ?? {},
                                motion_overrides: char?.avatar?.motion_overrides ?? {},
                              }
                            : null,
                        });
                      }}
                      className="h-5 max-w-[130px] rounded-[2px] border border-[#2e2e2e] bg-[#121212] px-1 text-[10px] text-[#d4d4d4] outline-none"
                    >
                      <option value="">
                        {avatar?.type === "sprite_2d" ? "2D 立绘模式" : "占位形象"}
                      </option>
                      {modelOptions.map((item) => (
                        <option key={item.url} value={item.url}>
                          {item.label}
                        </option>
                      ))}
                      {currentUrl && !modelOptions.some((item) => item.url === currentUrl) && (
                        <option value={currentUrl}>自定义 Live2D</option>
                      )}
                    </select>
                  </label>
                );
              })}
            </div>
          )}

          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={() => setMouthTest((value) => !value)}
              className={`h-6 rounded-[3px] border px-2 ${
                mouthTest
                  ? "border-[#525252] bg-[#303030] text-white"
                  : "border-[#2a2a2a] bg-[#1d1d1d] text-[#a3a3a3] hover:bg-[#272727]"
              }`}
            >
              {mouthTest ? "口型测试中" : "口型测试"}
            </button>
            <button
              type="button"
              onClick={() => setMotionsOff((value) => !value)}
              className={`h-6 rounded-[3px] border px-2 ${
                motionsOff
                  ? "border-[#525252] bg-[#303030] text-white"
                  : "border-[#2a2a2a] bg-[#1d1d1d] text-[#a3a3a3] hover:bg-[#272727]"
              }`}
            >
              {motionsOff ? "自带动作已停" : "停用自带动作"}
            </button>

            {(firstLive2DDiag?.motionGroups?.length ?? 0) > 0 && (
              <select
                defaultValue=""
                onChange={(event) => {
                  const group = event.target.value;
                  if (!group) return;
                  engineRef.current?.triggerLive2DAction(activeSpeakerKey, { motionGroup: group });
                  event.target.value = "";
                }}
                className="h-6 max-w-[150px] rounded-[3px] border border-[#2e2e2e] bg-[#151515] px-1.5 text-[10px] text-[#d4d4d4] outline-none"
              >
                <option value="">模型动作 ({firstLive2DDiag?.motionGroups?.length ?? 0})</option>
                {(firstLive2DDiag?.motionGroups ?? []).map((group) => (
                  <option key={group} value={group}>
                    {group}
                  </option>
                ))}
              </select>
            )}

            {(firstLive2DDiag?.expressions?.length ?? 0) > 0 && (
              <select
                defaultValue=""
                onChange={(event) => {
                  const name = event.target.value;
                  if (!name) return;
                  engineRef.current?.triggerLive2DAction(activeSpeakerKey, { expression: name });
                  event.target.value = "";
                }}
                className="h-6 max-w-[150px] rounded-[3px] border border-[#2e2e2e] bg-[#151515] px-1.5 text-[10px] text-[#d4d4d4] outline-none"
              >
                <option value="">模型表情 ({firstLive2DDiag?.expressions?.length ?? 0})</option>
                {(firstLive2DDiag?.expressions ?? []).map((name) => (
                  <option key={name} value={name}>
                    {name}
                  </option>
                ))}
              </select>
            )}

            <span className="truncate font-mono text-[#737373]">
              Live2D 运行时：{diagnostics.runtimeReady ? "就绪" : "按需加载"}
              {diagnostics.actorDiagnostics.length > 0
                ? ` ｜ ${diagnostics.actorDiagnostics
                    .map((item) => `${item.speaker ?? item.layerId}:${item.status}`)
                    .join(" / ")}`
                : ""}
            </span>
          </div>

          <div className="flex items-center gap-1 overflow-x-auto pb-0.5">
            {QUICK_ACTIONS.map(([id, label]) => {
              const item = catalog[id];
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() =>
                    setForceAction({
                      actionId: id,
                      params: item?.params ?? {},
                      startedAtSec: useProjectStore.getState().currentTime,
                      duration: Math.max(0.85, item?.duration ?? 1.0),
                      speaker: activeSpeakerKey,
                    })
                  }
                  className="h-6 shrink-0 whitespace-nowrap rounded-[3px] border border-[#2a2a2a] bg-[#1d1d1d] px-2 text-[10px] text-[#a3a3a3] hover:bg-[#2a2a2a] hover:text-[#e5e5e5]"
                >
                  {label}
                </button>
              );
            })}
          </div>
        </div>
      )}

      <TimelineAudio
        clips={dubClips.upcomingClips}
        time={currentTime}
        playing={isPlaying}
        dubMuted={trackStates.dubMuted}
        vocals={null}
        muteVocals
        bgm={bgmUrl}
        muteBgm={trackStates.bgmMuted}
        bgmVolume={script.media.bgm_volume}
        autoDucking={script.media.auto_ducking}
        stems={stems}
        stemVolumes={script.media.stem_volumes ?? null}
        replacesSource={dubClips.replacesSource}
      />
    </div>
  );
};
