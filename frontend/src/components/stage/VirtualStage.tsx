import * as PIXI from "pixi.js";
import type React from "react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { LIVE2D_MODELS } from "../../lib/live2dModels";
import { buildVisemeTrack } from "../../lib/visemes";
import {
  type AvatarCuesResponse,
  fetchAvatarCatalog,
  fetchAvatarCues,
} from "../../services/avatarApi";
import { fetchAvatarModels } from "../../services/avatarApi";
import { useProjectStore } from "../../store/useProjectStore";
import type { AvatarActionCue } from "../../types/stage";
import { TimelineAudio, useDubClips } from "../TimelineAudio";

declare global {
  interface Window {
    PIXI?: any;
  }
}

const CORE_SCRIPT = "/live2d/live2dcubismcore.min.js";

const DEFAULT_MODELS = LIVE2D_MODELS;

let coreScriptLoader: Promise<boolean> | null = null;
let live2dModuleLoader: Promise<
  typeof import("pixi-live2d-display-lipsyncpatch/cubism4") | null
> | null = null;

/** Cubism Core 只能通过 <script> 注入（它是原生 WASM 胶水），插件本体走 npm 入口。 */
function loadCoreScript(): Promise<boolean> {
  if (coreScriptLoader) {
    return coreScriptLoader;
  }
  coreScriptLoader = new Promise<boolean>((resolve) => {
    if ((window as unknown as { Live2DCubismCore?: unknown }).Live2DCubismCore) {
      resolve(true);
      return;
    }
    const script = document.createElement("script");
    script.src = CORE_SCRIPT;
    script.async = false;
    script.onload = () =>
      resolve(Boolean((window as unknown as { Live2DCubismCore?: unknown }).Live2DCubismCore));
    script.onerror = () => resolve(false);
    document.head.appendChild(script);
  });
  return coreScriptLoader;
}

async function loadLive2DModule() {
  if (!live2dModuleLoader) {
    live2dModuleLoader = (async () => {
      const coreReady = await loadCoreScript();
      if (!coreReady) {
        return null;
      }
      try {
        return await import("pixi-live2d-display-lipsyncpatch/cubism4");
      } catch (err) {
        console.error("[stage] live2d module import failed", err);
        return null;
      }
    })();
  }
  return live2dModuleLoader;
}

function loadLive2DRuntime(): Promise<boolean> {
  return loadLive2DModule().then((module) => Boolean(module?.Live2DModel));
}

const FALLBACK_ACTIONS: Record<
  string,
  { params: Record<string, Array<[number, number]>>; duration: number }
> = {
  nod: {
    duration: 0.85,
    params: {
      ParamAngleY: [
        [0, 0],
        [0.25, -0.3],
        [0.5, 0.08],
        [0.75, -0.2],
        [1, 0],
      ],
    },
  },
  shake_head: {
    duration: 0.9,
    params: {
      ParamAngleX: [
        [0, 0],
        [0.25, 0.25],
        [0.5, -0.25],
        [0.75, 0.15],
        [1, 0],
      ],
    },
  },
  wave: {
    duration: 1.4,
    params: {
      ParamAngleZ: [
        [0, 0.2],
        [0.3, 0.6],
        [0.5, 0.35],
        [0.7, 0.6],
        [1, 0],
      ],
      ParamArmLA: [
        [0, 0],
        [0.25, 0.9],
        [0.5, 0.6],
        [0.75, 0.9],
        [1, 0],
      ],
      ParamHandL: [
        [0, 0],
        [0.3, 0.6],
        [0.6, -0.2],
        [0.85, 0.6],
        [1, 0],
      ],
    },
  },
  laugh: {
    duration: 1.2,
    params: {
      ParamMouthForm: [
        [0, 0],
        [0.25, 0.85],
        [0.75, 0.7],
        [1, 0],
      ],
    },
  },
  cry: {
    duration: 1.5,
    params: {
      ParamMouthForm: [
        [0, 0],
        [0.3, -0.75],
        [0.8, -0.6],
        [1, 0],
      ],
      ParamBrowLY: [
        [0, 0],
        [0.3, -0.6],
        [1, 0],
      ],
    },
  },
  angry: {
    duration: 1.1,
    params: {
      ParamBrowLY: [
        [0, 0],
        [0.2, 0.6],
        [1, 0],
      ],
      ParamMouthForm: [
        [0, 0],
        [0.2, -0.7],
        [1, 0],
      ],
    },
  },
};

/** 参数名兼容层：新式 ParamAngleX 与旧式 PARAM_ANGLE_X 都能匹配到模型真实 ID。 */
const PARAM_ALIASES: Record<string, string[]> = {
  ParamArmLA: ["ParamArmL", "PARAM_ARM_L_A", "PARAM_ARM_L"],
  ParamArmRA: ["ParamArmR", "PARAM_ARM_R_A", "PARAM_ARM_R"],
  ParamHandL: ["PARAM_HAND_L", "ParamHandL_A"],
  ParamHandR: ["PARAM_HAND_R", "ParamHandR_A"],
  ParamEyeLOpen: ["PARAM_EYE_L_OPEN"],
  ParamEyeROpen: ["PARAM_EYE_R_OPEN"],
  ParamBrowLY: ["PARAM_BROW_L_Y"],
  ParamBrowRY: ["PARAM_BROW_R_Y"],
  ParamMouthOpenY: ["PARAM_MOUTH_OPEN_Y"],
  ParamMouthForm: ["PARAM_MOUTH_FORM"],
  ParamBodyAngleX: ["PARAM_BODY_ANGLE_X"],
  ParamBodyAngleZ: ["PARAM_BODY_ANGLE_Z"],
  ParamBreath: ["PARAM_BREATH"],
};

function normalizeParamId(id: string): string {
  return id.replace(/_/g, "").toUpperCase();
}

function buildParamResolver(ids: string[]): (canonical: string) => string | null {
  const index = new Map<string, string>();
  for (const id of ids) {
    index.set(normalizeParamId(id), id);
  }
  return (canonical: string) => {
    const direct = index.get(normalizeParamId(canonical));
    if (direct) {
      return direct;
    }
    for (const alias of PARAM_ALIASES[canonical] ?? []) {
      const hit = index.get(normalizeParamId(alias));
      if (hit) {
        return hit;
      }
    }
    // 多段骨骼（如 Mao 的 ParamArmLA01/02/03）用前缀匹配兜底
    const wanted = normalizeParamId(canonical);
    for (const [key, id] of index) {
      if (key.startsWith(wanted)) {
        return id;
      }
    }
    const short = wanted.replace(/A$/, "");
    if (short !== wanted) {
      for (const [key, id] of index) {
        if (key.startsWith(short)) {
          return id;
        }
      }
    }
    return null;
  };
}

/** 语义动作/情绪 → 模型自带动作组/表情名的候选（按优先级尝试）。 */
const ACTION_MOTION_CANDIDATES: Record<string, string[]> = {
  wave: ["Tap", "Flick", "Idle"],
  point: ["Tap", "Flick"],
  nod: ["Flick", "Tap"],
  shake_head: ["Flick"],
  laugh: ["Tap", "Idle"],
  cry: ["Flick", "Idle"],
  angry: ["Tap", "Flick"],
  sigh: ["Flick"],
  bow: ["Flick", "Tap"],
  tilt_left: ["Flick"],
  tilt_right: ["Flick"],
  look_left: ["Flick"],
  look_right: ["Flick"],
  surprised: ["Flick", "Tap"],
  think: ["Idle"],
  clap: ["Tap"],
  stretch: ["Idle", "Flick"],
  step_back: ["Flick"],
  turn_left: ["Flick"],
  turn_right: ["Flick"],
  breath: ["Idle"],
  idle: ["Idle"],
};

const EMOTION_EXPRESSION_CANDIDATES: Record<string, string[]> = {
  happy: ["Happy", "Smile", "f01", "Normal"],
  angry: ["Angry"],
  sad: ["Sad"],
  whisper: ["Normal"],
  neutral: ["Normal"],
};

function pickCandidate(candidates: string[] | undefined, available: string[]): string | null {
  if (!candidates?.length || !available.length) {
    return null;
  }
  const lower = available.map((item) => item.toLowerCase());
  for (const candidate of candidates) {
    const index = lower.indexOf(candidate.toLowerCase());
    if (index >= 0) {
      return available[index];
    }
  }
  return null;
}

/**
 * 把动作表里的归一化值（-1..1）映射到参数真实取值范围。
 * 不同模型的 ParamAngle* 可能是 -30..30，也可能是 -10..10，写死系数会偏小。
 */
function scaleToParameterRange(
  core: {
    getParameterIndex?: (id: string) => number;
    getParameterMinimumValue?: (index: number) => number;
    getParameterMaximumValue?: (index: number) => number;
  },
  id: string,
  value: number,
): number {
  // Cubism 的 min/max 接口按“参数索引”取值，传 id 会拿不到范围
  let min: number | null = null;
  let max: number | null = null;
  try {
    const index = core.getParameterIndex?.(id) ?? -1;
    if (index >= 0) {
      const rawMin = core.getParameterMinimumValue?.(index);
      const rawMax = core.getParameterMaximumValue?.(index);
      if (typeof rawMin === "number" && Number.isFinite(rawMin)) {
        min = rawMin;
      }
      if (typeof rawMax === "number" && Number.isFinite(rawMax)) {
        max = rawMax;
      }
    }
  } catch {
    /* 走启发式 */
  }
  if (min === null || max === null) {
    const upper = id.toUpperCase();
    if (upper.includes("ANGLE")) {
      min = -30;
      max = 30;
    } else if (upper.includes("BODY")) {
      min = -10;
      max = 10;
    } else {
      min = -1;
      max = 1;
    }
  }
  return value >= 0 ? value * max : value * Math.abs(min);
}

const EMOTION_LABEL: Record<string, string> = {
  neutral: "平静",
  happy: "喜悦",
  angry: "愤怒",
  sad: "悲伤",
  whisper: "低语",
};

function lerpTrack(track: Array<[number, number]>, progress: number): number {
  if (!track.length) {
    return 0;
  }
  if (progress <= track[0][0]) {
    return track[0][1];
  }
  const last = track[track.length - 1];
  if (progress >= last[0]) {
    return last[1];
  }
  for (let i = 1; i < track.length; i += 1) {
    const [t1, v1] = track[i];
    if (progress <= t1) {
      const [t0, v0] = track[i - 1];
      const span = t1 - t0 || 1;
      const ratio = (progress - t0) / span;
      return v0 + (v1 - v0) * ratio;
    }
  }
  return last[1];
}

function activeCue(cues: AvatarActionCue[], time: number): AvatarActionCue | null {
  if (!cues.length) {
    return null;
  }
  const hit = cues.find((cue) => time >= cue.start && time <= cue.end);
  if (hit) {
    return hit;
  }
  // 落在句间：保留上一句的动作，避免形象瞬间僵住
  let previous: AvatarActionCue | null = null;
  for (const cue of cues) {
    if (cue.start <= time) {
      previous = cue;
    } else {
      break;
    }
  }
  return previous ?? cues[0];
}

function mouthAt(cue: AvatarActionCue | null, time: number): number {
  if (!cue || !cue.mouth?.length || !cue.mouth_fps) {
    return 0;
  }
  const index = Math.floor((time - cue.start) * cue.mouth_fps);
  if (index < 0 || index >= cue.mouth.length) {
    return 0;
  }
  return cue.mouth[index] ?? 0;
}

export const VirtualStage: React.FC = () => {
  const script = useProjectStore((s) => s.script);
  const currentTime = useProjectStore((s) => s.currentTime);
  const isPlaying = useProjectStore((s) => s.isPlaying);
  const setCurrentTime = useProjectStore((s) => s.setCurrentTime);
  const setIsPlaying = useProjectStore((s) => s.setIsPlaying);

  const canvasRef = useRef<HTMLDivElement | null>(null);
  const pixiRef = useRef<any>(null);
  const modelRef = useRef<any>(null);

  const [cues, setCues] = useState<AvatarCuesResponse | null>(null);
  const [cueError, setCueError] = useState<string | null>(null);
  const [runtimeReady, setRuntimeReady] = useState(false);
  const [modelUrl, setModelUrl] = useState<string>("");
  const [modelInput, setModelInput] = useState("");
  const [modelError, setModelError] = useState<string | null>(null);
  const [modelLoaded, setModelLoaded] = useState(false);
  const [stageStatus, setStageStatus] = useState("初始化");
  const [debugInfo, setDebugInfo] = useState<string>("");
  const [catalog, setCatalog] = useState<
    Record<string, { params: Record<string, Array<[number, number]>>; duration: number }>
  >({});
  const [forceAction, setForceAction] = useState<{
    params: Record<string, Array<[number, number]>>;
    startedAt: number;
    duration: number;
  } | null>(null);
  const forceActionRef = useRef<typeof forceAction>(null);
  const [motionsOff, setMotionsOff] = useState(false);
  const [mouthTest, setMouthTest] = useState(false);
  const mouthTestRef = useRef(false);
  const [liveInfo, setLiveInfo] = useState("");
  const [zoom, setZoom] = useState(1.15);
  const [availableModels, setAvailableModels] = useState(LIVE2D_MODELS);
  const bgVideoRef = useRef<HTMLVideoElement | null>(null);
  const sourceVideoUrl = script?.media.source_video ?? null;
  const [bgMode, setBgMode] = useState<"none" | "video">(sourceVideoUrl ? "video" : "none");
  const [bgLevel, setBgLevel] = useState(0);
  const BG_PRESETS = [
    { label: "弱", blur: 6, brightness: 0.62, scale: 1.05 },
    { label: "中", blur: 16, brightness: 0.45, scale: 1.1 },
    { label: "强", blur: 30, brightness: 0.33, scale: 1.14 },
  ];
  const zoomRef = useRef(1.15);
  const lastCueKeyRef = useRef<string>("");
  const expressionRef = useRef<string[]>([]);
  const motionGroupRef = useRef<string[]>([]);
  const [motionGroups, setMotionGroups] = useState<string[]>([]);
  const [expressions, setExpressions] = useState<string[]>([]);
  const [controlsOpen, setControlsOpen] = useState(false);
  const [manualAngle] = useState({ x: 0, y: 0, z: 0 });
  const [manualArm] = useState(0);
  const manualArmRef = useRef(0);
  const manualRef = useRef(manualAngle);
  mouthTestRef.current = mouthTest;
  manualRef.current = manualAngle;
  manualArmRef.current = manualArm;
  forceActionRef.current = forceAction;

  const projectId = script?.project_id ?? null;
  const dubClips = useDubClips(currentTime);

  const cueList = cues?.cues ?? [];
  const cue = useMemo(() => activeCue(cueList, currentTime), [cueList, currentTime]);
  const mouth = mouthAt(cue, currentTime);

  const speakerName = cue ? (script?.characters[cue.speaker]?.display_name ?? cue.speaker) : "";
  const speakerColor = cue ? (script?.characters[cue.speaker]?.color ?? "#3b82f6") : "#3b82f6";

  // 读取舞台时间轴
  useEffect(() => {
    if (!projectId) {
      setCues(null);
      return;
    }
    let cancelled = false;
    fetchAvatarCues(projectId)
      .then((data) => {
        if (!cancelled) {
          setCues(data);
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
  }, [projectId]);

  // 解析形象模型：优先当前说话人的配置，其次任一已配置角色
  const configuredModel = useMemo(() => {
    if (!script) {
      return "";
    }
    if (cue && script.characters[cue.speaker]?.avatar?.model_url) {
      return script.characters[cue.speaker]?.avatar?.model_url ?? "";
    }
    for (const character of Object.values(script.characters)) {
      if (character.avatar?.model_url) {
        return character.avatar.model_url;
      }
    }
    return "";
  }, [script, cue]);

  useEffect(() => {
    let cancelled = false;
    const resolve = async () => {
      const saved = projectId ? window.localStorage.getItem(`stage-model-v3:${projectId}`) : null;
      const candidates = [configuredModel, saved, DEFAULT_MODELS[0].url].filter(
        (value): value is string => Boolean(value),
      );
      for (const candidate of candidates) {
        try {
          const response = await fetch(candidate, { method: "HEAD" });
          if (response.ok) {
            if (!cancelled) {
              setModelUrl(candidate);
              setModelInput(candidate);
            }
            return;
          }
        } catch {
          /* 试下一个候选 */
        }
      }
      if (!cancelled) {
        setModelUrl(candidates[0] ?? "");
        setModelInput(candidates[0] ?? "");
        setModelError("配置的模型地址不可访问，已尝试回退到内置模型");
      }
    };
    void resolve();
    return () => {
      cancelled = true;
    };
  }, [configuredModel, projectId]);

  useEffect(() => {
    void loadLive2DRuntime().then((ok) => setRuntimeReady(ok));
  }, []);

  useEffect(() => {
    fetchAvatarModels()
      .then((models) => {
        const mapped = models.map((item) => ({
          label: item.id,
          url: item.url,
          note: `${item.size_mb} MB`,
        }));
        if (mapped.length) {
          setAvailableModels(mapped);
        }
      })
      .catch(() => undefined);
  }, []);

  useEffect(() => {
    fetchAvatarCatalog()
      .then((data) => {
        const map: Record<
          string,
          { params: Record<string, Array<[number, number]>>; duration: number }
        > = {};
        for (const action of data.actions) {
          map[action.id] = { params: action.params, duration: action.duration };
        }
        setCatalog(map);
      })
      .catch(() => setCatalog(FALLBACK_ACTIONS));
  }, []);

  useEffect(() => {
    const video = bgVideoRef.current;
    if (!video) {
      return;
    }
    if (isPlaying) {
      video.play().catch(() => undefined);
    } else {
      video.pause();
    }
  }, [isPlaying, bgMode]);

  useEffect(() => {
    const video = bgVideoRef.current;
    if (!video || isPlaying) {
      return;
    }
    if (Math.abs(video.currentTime - currentTime) > 0.3) {
      video.currentTime = currentTime;
    }
  }, [currentTime, isPlaying, bgMode]);

  const cueRef = useRef<AvatarActionCue | null>(null);
  const baseScaleRef = useRef(1);
  const blinkRef = useRef({ next: 2 + Math.random() * 3, value: 0 });
  const mouthSmoothedRef = useRef(0);

  const cueText = cue
    ? (script?.segments.find((segment) => segment.id === cue.segment_id)?.target_text ?? "")
    : "";

  const visemeTrackRef = useRef<Array<{ open: number; form: number }> | null>(null);
  const visemeCueKeyRef = useRef("");
  useEffect(() => {
    const currentCue = cue;
    if (!currentCue || !currentCue.mouth?.length || !cueText) {
      visemeTrackRef.current = null;
      return;
    }
    const key = `${String(currentCue.segment_id)}:${cueText.length}`;
    if (visemeCueKeyRef.current === key) {
      return;
    }
    visemeCueKeyRef.current = key;
    visemeTrackRef.current = buildVisemeTrack(
      cueText,
      currentCue.mouth,
      currentCue.mouth_fps || 25,
    );
  }, [cue, cueText]);
  const mouthRef = useRef(0);
  const paramResolverRef = useRef<(canonical: string) => string | null>(() => null);
  const lipSyncIdsRef = useRef<string[]>([]);
  const timeRef = useRef(0);

  zoomRef.current = zoom;
  expressionRef.current = expressions;
  motionGroupRef.current = motionGroups;
  cueRef.current = cue;
  mouthRef.current = mouth;
  timeRef.current = currentTime;

  const applyLive2D = useCallback(() => {
    const model = modelRef.current;
    const core = model?.internalModel?.coreModel;
    if (!core) {
      return;
    }
    const resolveParam = paramResolverRef.current;
    const forced = forceActionRef.current;
    const forcedActive = Boolean(
      forced && performance.now() - forced.startedAt < forced.duration * 1000,
    );
    if (forced && forcedActive) {
      const progress = Math.min(
        1,
        (performance.now() - forced.startedAt) / (forced.duration * 1000),
      );
      for (const [name, track] of Object.entries(forced.params)) {
        try {
          const resolved = resolveParam(name);
          if (resolved) {
            core.setParameterValueById(
              resolved,
              scaleToParameterRange(core, resolved, lerpTrack(track, progress)),
              1,
            );
          }
        } catch {
          /* 忽略未知参数 */
        }
      }
    }
    const frame = forcedActive ? null : cueRef.current;
    const rawMouth = mouthTestRef.current
      ? 0.5 + 0.5 * Math.sin(performance.now() / 90)
      : mouthRef.current;
    // 口型平滑：起音快、收音慢，避免逐帧抖动
    const previousMouth = mouthSmoothedRef.current;
    const smoothing = rawMouth > previousMouth ? 0.55 : 0.22;
    const mouthValue = previousMouth + (rawMouth - previousMouth) * smoothing;
    mouthSmoothedRef.current = mouthValue;
    const time = timeRef.current;
    if (frame) {
      for (const [name, value] of Object.entries(frame.params)) {
        try {
          const resolved = resolveParam(name);
          if (resolved) {
            core.setParameterValueById(resolved, scaleToParameterRange(core, resolved, value), 1);
          }
        } catch {
          /* 模型没有该参数时忽略 */
        }
      }
      const progress = frame.action_duration
        ? Math.min(1, Math.max(0, (time - frame.start) / frame.action_duration))
        : 1;
      for (const [name, track] of Object.entries(frame.action_params)) {
        try {
          const mapped = scaleToParameterRange(core, name, lerpTrack(track, progress));
          core.setParameterValueById(name, mapped, 1);
        } catch {
          /* 忽略未知参数 */
        }
      }
    }
    // 自动眨眼（动作显式控制眼睛时让位）
    // 只有动作轨道显式控眼时才让位；情绪里的眼睛开合要保留，眨眼乘在其上
    const actionControlsEyes = Boolean(frame && "ParamEyeLOpen" in frame.action_params);
    const emotionEyeOpen = frame ? Number(frame.params.ParamEyeLOpen ?? 1) : 1;
    if (!actionControlsEyes) {
      const nowTs = performance.now();
      const blink = blinkRef.current;
      if (nowTs >= blink.next) {
        blink.value = 1;
        blink.next = nowTs + 2200 + Math.random() * 3200;
        window.setTimeout(() => {
          blinkRef.current.value = 0;
        }, 90);
      }
      const openL = resolveParam("ParamEyeLOpen");
      const openR = resolveParam("ParamEyeROpen");
      if (openL) {
        try {
          const openness = Math.max(0, emotionEyeOpen * (1 - blink.value));
          core.setParameterValueById(openL, openness, 1);
          if (openR) {
            core.setParameterValueById(openR, openness, 1);
          }
        } catch {
          /* 无此参数 */
        }
      }
    }

    const visemeTrack = visemeTrackRef.current;
    const visemeFrame =
      visemeTrack && cue
        ? visemeTrack[
            Math.min(
              visemeTrack.length - 1,
              Math.max(0, Math.floor((time - cue.start) * (cue.mouth_fps || 25))),
            )
          ]
        : null;

    try {
      const lipIds = lipSyncIdsRef.current;
      if (lipIds.length) {
        for (const id of lipIds) {
          core.setParameterValueById(
            id,
            mouthValue * (core.getParameterMaximumValue?.(id) ?? 1),
            1,
          );
        }
      } else {
        const mouthId = resolveParam("ParamMouthOpenY");
        if (mouthId) {
          core.setParameterValueById(mouthId, mouthValue * (visemeFrame ? visemeFrame.open : 1), 1);
        } else {
          const upId = resolveParam("ParamMouthUp");
          const downId = resolveParam("ParamMouthDown");
          if (upId) {
            core.setParameterValueById(upId, mouthValue * (visemeFrame ? visemeFrame.open : 1), 1);
          }
          if (downId) {
            core.setParameterValueById(downId, mouthValue * 0.6, 1);
          }
        }
      }
    } catch {
      /* 无此参数 */
    }
    const armValue = manualArmRef.current;
    if (armValue) {
      const armId = resolveParam("ParamArmRA") ?? resolveParam("ParamArmLA");
      if (armId) {
        try {
          core.setParameterValueById(armId, armValue, 1);
        } catch {
          /* 忽略 */
        }
      }
    }
    const manual = manualRef.current;
    if (manual.x || manual.y || manual.z) {
      try {
        for (const [id, value] of [
          ["ParamAngleX", manual.x],
          ["ParamAngleY", manual.y],
          ["ParamAngleZ", manual.z],
        ] as const) {
          const resolved = resolveParam(id);
          if (resolved) {
            core.setParameterValueById(resolved, value, 1);
          }
        }
      } catch {
        /* 无此参数 */
      }
    }
    const actionProvidesMouthForm = Boolean(
      (frame && ("ParamMouthForm" in frame.action_params || "ParamMouthForm" in frame.params)) ||
        (forcedActive && forced && "ParamMouthForm" in forced.params),
    );
    if (!actionProvidesMouthForm) {
      try {
        const formId = resolveParam("ParamMouthForm");
        if (formId) {
          core.setParameterValueById(
            formId,
            visemeFrame ? visemeFrame.form : 0.2 + mouthValue * 0.4,
            1,
          );
        }
      } catch {
        /* 无此参数 */
      }
    }
  }, []);

  useEffect(() => {
    const model = modelRef.current;
    const manager = (model?.internalModel as unknown as { motionManager?: Record<string, unknown> })
      ?.motionManager;
    if (!manager) {
      return;
    }
    const holder = manager as unknown as {
      update?: (...args: unknown[]) => boolean;
      __original?: (...args: unknown[]) => boolean;
    };
    if (motionsOff) {
      holder.__original = holder.update;
      holder.update = () => false;
    } else if (holder.__original) {
      holder.update = holder.__original;
    }
  }, [motionsOff, modelLoaded]);

  // 加载 Live2D 模型
  useEffect(() => {
    if (!runtimeReady || !modelUrl || !canvasRef.current) {
      return;
    }
    let disposed = false;
    const boot = async () => {
      const host = canvasRef.current;
      if (!host) {
        return;
      }
      try {
        setStageStatus("加载运行时");
        const live2dModule = await loadLive2DModule();
        if (!live2dModule?.Live2DModel) {
          setModelError(
            "Live2D 运行时未就绪（模块加载失败，检查 /live2d/live2dcubismcore.min.js 与依赖）",
          );
          return;
        }
        if (!pixiRef.current) {
          const app = new PIXI.Application({
            backgroundAlpha: 0,
            resizeTo: host,
            antialias: true,
            autoDensity: true,
            resolution: Math.min(2, window.devicePixelRatio || 1),
          });
          host.appendChild(app.view as HTMLCanvasElement);
          pixiRef.current = app;
        }
        const app = pixiRef.current;
        if (modelRef.current) {
          const previous = modelRef.current;
          modelRef.current = null;
          const handler = (previous as unknown as { __stageHandler?: () => void }).__stageHandler;
          const internalPrevious = previous.internalModel as unknown as
            | { off?: (event: string, cb: () => void) => void }
            | undefined;
          try {
            if (handler && internalPrevious && typeof internalPrevious.off === "function") {
              internalPrevious.off("beforeModelUpdate", handler);
            }
          } catch {
            /* 旧模型的钩子解绑失败不影响切换 */
          }
          try {
            app.stage.removeChild(previous);
          } catch {
            /* 已不在舞台上也忽略 */
          }
          try {
            previous.destroy();
          } catch (err) {
            console.warn("[stage] destroy previous model failed", err);
          }
        }
        setStageStatus("加载模型");
        const Live2DModel = live2dModule.Live2DModel;
        const model = await Live2DModel.from(modelUrl, { autoInteract: false });
        if (disposed) {
          model.destroy();
          return;
        }
        model.anchor.set(0.5, 0.5);
        const fit = () => {
          const width = app.renderer.width / (app.renderer.resolution || 1);
          const height = app.renderer.height / (app.renderer.resolution || 1);
          const scale = Math.min(width / model.width, height / model.height) * zoomRef.current;
          model.scale.set(scale);
          baseScaleRef.current = scale;
          model.position.set(width / 2, height / 2 + height * 0.06);
        };
        const aspect = model.height / Math.max(1, model.width);
        const autoZoom = aspect > 1.6 ? 1.0 : aspect > 1.1 ? 1.2 : 1.45;
        setZoom(autoZoom);
        zoomRef.current = autoZoom;
        fit();
        app.stage.addChild(model);
        (model as unknown as { autoUpdate: boolean }).autoUpdate = false;
        modelRef.current = model;
        // 停用模型自带动作，否则它每帧覆盖头部/眼睛参数，表现层只能看到口型
        try {
          const manager = (
            model.internalModel as unknown as {
              motionManager?: { stopAllMotions?: () => void; groups?: Record<string, unknown> };
            }
          ).motionManager;
          manager?.stopAllMotions?.();
          if (manager?.groups) {
            for (const key of Object.keys(manager.groups)) {
              delete manager.groups[key];
            }
          }
        } catch {
          /* 忽略：没有动作系统也能靠参数驱动 */
        }
        // 关掉模型自带的眨眼，否则它每帧重置眼睛参数，我们的眨眼看不见
        try {
          const internalModelAny = model.internalModel as unknown as {
            eyeBlink?: unknown;
            _eyeBlink?: unknown;
          };
          internalModelAny.eyeBlink = undefined;
          internalModelAny._eyeBlink = undefined;
        } catch {
          /* 忽略 */
        }
        // 参数必须在模型每次 update 之前写入，否则会被动作/物理覆盖
        const internal = model.internalModel as unknown as
          | {
              on?: (event: string, cb: () => void) => void;
              off?: (event: string, cb: () => void) => void;
            }
          | undefined;
        if (internal && typeof internal.on === "function") {
          const handler = () => applyLive2D();
          internal.on("beforeModelUpdate", handler);
          (model as unknown as { __stageHandler?: () => void }).__stageHandler = handler;
        }
        try {
          const internalAny = model.internalModel as unknown as {
            motionManager?: { definitions?: Record<string, unknown[]> };
            expressionManager?: { definitions?: Array<{ Name?: string }> };
          };
          const groups = Object.keys(internalAny.motionManager?.definitions ?? {});
          setMotionGroups(groups);
          const exps = (internalAny.expressionManager?.definitions ?? [])
            .map((item) => item?.Name ?? "")
            .filter(Boolean);
          setExpressions(exps);
        } catch {
          /* 没有动作/表情系统时忽略 */
        }
        setModelLoaded(true);
        setStageStatus("已加载");
        setModelError(null);
        const core = model.internalModel?.coreModel as
          | { _parameterIds?: string[]; getParameterCount?: () => number }
          | undefined;
        const params: string[] = core?._parameterIds ? Array.from(core._parameterIds) : [];
        paramResolverRef.current = buildParamResolver(params);
        try {
          const groups =
            (
              model.internalModel as unknown as {
                settings?: { groups?: Array<{ Name?: string; Ids?: string[] }> };
              }
            )?.settings?.groups ?? [];
          const lip = groups.find((group) => group?.Name === "LipSync");
          lipSyncIdsRef.current = Array.isArray(lip?.Ids) ? lip!.Ids!.filter(Boolean) : [];
        } catch {
          lipSyncIdsRef.current = [];
        }
        const hasArm = params.some((id) => id.startsWith("ParamArm"));
        const bodyShape = model.height > model.width * 1.4 ? "全身" : "半身";
        setDebugInfo(
          `参数 ${params.length} 个｜口型 ${params.includes("ParamMouthOpenY") ? "有" : "缺"}｜手臂 ${hasArm ? "有" : "缺"}｜体型 ${bodyShape}｜${Math.round(model.width)}×${Math.round(model.height)}`,
        );
        // Mark 等模型参数很少（42 个），没有头部/表情绑定，自动换到参数完整的样例
        const richModel = availableModels[0]?.url ?? DEFAULT_MODELS[0].url;
        if (params.length > 0 && params.length < 60 && modelUrl !== richModel) {
          if (projectId) {
            window.localStorage.setItem(`stage-model-v2:${projectId}`, richModel);
          }
          setModelInput(richModel);
          setModelError(
            `当前模型只有 ${params.length} 个参数，缺少头部/表情绑定，已自动切换到 Haru`,
          );
          setModelUrl(richModel);
          return;
        }
      } catch (err) {
        console.error("[stage] model load failed", err);
        setModelLoaded(false);
        setStageStatus("加载失败");
        const detail =
          err instanceof Error
            ? err.stack
              ? `${err.message} @ ${(err.stack.split("\n")[1] || "").trim()}`
              : err.message
            : "模型加载失败";
        setModelError(detail);
      }
    };
    void boot();
    return () => {
      disposed = true;
    };
  }, [runtimeReady, modelUrl]);

  // 每帧驱动参数
  useEffect(() => {
    let raf = 0;
    let last = performance.now();
    const tick = (now: number) => {
      // pixi 的 update 期望毫秒；传秒会让动作慢 1000 倍，看起来完全静止
      const deltaMs = Math.min(100, Math.max(0, now - last));
      last = now;
      applyLive2D();
      const liveModelForBreath = modelRef.current;
      if (liveModelForBreath && baseScaleRef.current) {
        const t = performance.now() / 1000;
        liveModelForBreath.scale.set(baseScaleRef.current * (1 + Math.sin(t * 0.6) * 0.006));
      }
      // 句切换时触发一次模型自带动作/表情（原生动画优先，参数轨道作为兜底）
      const activeCue = cueRef.current;
      const liveModelForCue = modelRef.current;
      if (activeCue && liveModelForCue) {
        const cueKey = `${String(activeCue.segment_id)}:${activeCue.action}:${activeCue.emotion}`;
        if (lastCueKeyRef.current !== cueKey) {
          lastCueKeyRef.current = cueKey;
          try {
            const expressionName = pickCandidate(
              EMOTION_EXPRESSION_CANDIDATES[activeCue.emotion],
              expressionRef.current,
            );
            if (expressionName) {
              liveModelForCue.expression(expressionName);
            } else {
              try {
                liveModelForCue.internalModel?.expressionManager?.resetExpression?.();
              } catch {
                /* 忽略 */
              }
            }
          } catch {
            /* 忽略 */
          }
          try {
            const motionGroup = pickCandidate(
              ACTION_MOTION_CANDIDATES[activeCue.action ?? ""],
              motionGroupRef.current,
            );
            if (motionGroup) {
              liveModelForCue.motion(motionGroup, 0);
            }
          } catch {
            /* 忽略 */
          }
        }
      }

      const liveModel = modelRef.current;
      if (liveModel && Math.floor(now / 400) !== Math.floor((now - 16) / 400)) {
        const liveCore = (
          liveModel.internalModel as unknown as {
            coreModel?: {
              getParameterValueById?: (id: string) => number;
              _parameterIds?: string[];
            };
          }
        )?.coreModel;
        const resolver = paramResolverRef.current;
        const read = (canonical: string) => {
          const id = resolver(canonical);
          if (!id || !liveCore?.getParameterValueById) {
            return `${canonical}=n/a`;
          }
          try {
            return `${id}=${liveCore.getParameterValueById(id).toFixed(2)}`;
          } catch {
            return `${id}=err`;
          }
        };
        setLiveInfo(`${read("ParamArmRA")} ${read("ParamAngleY")} ${read("ParamMouthOpenY")}`);
      }
      const model = modelRef.current;
      if (model && typeof model.update === "function") {
        try {
          model.update(deltaMs);
        } catch {
          /* 单帧更新失败不应中断循环 */
        }
      }
      raf = window.requestAnimationFrame(tick);
    };
    raf = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(raf);
  }, [applyLive2D]);

  const commitModel = () => {
    const value = modelInput.trim();
    if (!value) {
      return;
    }
    if (projectId) {
      window.localStorage.setItem(`stage-model-v2:${projectId}`, value);
    }
    setModelUrl(value);
  };

  if (!script) {
    return (
      <div className="flex h-full items-center justify-center bg-[#111111] text-[12px] text-neutral-500">
        载入项目后显示虚拟舞台
      </div>
    );
  }

  const emotionLabel = cue ? (EMOTION_LABEL[cue.emotion] ?? cue.emotion) : "—";
  const actionLabel = cue?.action ?? "—";

  return (
    <div className="relative flex h-full min-w-0 flex-col overflow-hidden bg-[#0d0d0d]">
      <div className="flex h-9 shrink-0 items-center justify-between gap-2 overflow-hidden border-b border-[#242424] bg-[#141414] px-3 text-[11px] text-neutral-400">
        <div className="flex min-w-0 items-center gap-2 overflow-hidden">
          <span className="shrink-0 whitespace-nowrap rounded bg-[#1c1c1c] px-1.5 py-0.5 text-[10px] text-neutral-300">
            虚拟舞台
          </span>
          <select
            value={modelUrl}
            onChange={(event) => {
              const value = event.target.value;
              setModelUrl(value);
              setModelInput(value);
              if (projectId) {
                window.localStorage.setItem(`stage-model-v2:${projectId}`, value);
              }
            }}
            className="h-5 max-w-[160px] shrink-0 truncate rounded border border-[#2a2a2a] bg-[#151515] px-1 text-[10px] text-neutral-300 outline-none"
          >
            {availableModels.map((item) => (
              <option key={item.url} value={item.url}>
                {item.label}
              </option>
            ))}
            {modelUrl && !availableModels.some((item) => item.url === modelUrl) && (
              <option value={modelUrl}>自定义模型</option>
            )}
          </select>
          <button
            type="button"
            onClick={() => setBgMode((value) => (value === "video" ? "none" : "video"))}
            disabled={!sourceVideoUrl}
            className="h-5 shrink-0 whitespace-nowrap rounded bg-[#1a1a1a] px-1.5 text-[10px] text-neutral-400 hover:text-neutral-200 disabled:opacity-40"
            title="用原片画面做背景"
          >
            背景：{bgMode === "video" ? "视频" : "纯色"}
          </button>
          {bgMode === "video" && sourceVideoUrl && (
            <button
              type="button"
              onClick={() => setBgLevel((value) => (value + 1) % BG_PRESETS.length)}
              className="h-5 shrink-0 whitespace-nowrap rounded bg-[#1a1a1a] px-1.5 text-[10px] text-neutral-400 hover:text-neutral-200"
              title="虚化强度"
            >
              虚化：{BG_PRESETS[bgLevel].label}
            </button>
          )}
          <span
            className="shrink-0 whitespace-nowrap text-neutral-500"
            title={debugInfo || undefined}
          >
            状态：{stageStatus}
          </span>
        </div>
        <div className="flex shrink-0 items-center gap-3 whitespace-nowrap">
          <span>情绪：{emotionLabel}</span>
          <span>动作：{actionLabel}</span>
          <span className="tabular-nums">{currentTime.toFixed(2)}s</span>
        </div>
      </div>

      <div className="relative flex-1 overflow-hidden">
        {/* 舞台背景：聚光渐变 + 地台 + 暗角 */}
        <div
          className="pointer-events-none absolute inset-0"
          style={{
            background:
              "radial-gradient(60% 55% at 50% 42%, rgba(255,255,255,0.07) 0%, rgba(10,12,18,0) 62%)," +
              "linear-gradient(180deg, #0b0f17 0%, #0d1119 55%, #07090d 100%)",
          }}
        />
        {bgMode === "video" && sourceVideoUrl && (
          <video
            ref={bgVideoRef}
            src={sourceVideoUrl}
            muted
            playsInline
            loop
            className="pointer-events-none absolute inset-0 h-full w-full object-cover"
            style={{
              filter: `blur(${BG_PRESETS[bgLevel].blur}px) brightness(${BG_PRESETS[bgLevel].brightness}) saturate(1.05) contrast(1.05)`,
              transform: `scale(${BG_PRESETS[bgLevel].scale})`,
            }}
          />
        )}
        <div
          className="pointer-events-none absolute left-1/2 -translate-x-1/2 rounded-[50%]"
          style={{
            bottom: "6%",
            width: "46%",
            height: "9%",
            background: "radial-gradient(closest-side, rgba(0,0,0,0.55), rgba(0,0,0,0))",
            filter: "blur(6px)",
          }}
        />
        <div
          className="pointer-events-none absolute inset-0"
          style={{ boxShadow: "inset 0 0 120px 40px rgba(0,0,0,0.55)" }}
        />

        <div ref={canvasRef} className="absolute inset-0" />

        {!modelLoaded && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 px-6 text-center">
            <div
              className="relative flex h-40 w-40 items-center justify-center rounded-full border border-white/10"
              style={{
                background: `radial-gradient(circle at 50% 35%, ${speakerColor}55, #101010 70%)`,
              }}
            >
              <div className="flex flex-col items-center gap-2">
                <div className="flex gap-3">
                  <span
                    className="block rounded-full bg-white/85 transition-all"
                    style={{
                      width: 14,
                      height: cue?.params.ParamEyeLOpen ? 6 + 8 * cue.params.ParamEyeLOpen : 12,
                    }}
                  />
                  <span
                    className="block rounded-full bg-white/85 transition-all"
                    style={{
                      width: 14,
                      height: cue?.params.ParamEyeROpen ? 6 + 8 * cue.params.ParamEyeROpen : 12,
                    }}
                  />
                </div>
                <span
                  className="block rounded-full bg-white/80 transition-all"
                  style={{ width: 34, height: 6 + mouth * 22 }}
                />
              </div>
            </div>
            <div className="text-[12px] text-neutral-300">{speakerName || "等待台词"}</div>
            <div className="max-w-md text-[11px] leading-relaxed text-neutral-400">
              {!runtimeReady
                ? "正在加载 Live2D 运行时（Cubism Core + pixi 插件）…"
                : modelError
                  ? `模型加载失败：${modelError}`
                  : modelUrl
                    ? `正在加载模型：${modelUrl}`
                    : "尚未配置 Live2D 模型。把模型放到 assets/models/<名称>/，然后在下方填入 .model3.json 的地址。"}
            </div>
            <div className="flex items-center gap-2">
              <input
                value={modelInput}
                onChange={(event) => setModelInput(event.target.value)}
                placeholder="/assets/models/Haru/Haru.model3.json"
                className="h-7 w-80 rounded border border-[#2a2a2a] bg-[#151515] px-2 text-[11px] text-neutral-200 outline-none focus:border-[#3a3a3a]"
              />
              <button
                type="button"
                onClick={commitModel}
                className="h-7 rounded bg-[#2a2a2a] px-2 text-[11px] text-neutral-200 hover:bg-[#333]"
              >
                加载
              </button>
            </div>
            <div className="text-[10px] text-neutral-600">
              运行时：{runtimeReady ? "就绪" : "未就绪"}｜状态：{stageStatus}｜
              {debugInfo || "无诊断信息"}
            </div>
            {modelError && <div className="text-[10px] text-rose-400">{modelError}</div>}
          </div>
        )}

        {modelUrl && modelError && (
          <div className="absolute bottom-3 left-3 rounded bg-black/60 px-2 py-1 text-[10px] text-rose-300">
            {modelError}
          </div>
        )}

        {cueError && (
          <div className="absolute bottom-3 right-3 rounded bg-black/60 px-2 py-1 text-[10px] text-amber-300">
            {cueError}
          </div>
        )}

        {cueText && (
          <div className="pointer-events-none absolute inset-x-0 bottom-3 flex justify-center px-8">
            <div
              className="max-w-[75%] rounded-lg border border-white/10 px-3 py-1.5 text-center text-[13px] leading-relaxed text-neutral-100"
              style={{ background: "rgba(8,10,14,0.72)", textShadow: "0 1px 2px rgba(0,0,0,0.8)" }}
            >
              {cueText}
            </div>
          </div>
        )}
      </div>

      <div className="flex h-9 shrink-0 items-center gap-2 border-t border-[#242424] bg-[#141414] px-3">
        <button
          type="button"
          onClick={() => setIsPlaying(!isPlaying)}
          className="h-6 shrink-0 whitespace-nowrap rounded bg-[#2a2a2a] px-3 text-[11px] text-neutral-200 hover:bg-[#343434]"
        >
          {isPlaying ? "暂停" : "播放"}
        </button>
        <button
          type="button"
          onClick={() => setCurrentTime(0)}
          className="h-6 shrink-0 whitespace-nowrap rounded bg-[#1e1e1e] px-2.5 text-[11px] text-neutral-400 hover:bg-[#2a2a2a]"
        >
          回到开头
        </button>
        <div className="relative h-1 min-w-[48px] flex-1 overflow-hidden rounded bg-[#1c1c1c]">
          <div
            className="absolute inset-y-0 left-0 bg-[#3b82f6]"
            style={{ width: `${(currentTime / Math.max(1, script.media.duration ?? 1)) * 100}%` }}
          />
        </div>
        <span className="shrink-0 whitespace-nowrap text-[11px] text-neutral-400">
          {cue ? `#${cue.segment_id} ${speakerName}` : "句间"}
        </span>
        <label className="flex shrink-0 items-center gap-1 whitespace-nowrap text-[10px] text-neutral-500">
          缩放
          <input
            type="range"
            min={0.6}
            max={3}
            step={0.1}
            value={zoom}
            onChange={(event) => setZoom(Number(event.target.value))}
            className="w-16"
          />
        </label>
        <button
          type="button"
          onClick={() => setControlsOpen((value) => !value)}
          className={`h-6 shrink-0 whitespace-nowrap rounded px-2 text-[10px] transition-colors ${
            controlsOpen
              ? "bg-[#333333] text-white"
              : "bg-[#1e1e1e] text-neutral-400 hover:bg-[#2a2a2a] hover:text-neutral-200"
          }`}
        >
          动作与调试
        </button>
      </div>

      {controlsOpen && (
        <div className="shrink-0 space-y-1.5 border-t border-[#242424] bg-[#111111] px-3 py-2 text-[10px]">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setMouthTest((value) => !value)}
              className="h-6 shrink-0 whitespace-nowrap rounded bg-[#1e1e1e] px-2 text-neutral-300 hover:bg-[#2a2a2a]"
            >
              {mouthTest ? "口型测试中" : "口型测试"}
            </button>
            <button
              type="button"
              onClick={() => setMotionsOff((value) => !value)}
              className="h-6 shrink-0 whitespace-nowrap rounded bg-[#1e1e1e] px-2 text-neutral-300 hover:bg-[#2a2a2a]"
            >
              {motionsOff ? "自带动作已停" : "停用自带动作"}
            </button>
            {motionGroups.length > 0 && (
              <select
                defaultValue=""
                onChange={(event) => {
                  const group = event.target.value;
                  if (!group) return;
                  try {
                    modelRef.current?.motion(group, 0);
                  } catch {
                    /* 忽略 */
                  }
                  event.target.value = "";
                }}
                className="h-6 max-w-[160px] rounded border border-[#2a2a2a] bg-[#151515] px-1.5 text-[10px] text-sky-200 outline-none"
              >
                <option value="">模型动作 ({motionGroups.length})</option>
                {motionGroups.map((group) => (
                  <option key={group} value={group}>
                    {group}
                  </option>
                ))}
              </select>
            )}
            {expressions.length > 0 && (
              <select
                defaultValue=""
                onChange={(event) => {
                  const name = event.target.value;
                  if (!name) return;
                  try {
                    modelRef.current?.expression(name);
                  } catch {
                    /* 忽略 */
                  }
                  event.target.value = "";
                }}
                className="h-6 max-w-[160px] rounded border border-[#2a2a2a] bg-[#151515] px-1.5 text-[10px] text-purple-200 outline-none"
              >
                <option value="">模型表情 ({expressions.length})</option>
                {expressions.map((name) => (
                  <option key={name} value={name}>
                    {name}
                  </option>
                ))}
              </select>
            )}
            {debugInfo && <span className="truncate text-neutral-500">{debugInfo}</span>}
            {liveInfo && <span className="truncate text-amber-500/80">{liveInfo}</span>}
          </div>
          <div className="flex items-center gap-1 overflow-x-auto pb-0.5">
            {(
              [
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
              ] as const
            ).map(([id, label]) => {
              const item = catalog[id];
              return (
                <button
                  key={id}
                  type="button"
                  disabled={!item}
                  onClick={() =>
                    item &&
                    setForceAction({
                      params: item.params,
                      startedAt: performance.now(),
                      duration: Math.max(0.8, item.duration),
                    })
                  }
                  className="h-6 shrink-0 whitespace-nowrap rounded bg-[#1e1e1e] px-2 text-[10px] text-neutral-400 hover:bg-[#2a2a2a] disabled:opacity-40"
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
        dubMuted={false}
        vocals={null}
        muteVocals
        bgm={null}
        muteBgm
        replacesSource={dubClips.replacesSource}
      />
    </div>
  );
};
