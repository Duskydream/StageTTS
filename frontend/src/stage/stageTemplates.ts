import type {
  ActorLayer,
  LayerTransform,
  ProjectScript,
  StageCameraPreset,
  StageConfig,
  StageLayer,
  StagePreset,
} from "../types/script";

export function getAspectDimensions(aspectRatio: StageConfig["aspect_ratio"]): {
  width: number;
  height: number;
} {
  if (aspectRatio === "9:16") {
    return { width: 1080, height: 1920 };
  }
  if (aspectRatio === "1:1") {
    return { width: 1080, height: 1080 };
  }
  return { width: 1920, height: 1080 };
}

export function cloneStageConfig(stage: StageConfig): StageConfig {
  return JSON.parse(JSON.stringify(stage)) as StageConfig;
}

function makeTransform(partial: Partial<LayerTransform> = {}): LayerTransform {
  return {
    x: partial.x ?? 0.5,
    y: partial.y ?? 0.5,
    scale: partial.scale ?? 1.0,
    width: partial.width ?? null,
    height: partial.height ?? null,
    rotation: partial.rotation ?? 0,
    flip_x: partial.flip_x ?? false,
    opacity: partial.opacity ?? 1.0,
    parallax: partial.parallax ?? 0,
  };
}

export const BUILTIN_STAGE_PRESETS: StagePreset[] = [
  {
    preset_id: "podcast_duo",
    name: "双人播客演播室",
    description: "双角色左右对坐、前景播客桌与双电容麦、自动跟焦与 16 频段频谱条。",
    builtin: true,
    created_at: "2026-01-01T00:00:00+00:00",
    stage: {
      version: "1.0",
      template_id: "podcast_duo",
      aspect_ratio: "16:9",
      width: 1920,
      height: 1080,
      active_camera_id: "wide",
      auto_focus_speaker: true,
      auto_focus_zoom: 1.18,
      default_transition_sec: 0.45,
      cues: [],
      cameras: [
        { id: "wide", label: "全景双人", x: 0.5, y: 0.5, zoom: 1.0 },
        { id: "focus_slot_1", label: "特写 左侧角色", x: 0.32, y: 0.48, zoom: 1.28 },
        { id: "focus_slot_2", label: "特写 右侧角色", x: 0.68, y: 0.48, zoom: 1.28 },
      ],
      layers: [
        {
          id: "bg_main",
          name: "播客暖暗背景",
          type: "backdrop",
          visible: true,
          locked: false,
          kind: "gradient",
          color: "#171514",
          gradient_end: "#0b0b0c",
          gradient_angle: 165,
          asset_url: null,
          fit: "cover",
          blur: 0,
          brightness: 1,
          contrast: 1,
          saturate: 1,
          vignette: 0.42,
          transform: makeTransform({ parallax: 0.05 }),
        },
        {
          id: "light_main",
          name: "演播追光灯",
          type: "lighting",
          visible: true,
          locked: false,
          ambient_tint: "#ffe8cc",
          ambient_strength: 0.06,
          spotlight_enabled: true,
          spotlight_follow_speaker: true,
          spotlight_x: 0.5,
          spotlight_y: 0.35,
          spotlight_radius: 0.56,
          spotlight_intensity: 0.26,
          spotlight_color: "#fff3de",
          follow_emotion: false,
          particles: "dust",
          particle_density: 0.28,
          transform: makeTransform({ parallax: 0.08 }),
        },
        {
          id: "actor_slot_1",
          name: "主持人 A",
          type: "actor",
          visible: true,
          locked: false,
          speaker: "SLOT_1",
          avatar_override: null,
          speaking_scale_boost: 1.05,
          idle_dim: 0.72,
          idle_breath: true,
          show_shadow: true,
          enter_mode: "always_on",
          transform: makeTransform({ x: 0.3, y: 0.58, scale: 0.88, parallax: 0.18 }),
        },
        {
          id: "actor_slot_2",
          name: "嘉宾 B",
          type: "actor",
          visible: true,
          locked: false,
          speaker: "SLOT_2",
          avatar_override: null,
          speaking_scale_boost: 1.05,
          idle_dim: 0.72,
          idle_breath: true,
          show_shadow: true,
          enter_mode: "always_on",
          transform: makeTransform({ x: 0.7, y: 0.58, scale: 0.88, flip_x: true, parallax: 0.18 }),
        },
        {
          id: "prop_desk",
          name: "播客长桌",
          type: "prop",
          visible: true,
          locked: false,
          asset_url: "/assets/stage_assets/builtin/podcast_desk.svg",
          kind: "builtin_svg",
          fit: "contain",
          idle_motion: "none",
          transform: makeTransform({ x: 0.5, y: 0.89, width: 0.92, height: 0.24, parallax: 0.28 }),
        },
        {
          id: "prop_mic_left",
          name: "左侧电容麦",
          type: "prop",
          visible: true,
          locked: false,
          asset_url: "/assets/stage_assets/builtin/studio_mic.svg",
          kind: "builtin_svg",
          fit: "contain",
          idle_motion: "none",
          transform: makeTransform({ x: 0.37, y: 0.75, width: 0.085, height: 0.2, parallax: 0.3 }),
        },
        {
          id: "prop_mic_right",
          name: "右侧电容麦",
          type: "prop",
          visible: true,
          locked: false,
          asset_url: "/assets/stage_assets/builtin/studio_mic.svg",
          kind: "builtin_svg",
          fit: "contain",
          idle_motion: "none",
          transform: makeTransform({
            x: 0.63,
            y: 0.75,
            width: 0.085,
            height: 0.2,
            flip_x: true,
            parallax: 0.3,
          }),
        },
        {
          id: "hud_main",
          name: "字幕与播客 HUD",
          type: "hud",
          visible: true,
          locked: false,
          transform: makeTransform(),
          subtitle: {
            enabled: true,
            mode: "target",
            x: 0.5,
            y: 0.87,
            max_width: 0.78,
            font_family: "Noto Sans CJK SC, Microsoft YaHei, PingFang SC, sans-serif",
            font_size: 36,
            secondary_font_size: 24,
            color: "#F5F5F5",
            secondary_color: "#C4C4C4",
            outline_color: "#000000",
            outline_width: 4,
            bg_color: "#0B0D12",
            bg_opacity: 0.68,
            border_radius: 8,
            padding_x: 24,
            padding_y: 12,
            align: "center",
            show_speaker_prefix: false,
          },
          nameplate: {
            enabled: true,
            style: "broadcast_bar",
            placement: "auto_actor",
            x: 0.08,
            y: 0.82,
            font_size: 24,
          },
          visualizer: {
            enabled: true,
            style: "bars",
            x: 0.5,
            y: 0.96,
            width: 0.34,
            height: 0.045,
            color_mode: "speaker",
            custom_color: "#E4E4E4",
            opacity: 0.82,
          },
          badge: {
            show_ai_compliance: true,
            ai_badge_position: "top_right",
            logo_url: null,
            logo_x: 0.07,
            logo_y: 0.08,
            logo_scale: 0.12,
          },
        },
      ],
    },
  },
  {
    preset_id: "podcast_roundtable",
    name: "多人圆桌对话",
    description: "按项目角色数自动均分 2–4 个站位，说话高亮放大、倾听柔和压暗。",
    builtin: true,
    created_at: "2026-01-01T00:00:00+00:00",
    stage: {
      version: "1.0",
      template_id: "podcast_roundtable",
      aspect_ratio: "16:9",
      width: 1920,
      height: 1080,
      active_camera_id: "wide",
      auto_focus_speaker: true,
      auto_focus_zoom: 1.2,
      default_transition_sec: 0.45,
      cues: [],
      cameras: [
        { id: "wide", label: "全景圆桌", x: 0.5, y: 0.5, zoom: 1.0 },
        { id: "focus_slot_1", label: "特写 角色 1", x: 0.25, y: 0.48, zoom: 1.26 },
        { id: "focus_slot_2", label: "特写 角色 2", x: 0.5, y: 0.48, zoom: 1.26 },
        { id: "focus_slot_3", label: "特写 角色 3", x: 0.75, y: 0.48, zoom: 1.26 },
      ],
      layers: [
        {
          id: "bg_main",
          name: "圆桌演播背景",
          type: "backdrop",
          visible: true,
          locked: false,
          kind: "gradient",
          color: "#14161a",
          gradient_end: "#090a0d",
          gradient_angle: 180,
          asset_url: null,
          fit: "cover",
          blur: 0,
          brightness: 1,
          contrast: 1,
          saturate: 1,
          vignette: 0.38,
          transform: makeTransform({ parallax: 0.05 }),
        },
        {
          id: "light_main",
          name: "演播追光与微尘",
          type: "lighting",
          visible: true,
          locked: false,
          ambient_tint: "#ffffff",
          ambient_strength: 0,
          spotlight_enabled: true,
          spotlight_follow_speaker: true,
          spotlight_x: 0.5,
          spotlight_y: 0.35,
          spotlight_radius: 0.55,
          spotlight_intensity: 0.24,
          spotlight_color: "#fff7e6",
          follow_emotion: false,
          particles: "dust",
          particle_density: 0.35,
          transform: makeTransform({ parallax: 0.08 }),
        },
        {
          id: "actor_slot_1",
          name: "圆桌角色 1",
          type: "actor",
          visible: true,
          locked: false,
          speaker: "SLOT_1",
          avatar_override: null,
          speaking_scale_boost: 1.05,
          idle_dim: 0.72,
          idle_breath: true,
          show_shadow: true,
          enter_mode: "always_on",
          transform: makeTransform({ x: 0.22, y: 0.6, scale: 0.8, parallax: 0.18 }),
        },
        {
          id: "actor_slot_2",
          name: "圆桌角色 2",
          type: "actor",
          visible: true,
          locked: false,
          speaker: "SLOT_2",
          avatar_override: null,
          speaking_scale_boost: 1.05,
          idle_dim: 0.72,
          idle_breath: true,
          show_shadow: true,
          enter_mode: "always_on",
          transform: makeTransform({ x: 0.5, y: 0.58, scale: 0.84, parallax: 0.2 }),
        },
        {
          id: "actor_slot_3",
          name: "圆桌角色 3",
          type: "actor",
          visible: true,
          locked: false,
          speaker: "SLOT_3",
          avatar_override: null,
          speaking_scale_boost: 1.05,
          idle_dim: 0.72,
          idle_breath: true,
          show_shadow: true,
          enter_mode: "always_on",
          transform: makeTransform({ x: 0.78, y: 0.6, scale: 0.8, flip_x: true, parallax: 0.18 }),
        },
        {
          id: "hud_main",
          name: "圆桌字幕 HUD",
          type: "hud",
          visible: true,
          locked: false,
          transform: makeTransform(),
          subtitle: {
            enabled: true,
            mode: "target",
            x: 0.5,
            y: 0.89,
            max_width: 0.78,
            font_family: "Noto Sans CJK SC, Microsoft YaHei, PingFang SC, sans-serif",
            font_size: 36,
            secondary_font_size: 24,
            color: "#F5F5F5",
            secondary_color: "#C4C4C4",
            outline_color: "#000000",
            outline_width: 4,
            bg_color: "#0B0D12",
            bg_opacity: 0.68,
            border_radius: 8,
            padding_x: 24,
            padding_y: 12,
            align: "center",
            show_speaker_prefix: false,
          },
          nameplate: {
            enabled: true,
            style: "pill_tag",
            placement: "auto_actor",
            x: 0.08,
            y: 0.82,
            font_size: 24,
          },
          visualizer: {
            enabled: false,
            style: "bars",
            x: 0.5,
            y: 0.96,
            width: 0.36,
            height: 0.05,
            color_mode: "speaker",
            custom_color: "#E4E4E4",
            opacity: 0.8,
          },
          badge: {
            show_ai_compliance: true,
            ai_badge_position: "top_right",
            logo_url: null,
            logo_x: 0.07,
            logo_y: 0.08,
            logo_scale: 0.12,
          },
        },
      ],
    },
  },
  {
    preset_id: "explainer_screen",
    name: "单人科普 / 画面讲解",
    description: "左侧 64% 演播大屏（支持原视频同步或多图/视频切页）+ 右侧主播与极简讲台。",
    builtin: true,
    created_at: "2026-01-01T00:00:00+00:00",
    stage: {
      version: "1.0",
      template_id: "explainer_screen",
      aspect_ratio: "16:9",
      width: 1920,
      height: 1080,
      active_camera_id: "wide",
      auto_focus_speaker: false,
      auto_focus_zoom: 1.15,
      default_transition_sec: 0.5,
      cues: [],
      cameras: [
        { id: "wide", label: "全景讲解", x: 0.5, y: 0.5, zoom: 1.0 },
        { id: "focus_screen", label: "特写 演播大屏", x: 0.36, y: 0.45, zoom: 1.42 },
        { id: "focus_host", label: "特写 主播", x: 0.8, y: 0.54, zoom: 1.45 },
      ],
      layers: [
        {
          id: "bg_main",
          name: "深灰演播背景",
          type: "backdrop",
          visible: true,
          locked: false,
          kind: "gradient",
          color: "#141416",
          gradient_end: "#0b0b0d",
          gradient_angle: 135,
          asset_url: null,
          fit: "cover",
          blur: 0,
          brightness: 1,
          contrast: 1,
          saturate: 1,
          vignette: 0.35,
          transform: makeTransform({ parallax: 0.04 }),
        },
        {
          id: "screen_main",
          name: "演播大屏",
          type: "media_screen",
          visible: true,
          locked: false,
          source_mode: "source_video",
          items: [],
          active_item_id: null,
          fit: "contain",
          frame_style: "monitor",
          border_radius: 10,
          border_color: "#383838",
          border_width: 2,
          shadow: true,
          transition: "fade",
          transform: makeTransform({ x: 0.36, y: 0.44, width: 0.64, height: 0.66, parallax: 0.12 }),
        },
        {
          id: "light_main",
          name: "讲解聚光",
          type: "lighting",
          visible: true,
          locked: false,
          ambient_tint: "#ffffff",
          ambient_strength: 0,
          spotlight_enabled: true,
          spotlight_follow_speaker: false,
          spotlight_x: 0.8,
          spotlight_y: 0.38,
          spotlight_radius: 0.45,
          spotlight_intensity: 0.22,
          spotlight_color: "#fff7e6",
          follow_emotion: false,
          particles: "none",
          particle_density: 0.3,
          transform: makeTransform({ parallax: 0.06 }),
        },
        {
          id: "actor_slot_1",
          name: "主讲人",
          type: "actor",
          visible: true,
          locked: false,
          speaker: "SLOT_1",
          avatar_override: null,
          speaking_scale_boost: 1.03,
          idle_dim: 0.85,
          idle_breath: true,
          show_shadow: true,
          enter_mode: "always_on",
          transform: makeTransform({ x: 0.82, y: 0.58, scale: 0.84, parallax: 0.2 }),
        },
        {
          id: "prop_podium",
          name: "演播讲台",
          type: "prop",
          visible: true,
          locked: false,
          asset_url: "/assets/stage_assets/builtin/explainer_podium.svg",
          kind: "builtin_svg",
          fit: "contain",
          idle_motion: "none",
          transform: makeTransform({ x: 0.82, y: 0.89, width: 0.28, height: 0.24, parallax: 0.26 }),
        },
        {
          id: "hud_main",
          name: "科普字幕 HUD",
          type: "hud",
          visible: true,
          locked: false,
          transform: makeTransform(),
          subtitle: {
            enabled: true,
            mode: "target",
            x: 0.5,
            y: 0.89,
            max_width: 0.76,
            font_family: "Noto Sans CJK SC, Microsoft YaHei, PingFang SC, sans-serif",
            font_size: 36,
            secondary_font_size: 24,
            color: "#F5F5F5",
            secondary_color: "#C4C4C4",
            outline_color: "#000000",
            outline_width: 4,
            bg_color: "#0B0D12",
            bg_opacity: 0.68,
            border_radius: 8,
            padding_x: 24,
            padding_y: 12,
            align: "center",
            show_speaker_prefix: false,
          },
          nameplate: {
            enabled: true,
            style: "minimal",
            placement: "bottom_left",
            x: 0.04,
            y: 0.83,
            font_size: 24,
          },
          visualizer: {
            enabled: false,
            style: "bars",
            x: 0.5,
            y: 0.96,
            width: 0.36,
            height: 0.05,
            color_mode: "speaker",
            custom_color: "#E4E4E4",
            opacity: 0.8,
          },
          badge: {
            show_ai_compliance: true,
            ai_badge_position: "top_right",
            logo_url: null,
            logo_x: 0.07,
            logo_y: 0.08,
            logo_scale: 0.12,
          },
        },
      ],
    },
  },
  {
    preset_id: "chroma_studio",
    name: "纯净抠像演播间",
    description: "#00B140 标准绿幕背景与居中单人角色，适合二次剪辑或 OBS 色键抠像。",
    builtin: true,
    created_at: "2026-01-01T00:00:00+00:00",
    stage: {
      version: "1.0",
      template_id: "chroma_studio",
      aspect_ratio: "16:9",
      width: 1920,
      height: 1080,
      active_camera_id: "wide",
      auto_focus_speaker: false,
      auto_focus_zoom: 1.15,
      default_transition_sec: 0.4,
      cues: [],
      cameras: [
        { id: "wide", label: "标准半身", x: 0.5, y: 0.5, zoom: 1.0 },
        { id: "closeup", label: "近景特写", x: 0.5, y: 0.42, zoom: 1.35 },
      ],
      layers: [
        {
          id: "bg_chroma",
          name: "标准绿幕背景",
          type: "backdrop",
          visible: true,
          locked: false,
          kind: "chroma_key",
          color: "#00B140",
          gradient_end: "#00B140",
          gradient_angle: 180,
          asset_url: null,
          fit: "cover",
          blur: 0,
          brightness: 1,
          contrast: 1,
          saturate: 1,
          vignette: 0,
          transform: makeTransform({ parallax: 0 }),
        },
        {
          id: "actor_slot_1",
          name: "居中角色",
          type: "actor",
          visible: true,
          locked: false,
          speaker: "SLOT_1",
          avatar_override: null,
          speaking_scale_boost: 1.02,
          idle_dim: 1.0,
          idle_breath: true,
          show_shadow: false,
          enter_mode: "always_on",
          transform: makeTransform({ x: 0.5, y: 0.56, scale: 0.95, parallax: 0.1 }),
        },
        {
          id: "hud_main",
          name: "绿幕 HUD（默认精简）",
          type: "hud",
          visible: true,
          locked: false,
          transform: makeTransform(),
          subtitle: {
            enabled: false,
            mode: "target",
            x: 0.5,
            y: 0.89,
            max_width: 0.78,
            font_family: "Noto Sans CJK SC, Microsoft YaHei, PingFang SC, sans-serif",
            font_size: 38,
            secondary_font_size: 24,
            color: "#F5F5F5",
            secondary_color: "#C4C4C4",
            outline_color: "#000000",
            outline_width: 4,
            bg_color: "#0B0D12",
            bg_opacity: 0.68,
            border_radius: 8,
            padding_x: 24,
            padding_y: 12,
            align: "center",
            show_speaker_prefix: false,
          },
          nameplate: {
            enabled: false,
            style: "broadcast_bar",
            placement: "auto_actor",
            x: 0.08,
            y: 0.82,
            font_size: 24,
          },
          visualizer: {
            enabled: false,
            style: "bars",
            x: 0.5,
            y: 0.96,
            width: 0.36,
            height: 0.05,
            color_mode: "speaker",
            custom_color: "#E4E4E4",
            opacity: 0.8,
          },
          badge: {
            show_ai_compliance: true,
            ai_badge_position: "top_right",
            logo_url: null,
            logo_x: 0.07,
            logo_y: 0.08,
            logo_scale: 0.12,
          },
        },
      ],
    },
  },
];

function collectProjectSpeakers(script: ProjectScript): string[] {
  const ordered: string[] = [];
  const seen = new Set<string>();
  for (const seg of script.segments) {
    if (seg.speaker && seg.speaker !== "UNKNOWN" && !seen.has(seg.speaker)) {
      seen.add(seg.speaker);
      ordered.push(seg.speaker);
    }
  }
  for (const key of Object.keys(script.characters)) {
    if (key !== "UNKNOWN" && !seen.has(key)) {
      seen.add(key);
      ordered.push(key);
    }
  }
  if (!ordered.length && Object.keys(script.characters).length > 0) {
    ordered.push(Object.keys(script.characters)[0]);
  }
  return ordered;
}

/**
 * 将通用舞台模板实例化为绑定了当前项目角色的 StageConfig。
 */
export function instantiateStageTemplate(
  templateStage: StageConfig,
  script: ProjectScript,
  aspectOverride?: StageConfig["aspect_ratio"],
): StageConfig {
  const stage = cloneStageConfig(templateStage);
  if (aspectOverride) {
    const dims = getAspectDimensions(aspectOverride);
    stage.aspect_ratio = aspectOverride;
    stage.width = dims.width;
    stage.height = dims.height;
  }

  const speakers = collectProjectSpeakers(script);
  const effectiveSpeakers = speakers.length > 0 ? speakers : ["S01"];

  // 圆桌模板按当前项目角色数（2–4人）自动均分站位
  if (stage.template_id === "podcast_roundtable") {
    const count = Math.min(4, Math.max(1, effectiveSpeakers.length));
    const nonActors = stage.layers.filter((layer) => layer.type !== "actor");
    const hudIdx = nonActors.findIndex((layer) => layer.type === "hud");
    const actors: ActorLayer[] = [];
    const cameras: StageCameraPreset[] = [
      { id: "wide", label: "全景圆桌", x: 0.5, y: 0.5, zoom: 1.0 },
    ];

    for (let i = 0; i < count; i += 1) {
      const speaker = effectiveSpeakers[i];
      const displayName = script.characters[speaker]?.display_name ?? speaker;
      const x = count === 1 ? 0.5 : 0.18 + (0.64 * i) / (count - 1);
      const y = count >= 3 && (i === 0 || i === count - 1) ? 0.6 : 0.58;
      const scale = count >= 4 ? 0.72 : count === 3 ? 0.8 : 0.86;
      actors.push({
        id: `actor_${speaker}`,
        name: displayName,
        type: "actor",
        visible: true,
        locked: false,
        speaker,
        avatar_override: null,
        speaking_scale_boost: 1.05,
        idle_dim: 0.72,
        idle_breath: true,
        show_shadow: true,
        enter_mode: "always_on",
        transform: makeTransform({
          x,
          y,
          scale,
          flip_x: i >= Math.ceil(count / 2),
          parallax: 0.18 + (i % 2) * 0.02,
        }),
      });
      cameras.push({
        id: `focus_${speaker}`,
        label: `特写 ${displayName}`,
        x,
        y: 0.48,
        zoom: 1.28,
      });
    }

    const mergedLayers: StageLayer[] =
      hudIdx >= 0
        ? [...nonActors.slice(0, hudIdx), ...actors, ...nonActors.slice(hudIdx)]
        : [...nonActors, ...actors];
    stage.layers = mergedLayers;
    stage.cameras = cameras;
    return stage;
  }

  // 通用槽位绑定：将 SLOT_1 / SLOT_2 等替换为真实角色 key
  let slotCursor = 0;
  const boundSlots = new Map<string, string>();
  const nextLayers: StageLayer[] = [];

  for (const layer of stage.layers) {
    if (layer.type === "actor") {
      const slotMatch = /^SLOT_(\d+)$/i.exec(layer.speaker);
      if (slotMatch) {
        const slotIndex = Math.max(0, Number.parseInt(slotMatch[1], 10) - 1);
        if (slotIndex < effectiveSpeakers.length) {
          const speaker = effectiveSpeakers[slotIndex];
          const displayName = script.characters[speaker]?.display_name ?? speaker;
          boundSlots.set(layer.speaker, speaker);
          nextLayers.push({
            ...layer,
            id: `actor_${speaker}`,
            name: displayName,
            speaker,
          });
        } else if (slotIndex === 0) {
          const speaker = effectiveSpeakers[0];
          boundSlots.set(layer.speaker, speaker);
          nextLayers.push({
            ...layer,
            id: `actor_${speaker}`,
            name: script.characters[speaker]?.display_name ?? speaker,
            speaker,
          });
        }
        // 多余空槽位在单角色播客时略过，避免舞台出现无绑定空人影
        slotCursor += 1;
        continue;
      }
      if (!script.characters[layer.speaker] && effectiveSpeakers[slotCursor]) {
        const speaker = effectiveSpeakers[slotCursor];
        nextLayers.push({
          ...layer,
          speaker,
          name: script.characters[speaker]?.display_name ?? speaker,
        });
        slotCursor += 1;
        continue;
      }
      slotCursor += 1;
    }

    if (layer.type === "media_screen") {
      const hasSourceVideo = Boolean(script.media.source_video);
      nextLayers.push({
        ...layer,
        source_mode: hasSourceVideo ? "source_video" : "media_list",
      });
      continue;
    }

    nextLayers.push(layer);
  }

  // 若单角色落入双人播客模板，自动将唯一角色居中
  const actorLayers = nextLayers.filter((item): item is ActorLayer => item.type === "actor");
  if (stage.template_id === "podcast_duo" && actorLayers.length === 1) {
    actorLayers[0].transform = makeTransform({
      ...(actorLayers[0].transform ?? {}),
      x: 0.5,
      y: 0.57,
      scale: 0.92,
      flip_x: false,
    });
  }

  // 同步更新机位预设 ID 与展示名
  stage.cameras = stage.cameras.map((cam) => {
    const slotMatch = /^focus_(slot_\d+)$/i.exec(cam.id);
    if (slotMatch) {
      const slotKey = slotMatch[1].toUpperCase();
      const speaker = boundSlots.get(slotKey);
      if (speaker) {
        const displayName = script.characters[speaker]?.display_name ?? speaker;
        return { ...cam, id: `focus_${speaker}`, label: `特写 ${displayName}` };
      }
    }
    return cam;
  });

  stage.layers = nextLayers;
  return stage;
}

/**
 * 为尚未持久化 `script.stage` 的项目智能初始化默认舞台：
 * - 3+ 角色：多人圆桌对话 (`podcast_roundtable`)
 * - 2 角色：双人播客演播室 (`podcast_duo`)
 * - 单角色或带原视频讲解：单人科普/画面讲解 (`explainer_screen`)
 */
export function createDefaultStageForProject(script: ProjectScript): StageConfig {
  const speakers = collectProjectSpeakers(script);
  let targetTemplateId = "explainer_screen";
  if (speakers.length >= 3) {
    targetTemplateId = "podcast_roundtable";
  } else if (speakers.length === 2) {
    targetTemplateId = "podcast_duo";
  } else if (!script.media.source_video) {
    targetTemplateId = "explainer_screen";
  }

  const preset =
    BUILTIN_STAGE_PRESETS.find((item) => item.preset_id === targetTemplateId) ??
    BUILTIN_STAGE_PRESETS[0];
  return instantiateStageTemplate(preset.stage, script);
}
