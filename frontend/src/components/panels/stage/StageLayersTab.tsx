import {
  ArrowDown,
  ArrowUp,
  Box,
  Copy,
  Eye,
  EyeOff,
  GripVertical,
  Image as ImageIcon,
  Lock,
  type LucideIcon,
  Monitor,
  Plus,
  Sparkles,
  Trash2,
  Type,
  Unlock,
  User,
} from "lucide-react";
import type React from "react";
import { useState } from "react";
import { useProjectStore } from "../../../store/useProjectStore";
import type { ProjectScript, StageConfig, StageLayer } from "../../../types/script";

interface StageLayersTabProps {
  stage: StageConfig;
  script: ProjectScript;
  onJumpToProperties: () => void;
}

const LAYER_TYPE_META: Record<StageLayer["type"], { label: string; icon: LucideIcon }> = {
  backdrop: { label: "背景", icon: ImageIcon },
  media_screen: { label: "大屏", icon: Monitor },
  actor: { label: "演员", icon: User },
  prop: { label: "道具", icon: Box },
  lighting: { label: "灯光", icon: Sparkles },
  hud: { label: "HUD", icon: Type },
};

function makeLayerId(prefix: string, existingIds: Set<string>): string {
  let idx = 1;
  while (existingIds.has(`${prefix}_${idx}`)) {
    idx += 1;
  }
  return `${prefix}_${idx}`;
}

function createNewLayer(
  type: StageLayer["type"],
  stage: StageConfig,
  script: ProjectScript,
): StageLayer {
  const existingIds = new Set(stage.layers.map((item) => item.id));
  const baseTransform = {
    x: 0.5,
    y: 0.5,
    scale: 1,
    width: null,
    height: null,
    rotation: 0,
    flip_x: false,
    opacity: 1,
    parallax: 0.15,
  };

  if (type === "actor") {
    const usedSpeakers = new Set(
      stage.layers.filter((l) => l.type === "actor").map((l) => l.speaker),
    );
    const allSpeakers = Object.keys(script.characters).filter((key) => key !== "UNKNOWN");
    const nextSpeaker =
      allSpeakers.find((key) => !usedSpeakers.has(key)) ?? allSpeakers[0] ?? "S01";
    const displayName = script.characters[nextSpeaker]?.display_name ?? nextSpeaker;
    return {
      id: makeLayerId("actor", existingIds),
      name: displayName,
      type: "actor",
      visible: true,
      locked: false,
      speaker: nextSpeaker,
      avatar_override: null,
      speaking_scale_boost: 1.04,
      idle_dim: 0.72,
      idle_breath: true,
      show_shadow: true,
      enter_mode: "always_on",
      transform: { ...baseTransform, y: 0.58, scale: 0.85, parallax: 0.18 },
    };
  }

  if (type === "media_screen") {
    return {
      id: makeLayerId("screen", existingIds),
      name: "演播大屏",
      type: "media_screen",
      visible: true,
      locked: false,
      source_mode: script.media.source_video ? "source_video" : "media_list",
      items: [],
      active_item_id: null,
      fit: "contain",
      frame_style: "monitor",
      border_radius: 10,
      border_color: "#383838",
      border_width: 2,
      shadow: true,
      transition: "fade",
      transform: { ...baseTransform, x: 0.36, y: 0.45, width: 0.6, height: 0.62, parallax: 0.12 },
    };
  }

  if (type === "prop") {
    return {
      id: makeLayerId("prop", existingIds),
      name: "电容麦克风",
      type: "prop",
      visible: true,
      locked: false,
      asset_url: "/assets/stage_assets/builtin/studio_mic.svg",
      kind: "builtin_svg",
      fit: "contain",
      idle_motion: "none",
      transform: { ...baseTransform, y: 0.78, width: 0.12, height: 0.24, parallax: 0.28 },
    };
  }

  if (type === "backdrop") {
    return {
      id: makeLayerId("bg", existingIds),
      name: "背景层",
      type: "backdrop",
      visible: true,
      locked: false,
      kind: "gradient",
      color: "#15161a",
      gradient_end: "#0a0b0e",
      gradient_angle: 180,
      asset_url: null,
      fit: "cover",
      blur: 0,
      brightness: 1,
      contrast: 1,
      saturate: 1,
      vignette: 0.35,
      transform: { ...baseTransform, parallax: 0.05 },
    };
  }

  if (type === "lighting") {
    return {
      id: makeLayerId("light", existingIds),
      name: "灯光与氛围",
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
      spotlight_intensity: 0.22,
      spotlight_color: "#fff7e6",
      follow_emotion: false,
      particles: "dust",
      particle_density: 0.35,
      transform: { ...baseTransform, parallax: 0.08 },
    };
  }

  return {
    id: makeLayerId("hud", existingIds),
    name: "字幕与 HUD",
    type: "hud",
    visible: true,
    locked: false,
    transform: { ...baseTransform, parallax: 0 },
    subtitle: {
      enabled: true,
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
      enabled: true,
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
  };
}

/**
 * OBS / PS 风格图层树：顶部为最前景（高 z-index），底部为背景，支持拖拽重排、显隐、锁定与新增。
 */
export const StageLayersTab: React.FC<StageLayersTabProps> = ({
  stage,
  script,
  onJumpToProperties,
}) => {
  const selectedLayerId = useProjectStore((s) => s.selectedStageLayerId);
  const selectStageLayer = useProjectStore((s) => s.selectStageLayer);
  const setStageLayers = useProjectStore((s) => s.setStageLayers);
  const updateStageLayer = useProjectStore((s) => s.updateStageLayer);

  const [addMenuOpen, setAddMenuOpen] = useState(false);
  const [draggingId, setDraggingId] = useState<string | null>(null);
  const [dragOverId, setDragOverId] = useState<string | null>(null);

  // 界面从顶到底按前景→背景倒序展示（符合 OBS / PS 直觉）
  const visualLayers = [...stage.layers].reverse();

  const handleAddLayer = (type: StageLayer["type"]) => {
    const created = createNewLayer(type, stage, script);
    const next = [...stage.layers];
    if (type === "backdrop") {
      next.unshift(created);
    } else if (type === "hud") {
      next.push(created);
    } else {
      const hudIdx = next.findIndex((item) => item.type === "hud");
      if (hudIdx >= 0) {
        next.splice(hudIdx, 0, created);
      } else {
        next.push(created);
      }
    }
    setStageLayers(next);
    selectStageLayer(created.id);
    setAddMenuOpen(false);
    onJumpToProperties();
  };

  const handleMove = (layerId: string, deltaZ: 1 | -1) => {
    const idx = stage.layers.findIndex((item) => item.id === layerId);
    if (idx === -1) return;
    const targetIdx = idx + deltaZ;
    if (targetIdx < 0 || targetIdx >= stage.layers.length) return;
    const next = [...stage.layers];
    const [moved] = next.splice(idx, 1);
    next.splice(targetIdx, 0, moved);
    setStageLayers(next);
  };

  const handleDuplicate = (layer: StageLayer) => {
    const copy = JSON.parse(JSON.stringify(layer)) as StageLayer;
    const existingIds = new Set(stage.layers.map((item) => item.id));
    copy.id = makeLayerId(layer.type, existingIds);
    copy.name = `${layer.name} 副本`;
    copy.locked = false;
    const idx = stage.layers.findIndex((item) => item.id === layer.id);
    const next = [...stage.layers];
    next.splice(idx + 1, 0, copy);
    setStageLayers(next);
    selectStageLayer(copy.id);
  };

  const handleDelete = (layerId: string) => {
    setStageLayers(stage.layers.filter((item) => item.id !== layerId));
    if (selectedLayerId === layerId) {
      selectStageLayer(null);
    }
  };

  const handleDropOn = (targetLayerId: string) => {
    if (!draggingId || draggingId === targetLayerId) {
      setDraggingId(null);
      setDragOverId(null);
      return;
    }
    const visualOrder = [...visualLayers];
    const fromIdx = visualOrder.findIndex((item) => item.id === draggingId);
    const toIdx = visualOrder.findIndex((item) => item.id === targetLayerId);
    if (fromIdx === -1 || toIdx === -1) {
      setDraggingId(null);
      setDragOverId(null);
      return;
    }
    const [moved] = visualOrder.splice(fromIdx, 1);
    visualOrder.splice(toIdx, 0, moved);
    setStageLayers(visualOrder.reverse());
    setDraggingId(null);
    setDragOverId(null);
  };

  return (
    <div className="flex h-full min-h-0 flex-col">
      {/* 顶部工具条 */}
      <div className="relative flex items-center justify-between border-b border-[#2E2E2E] px-2.5 py-1.5">
        <span className="text-[11px] text-[#999999]">
          图层栈{" "}
          <span className="font-mono tabular-nums text-[#E4E4E4]">{stage.layers.length}</span>
          <span className="ml-1.5 text-[10px] text-[#666666]">前景在上 · 拖拽排序</span>
        </span>
        <button
          type="button"
          onClick={() => setAddMenuOpen((v) => !v)}
          className="flex h-6 items-center gap-1 rounded-[3px] border border-[#3F3F3F] bg-[#2A2A2A] px-2 text-[11px] text-[#E4E4E4] hover:bg-[#333333]"
        >
          <Plus className="h-3 w-3" strokeWidth={1.5} />
          <span>添加图层</span>
        </button>

        {addMenuOpen && (
          <div className="absolute right-2.5 top-8 z-30 w-36 rounded-[4px] border border-[#3F3F3F] bg-[#212121] py-1 text-[11px] text-[#E4E4E4]">
            {(
              [
                ["actor", "演员角色"],
                ["media_screen", "演播大屏"],
                ["prop", "前景/中景道具"],
                ["backdrop", "背景层"],
                ["lighting", "灯光与粒子"],
                ["hud", "字幕 / HUD"],
              ] as const
            ).map(([type, title]) => {
              const Icon = LAYER_TYPE_META[type].icon;
              return (
                <button
                  key={type}
                  type="button"
                  onClick={() => handleAddLayer(type)}
                  className="flex w-full items-center gap-2 px-2.5 py-1.5 text-left hover:bg-[#333333]"
                >
                  <Icon className="h-3.5 w-3.5 text-[#999999]" strokeWidth={1.5} />
                  <span>{title}</span>
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* 可拖拽图层列表 */}
      <div className="min-h-0 flex-1 overflow-y-auto py-1">
        {visualLayers.length === 0 ? (
          <div className="px-3 py-8 text-center text-[11px] text-[#666666]">
            当前舞台暂无图层，点击右上角「添加图层」或套用预设模板。
          </div>
        ) : (
          visualLayers.map((layer) => {
            const meta = LAYER_TYPE_META[layer.type];
            const Icon = meta.icon;
            const isSelected = layer.id === selectedLayerId;
            const zIndex = stage.layers.findIndex((item) => item.id === layer.id);
            const isDragOver = dragOverId === layer.id && draggingId !== layer.id;

            return (
              <div
                key={layer.id}
                draggable
                onDragStart={() => setDraggingId(layer.id)}
                onDragOver={(event) => {
                  event.preventDefault();
                  if (dragOverId !== layer.id) setDragOverId(layer.id);
                }}
                onDragLeave={() => {
                  if (dragOverId === layer.id) setDragOverId(null);
                }}
                onDrop={(event) => {
                  event.preventDefault();
                  handleDropOn(layer.id);
                }}
                onDragEnd={() => {
                  setDraggingId(null);
                  setDragOverId(null);
                }}
                onClick={() => selectStageLayer(layer.id)}
                onDoubleClick={() => {
                  selectStageLayer(layer.id);
                  onJumpToProperties();
                }}
                className={`group flex cursor-pointer items-center gap-1.5 border-b border-[#262626] px-2 py-1.5 text-[11px] transition-colors ${
                  isDragOver ? "border-t-2 border-t-[#E4E4E4]" : ""
                } ${
                  isSelected
                    ? "bg-[#303030] text-[#E4E4E4]"
                    : "bg-transparent text-[#CCCCCC] hover:bg-[#282828]"
                } ${!layer.visible ? "opacity-50" : ""}`}
              >
                <GripVertical
                  className="h-3.5 w-3.5 shrink-0 cursor-grab text-[#666666] group-hover:text-[#999999]"
                  strokeWidth={1.5}
                />
                <Icon className="h-3.5 w-3.5 shrink-0 text-[#999999]" strokeWidth={1.5} />
                <div className="min-w-0 flex-1">
                  <div className="truncate font-medium leading-tight">{layer.name}</div>
                  <div className="flex items-center gap-1.5 text-[10px] text-[#777777]">
                    <span>{meta.label}</span>
                    {layer.type === "actor" && (
                      <span className="truncate font-mono text-[#888888]">{layer.speaker}</span>
                    )}
                    <span className="font-mono tabular-nums">z{zIndex}</span>
                  </div>
                </div>

                {/* 快捷操作按钮 */}
                <div
                  className="flex shrink-0 items-center gap-0.5"
                  onClick={(event) => event.stopPropagation()}
                >
                  <button
                    type="button"
                    title="上移一层（更靠前景）"
                    disabled={zIndex >= stage.layers.length - 1}
                    onClick={() => handleMove(layer.id, 1)}
                    className="rounded-[2px] p-1 text-[#888888] hover:bg-[#3A3A3A] hover:text-[#E4E4E4] disabled:opacity-25"
                  >
                    <ArrowUp className="h-3 w-3" strokeWidth={1.5} />
                  </button>
                  <button
                    type="button"
                    title="下移一层（更靠背景）"
                    disabled={zIndex <= 0}
                    onClick={() => handleMove(layer.id, -1)}
                    className="rounded-[2px] p-1 text-[#888888] hover:bg-[#3A3A3A] hover:text-[#E4E4E4] disabled:opacity-25"
                  >
                    <ArrowDown className="h-3 w-3" strokeWidth={1.5} />
                  </button>
                  <button
                    type="button"
                    title={layer.visible ? "隐藏图层" : "显示图层"}
                    onClick={() => updateStageLayer(layer.id, { visible: !layer.visible })}
                    className="rounded-[2px] p-1 text-[#999999] hover:bg-[#3A3A3A] hover:text-[#E4E4E4]"
                  >
                    {layer.visible ? (
                      <Eye className="h-3 w-3" strokeWidth={1.5} />
                    ) : (
                      <EyeOff className="h-3 w-3 text-[#666666]" strokeWidth={1.5} />
                    )}
                  </button>
                  <button
                    type="button"
                    title={layer.locked ? "解锁图层" : "锁定图层"}
                    onClick={() => updateStageLayer(layer.id, { locked: !layer.locked })}
                    className="rounded-[2px] p-1 text-[#999999] hover:bg-[#3A3A3A] hover:text-[#E4E4E4]"
                  >
                    {layer.locked ? (
                      <Lock className="h-3 w-3 text-[#C98A3E]" strokeWidth={1.5} />
                    ) : (
                      <Unlock className="h-3 w-3 text-[#666666]" strokeWidth={1.5} />
                    )}
                  </button>
                  <button
                    type="button"
                    title="复制图层"
                    onClick={() => handleDuplicate(layer)}
                    className="rounded-[2px] p-1 text-[#888888] hover:bg-[#3A3A3A] hover:text-[#E4E4E4]"
                  >
                    <Copy className="h-3 w-3" strokeWidth={1.5} />
                  </button>
                  <button
                    type="button"
                    title="删除图层"
                    onClick={() => handleDelete(layer.id)}
                    className="rounded-[2px] p-1 text-[#888888] hover:bg-[#3A3A3A] hover:text-[#C95252]"
                  >
                    <Trash2 className="h-3 w-3" strokeWidth={1.5} />
                  </button>
                </div>
              </div>
            );
          })
        )}
      </div>

      {/* 底部选中提示 */}
      <div className="border-t border-[#2E2E2E] px-2.5 py-1.5 text-[10px] text-[#777777]">
        双击图层或切到「属性」调节参数；可在画布直接拖拽、缩放与旋转。
      </div>
    </div>
  );
};
