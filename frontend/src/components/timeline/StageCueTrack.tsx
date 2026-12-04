import {
  Camera,
  ChevronDown,
  ChevronRight,
  Eye,
  type LucideIcon,
  Monitor,
  Plus,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import type React from "react";
import { useState } from "react";
import { useProjectStore } from "../../store/useProjectStore";
import type { MediaScreenLayer, StageConfig, StageCue } from "../../types/script";

export const CUE_KIND_META: Record<
  StageCue["kind"],
  {
    label: string;
    short: string;
    dotColor: string;
    icon: LucideIcon;
  }
> = {
  camera: { label: "切机位", short: "机位", dotColor: "#5B8DEF", icon: Camera },
  media_switch: { label: "大屏切图", short: "切图", dotColor: "#4FA882", icon: Monitor },
  lighting_mood: { label: "灯光氛围", short: "灯光", dotColor: "#C99A4E", icon: Sparkles },
  layer_patch: { label: "图层显隐", short: "图层", dotColor: "#A3A3A3", icon: Eye },
};

const MOOD_LABELS: Record<NonNullable<StageCue["mood"]>, string> = {
  neutral: "标准中性",
  warm: "暖色聚焦",
  cool: "冷调科技",
  dramatic: "戏剧强对比",
  dim: "暗场聚焦",
};

export function describeStageCue(cue: StageCue, stage: StageConfig): string {
  if (cue.kind === "camera") {
    const cam = stage.cameras.find((item) => item.id === cue.camera_id);
    return cam?.label ?? cue.camera_id ?? "全景";
  }
  if (cue.kind === "media_switch") {
    const screen = stage.layers.find(
      (item): item is MediaScreenLayer =>
        item.type === "media_screen" && (!cue.layer_id || item.id === cue.layer_id),
    );
    const media = screen?.items.find((item) => item.id === cue.media_item_id);
    return media?.label ?? cue.media_item_id ?? "素材";
  }
  if (cue.kind === "lighting_mood") {
    return cue.mood ? (MOOD_LABELS[cue.mood] ?? cue.mood) : "灯光";
  }
  const layer = stage.layers.find((item) => item.id === cue.layer_id);
  const vis = cue.patch?.visible;
  const suffix = typeof vis === "boolean" ? (vis ? "显示" : "隐藏") : "变更";
  return `${layer?.name ?? cue.layer_id ?? "图层"}·${suffix}`;
}

export function createStageCueAtTime(
  kind: StageCue["kind"],
  timeSec: number,
  stage: StageConfig,
): StageCue {
  const rounded = Math.max(0, Number(timeSec.toFixed(2)));
  const id = `scue_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 5)}`;

  if (kind === "camera") {
    const nonWide = stage.cameras.find((cam) => cam.id !== "wide") ?? stage.cameras[0];
    return {
      id,
      time: rounded,
      kind: "camera",
      camera_id: nonWide?.id ?? "wide",
      camera_override: null,
      transition_sec: stage.default_transition_sec ?? 0.45,
      layer_id: null,
      media_item_id: null,
      patch: {},
      mood: null,
    };
  }

  if (kind === "media_switch") {
    const screen = stage.layers.find(
      (item): item is MediaScreenLayer => item.type === "media_screen",
    );
    return {
      id,
      time: rounded,
      kind: "media_switch",
      camera_id: null,
      camera_override: null,
      transition_sec: stage.default_transition_sec ?? 0.45,
      layer_id: screen?.id ?? null,
      media_item_id: screen?.items[0]?.id ?? null,
      patch: {},
      mood: null,
    };
  }

  if (kind === "lighting_mood") {
    return {
      id,
      time: rounded,
      kind: "lighting_mood",
      camera_id: null,
      camera_override: null,
      transition_sec: 0.45,
      layer_id: null,
      media_item_id: null,
      patch: {},
      mood: "warm",
    };
  }

  const targetLayer =
    stage.layers.find((item) => item.type === "prop" || item.type === "actor") ?? stage.layers[0];
  return {
    id,
    time: rounded,
    kind: "layer_patch",
    camera_id: null,
    camera_override: null,
    transition_sec: 0,
    layer_id: targetLayer?.id ?? null,
    media_item_id: null,
    patch: { visible: true },
    mood: null,
  };
}

export const StageCueTrackHeader: React.FC<{
  collapsed: boolean;
  cueCount: number;
  editsDisabled: boolean;
  onToggleCollapse: () => void;
  onInsertCue: (kind: StageCue["kind"]) => void;
}> = ({ collapsed, cueCount, editsDisabled, onToggleCollapse, onInsertCue }) => {
  const [menuOpen, setMenuOpen] = useState(false);

  return (
    <div
      className={`relative flex items-center justify-between border-t border-white/[0.05] px-2 ${
        collapsed ? "h-6" : "h-9"
      }`}
    >
      <button
        type="button"
        onClick={onToggleCollapse}
        className="flex min-w-0 items-center gap-0.5 text-left text-[11px] font-medium text-secondary hover:text-primary"
        title={collapsed ? "展开舞台编排轨" : "折叠舞台编排轨"}
      >
        {collapsed ? (
          <ChevronRight className="h-3 w-3 shrink-0 text-muted" strokeWidth={1.5} />
        ) : (
          <ChevronDown className="h-3 w-3 shrink-0 text-muted" strokeWidth={1.5} />
        )}
        <span className="truncate">舞台 S1</span>
      </button>

      <div className="flex shrink-0 items-center gap-1">
        {cueCount > 0 && (
          <span className="font-mono tabular-nums text-[9px] text-muted">{cueCount}</span>
        )}
        <button
          type="button"
          disabled={editsDisabled}
          onClick={() => setMenuOpen((v) => !v)}
          title="在播放头位置插入舞台编排事件"
          className="rounded-[3px] p-0.5 text-secondary hover:bg-[#303030] hover:text-primary disabled:opacity-35"
        >
          <Plus className="h-3 w-3" strokeWidth={1.6} />
        </button>
      </div>

      {menuOpen && (
        <div
          onPointerDown={(e) => e.stopPropagation()}
          className="absolute bottom-full left-1 z-40 mb-1 w-32 rounded-[4px] border border-[#3F3F3F] bg-[#212121] py-1 text-[11px] text-[#E4E4E4]"
        >
          {(["camera", "media_switch", "lighting_mood", "layer_patch"] as const).map((kind) => {
            const meta = CUE_KIND_META[kind];
            return (
              <button
                key={kind}
                type="button"
                onClick={() => {
                  onInsertCue(kind);
                  setMenuOpen(false);
                }}
                className="flex w-full items-center gap-1.5 px-2 py-1 text-left hover:bg-[#333333]"
              >
                <span
                  className="h-1.5 w-1.5 shrink-0 rounded-full"
                  style={{ backgroundColor: meta.dotColor }}
                />
                <span>{meta.label}</span>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
};

export const StageCueTrackLane: React.FC<{
  stage: StageConfig;
  collapsed: boolean;
  timelineZoom: number;
  timelineDuration: number;
  selectedCueId: string | null;
  editsDisabled: boolean;
  onSelectCue: (cueId: string | null) => void;
  onScrubStart: (e: React.PointerEvent<HTMLElement>) => void;
}> = ({
  stage,
  collapsed,
  timelineZoom,
  timelineDuration,
  selectedCueId,
  editsDisabled,
  onSelectCue,
  onScrubStart,
}) => {
  const upsertStageCue = useProjectStore((s) => s.upsertStageCue);
  const setCurrentTime = useProjectStore((s) => s.setCurrentTime);
  const commitHistoryCheckpoint = useProjectStore((s) => s.commitHistoryCheckpoint);

  const [draggingCueId, setDraggingCueId] = useState<string | null>(null);

  const beginCueDrag = (event: React.PointerEvent, cue: StageCue) => {
    if (event.button !== 0) return;
    event.stopPropagation();
    onSelectCue(cue.id);
    if (editsDisabled) return;

    const startX = event.clientX;
    const startTime = cue.time;
    let moved = false;

    const onMove = (moveEvent: PointerEvent) => {
      const dx = moveEvent.clientX - startX;
      if (!moved && Math.abs(dx) < 3) return;
      if (!moved) {
        commitHistoryCheckpoint();
        moved = true;
        setDraggingCueId(cue.id);
      }
      const nextTime = Math.max(
        0,
        Math.min(timelineDuration, Number((startTime + dx / Math.max(1, timelineZoom)).toFixed(2))),
      );
      upsertStageCue({ ...cue, time: nextTime }, { skipHistory: true });
      setCurrentTime(nextTime);
    };

    const onUp = () => {
      if (!moved) {
        setCurrentTime(cue.time);
      }
      setDraggingCueId(null);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };

    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
  };

  return (
    <div
      onPointerDown={(e) => {
        onSelectCue(null);
        onScrubStart(e);
      }}
      className={`relative z-10 border-t border-white/[0.05] bg-[#141414]/60 ${
        collapsed ? "h-6" : "h-9"
      }`}
    >
      {stage.cues.length === 0 && !collapsed && (
        <div className="pointer-events-none flex h-full items-center pl-2 text-[10px] text-[#585858]">
          点击左侧「舞台 S1 +」在播放头位置打点切机位、切大屏素材或切换灯光氛围
        </div>
      )}

      {stage.cues.map((cue) => {
        const meta = CUE_KIND_META[cue.kind];
        const leftPx = cue.time * timelineZoom;
        const isSelected = cue.id === selectedCueId;
        const isDragging = cue.id === draggingCueId;
        const desc = describeStageCue(cue, stage);

        if (collapsed) {
          return (
            <button
              key={cue.id}
              type="button"
              title={`${cue.time.toFixed(2)}s · ${meta.label}：${desc}`}
              onPointerDown={(e) => beginCueDrag(e, cue)}
              style={{
                left: `${leftPx}px`,
                backgroundColor: meta.dotColor,
              }}
              className={`absolute top-1/2 h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rotate-45 rounded-[1px] ${
                isSelected ? "ring-1 ring-[#E4E4E4]" : "opacity-85 hover:opacity-100"
              }`}
            />
          );
        }

        return (
          <div
            key={cue.id}
            role="button"
            tabIndex={0}
            title={`${cue.time.toFixed(2)}s · ${meta.label}：${desc}\n左右拖动调整触发时间，点击编辑详情`}
            onPointerDown={(e) => beginCueDrag(e, cue)}
            style={{ left: `${leftPx}px` }}
            className={`absolute top-1/2 flex h-6 -translate-y-1/2 touch-none items-center gap-1 rounded-[3px] border px-1.5 text-[10px] whitespace-nowrap transition-colors ${
              editsDisabled ? "cursor-default" : "cursor-grab active:cursor-grabbing"
            } ${
              isSelected || isDragging
                ? "z-20 border-[#A3A3A3] bg-[#303030] text-[#E4E4E4]"
                : "z-10 border-[#343434] bg-[#222222] text-[#BBBBBB] hover:border-[#4A4A4A] hover:bg-[#2A2A2A]"
            }`}
          >
            <span
              className="h-1.5 w-1.5 shrink-0 rounded-full"
              style={{ backgroundColor: meta.dotColor }}
            />
            <span className="max-w-[92px] truncate">{desc}</span>
            <span className="font-mono tabular-nums text-[9px] text-[#777777]">
              {cue.time.toFixed(1)}s
            </span>
          </div>
        );
      })}
    </div>
  );
};

export const StageCueInlineEditor: React.FC<{
  stage: StageConfig;
  cue: StageCue;
  timelineDuration: number;
  editsDisabled: boolean;
  onClose: () => void;
}> = ({ stage, cue, timelineDuration, editsDisabled, onClose }) => {
  const upsertStageCue = useProjectStore((s) => s.upsertStageCue);
  const deleteStageCue = useProjectStore((s) => s.deleteStageCue);

  const screenLayers = stage.layers.filter(
    (item): item is MediaScreenLayer => item.type === "media_screen",
  );
  const activeScreen =
    screenLayers.find((item) => item.id === cue.layer_id) ?? screenLayers[0] ?? null;

  const update = (patch: Partial<StageCue>) => {
    if (editsDisabled) return;
    upsertStageCue({ ...cue, ...patch });
  };

  return (
    <div className="flex h-8 shrink-0 items-center justify-between gap-2 border-t border-[#2E2E2E] bg-[#1C1C1C] px-2.5 text-[11px] text-[#E4E4E4]">
      <div className="flex min-w-0 items-center gap-2 overflow-x-auto">
        <span className="shrink-0 font-medium text-[#999999]">舞台节点</span>

        <select
          disabled={editsDisabled}
          value={cue.kind}
          onChange={(e) => {
            const nextKind = e.target.value as StageCue["kind"];
            const template = createStageCueAtTime(nextKind, cue.time, stage);
            upsertStageCue({ ...template, id: cue.id });
          }}
          className="h-6 rounded-[3px] border border-[#3F3F3F] bg-[#141414] px-1.5 text-[11px] outline-none"
        >
          <option value="camera">切机位</option>
          <option value="media_switch">大屏切图</option>
          <option value="lighting_mood">灯光氛围</option>
          <option value="layer_patch">图层显隐</option>
        </select>

        <label className="flex shrink-0 items-center gap-1 text-[#999999]">
          <span>时间</span>
          <input
            type="number"
            disabled={editsDisabled}
            min={0}
            max={timelineDuration}
            step={0.1}
            value={cue.time}
            onChange={(e) =>
              update({
                time: Math.max(0, Math.min(timelineDuration, Number(e.target.value) || 0)),
              })
            }
            className="h-6 w-16 rounded-[3px] border border-[#3F3F3F] bg-[#141414] px-1.5 font-mono tabular-nums text-[11px] text-[#E4E4E4] outline-none"
          />
          <span>s</span>
        </label>

        {cue.kind === "camera" && (
          <select
            disabled={editsDisabled}
            value={cue.camera_id ?? ""}
            onChange={(e) => update({ camera_id: e.target.value || null })}
            className="h-6 rounded-[3px] border border-[#3F3F3F] bg-[#141414] px-1.5 text-[11px] outline-none"
          >
            {stage.cameras.map((cam) => (
              <option key={cam.id} value={cam.id}>
                {cam.label} ({cam.zoom.toFixed(2)}x)
              </option>
            ))}
          </select>
        )}

        {cue.kind === "media_switch" && (
          <>
            <select
              disabled={editsDisabled}
              value={activeScreen?.id ?? ""}
              onChange={(e) => {
                const nextScreen = screenLayers.find((item) => item.id === e.target.value);
                update({
                  layer_id: nextScreen?.id ?? null,
                  media_item_id: nextScreen?.items[0]?.id ?? null,
                });
              }}
              className="h-6 rounded-[3px] border border-[#3F3F3F] bg-[#141414] px-1.5 text-[11px] outline-none"
            >
              {screenLayers.length === 0 ? (
                <option value="">无大屏图层</option>
              ) : (
                screenLayers.map((screen) => (
                  <option key={screen.id} value={screen.id}>
                    {screen.name}
                  </option>
                ))
              )}
            </select>
            <select
              disabled={editsDisabled || !activeScreen}
              value={cue.media_item_id ?? ""}
              onChange={(e) => update({ media_item_id: e.target.value || null })}
              className="h-6 rounded-[3px] border border-[#3F3F3F] bg-[#141414] px-1.5 text-[11px] outline-none"
            >
              {!activeScreen || activeScreen.items.length === 0 ? (
                <option value="">请先向大屏上传素材</option>
              ) : (
                activeScreen.items.map((item, idx) => (
                  <option key={item.id} value={item.id}>
                    {idx + 1}. {item.label}
                  </option>
                ))
              )}
            </select>
          </>
        )}

        {cue.kind === "lighting_mood" && (
          <select
            disabled={editsDisabled}
            value={cue.mood ?? "neutral"}
            onChange={(e) => update({ mood: e.target.value as NonNullable<StageCue["mood"]> })}
            className="h-6 rounded-[3px] border border-[#3F3F3F] bg-[#141414] px-1.5 text-[11px] outline-none"
          >
            {Object.entries(MOOD_LABELS).map(([val, label]) => (
              <option key={val} value={val}>
                {label}
              </option>
            ))}
          </select>
        )}

        {cue.kind === "layer_patch" && (
          <>
            <select
              disabled={editsDisabled}
              value={cue.layer_id ?? ""}
              onChange={(e) => update({ layer_id: e.target.value || null })}
              className="h-6 rounded-[3px] border border-[#3F3F3F] bg-[#141414] px-1.5 text-[11px] outline-none"
            >
              {stage.layers.map((layer) => (
                <option key={layer.id} value={layer.id}>
                  {layer.name}
                </option>
              ))}
            </select>
            <select
              disabled={editsDisabled}
              value={cue.patch?.visible === false ? "hide" : "show"}
              onChange={(e) =>
                update({ patch: { ...cue.patch, visible: e.target.value === "show" } })
              }
              className="h-6 rounded-[3px] border border-[#3F3F3F] bg-[#141414] px-1.5 text-[11px] outline-none"
            >
              <option value="show">显示图层</option>
              <option value="hide">隐藏图层</option>
            </select>
          </>
        )}

        {(cue.kind === "camera" || cue.kind === "media_switch") && (
          <label className="flex shrink-0 items-center gap-1 text-[#999999]">
            <span>过渡</span>
            <input
              type="number"
              disabled={editsDisabled}
              min={0}
              max={3}
              step={0.05}
              value={cue.transition_sec}
              onChange={(e) =>
                update({ transition_sec: Math.max(0, Math.min(3, Number(e.target.value) || 0)) })
              }
              className="h-6 w-14 rounded-[3px] border border-[#3F3F3F] bg-[#141414] px-1 font-mono tabular-nums text-[11px] text-[#E4E4E4] outline-none"
            />
            <span>s</span>
          </label>
        )}
      </div>

      <div className="flex shrink-0 items-center gap-1">
        <button
          type="button"
          disabled={editsDisabled}
          onClick={() => {
            deleteStageCue(cue.id);
            onClose();
          }}
          className="flex h-6 items-center gap-1 rounded-[3px] border border-[#3F3F3F] bg-[#262626] px-2 text-[10px] text-[#C95252] hover:bg-[#333333] disabled:opacity-40"
        >
          <Trash2 className="h-3 w-3" strokeWidth={1.5} />
          <span>删除</span>
        </button>
        <button
          type="button"
          onClick={onClose}
          title="关闭编辑条"
          className="rounded-[3px] p-1 text-[#888888] hover:bg-[#2E2E2E] hover:text-[#E4E4E4]"
        >
          <X className="h-3.5 w-3.5" strokeWidth={1.5} />
        </button>
      </div>
    </div>
  );
};
