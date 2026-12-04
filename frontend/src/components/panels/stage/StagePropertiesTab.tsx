import { ArrowDown, ArrowUp, RotateCcw, Trash2, Upload } from "lucide-react";
import type React from "react";
import { useRef, useState } from "react";
import { LIVE2D_MODELS } from "../../../lib/live2dModels";
import { uploadStageMedia } from "../../../services/avatarApi";
import { resolveLayerTransform } from "../../../stage/types";
import { useProjectStore } from "../../../store/useProjectStore";
import type {
  ActorLayer,
  BackdropLayer,
  BadgeHudConfig,
  HudLayer,
  LightingLayer,
  MediaScreenLayer,
  NameplateHudConfig,
  ProjectScript,
  PropLayer,
  ScreenMediaItem,
  StageAssetsResponse,
  StageConfig,
  StageLayer,
  SubtitleHudConfig,
  VisualizerHudConfig,
} from "../../../types/script";

interface StagePropertiesTabProps {
  stage: StageConfig;
  script: ProjectScript;
  assets: StageAssetsResponse;
  onRefreshAssets: () => Promise<void>;
}

const INPUT_CLS =
  "h-6 rounded-[3px] border border-[#3F3F3F] bg-[#161616] px-1.5 text-[11px] text-[#E4E4E4] outline-none focus:border-[#666666]";

function SliderRow({
  label,
  value,
  min,
  max,
  step,
  format,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  format?: (v: number) => string;
  onChange: (value: number) => void;
}) {
  return (
    <label className="flex items-center justify-between gap-2">
      <span className="shrink-0 text-[#999999]">{label}</span>
      <div className="flex items-center gap-1.5">
        <input
          type="range"
          min={min}
          max={max}
          step={step}
          value={value}
          onChange={(e) => onChange(Number(e.target.value))}
          className="w-24 accent-[#A3A3A3]"
        />
        <span className="w-11 text-right font-mono tabular-nums text-[10px] text-[#CCCCCC]">
          {format ? format(value) : value.toFixed(2)}
        </span>
      </div>
    </label>
  );
}

function ColorRow({
  label,
  value,
  onChange,
}: {
  label: string;
  value: string;
  onChange: (hex: string) => void;
}) {
  return (
    <label className="flex items-center justify-between gap-2">
      <span className="text-[#999999]">{label}</span>
      <div className="flex items-center gap-1.5">
        <input
          type="color"
          value={value.startsWith("#") && value.length === 7 ? value : "#141414"}
          onChange={(e) => onChange(e.target.value)}
          className="h-5 w-7 cursor-pointer rounded-[2px] border border-[#3F3F3F] bg-transparent p-0"
        />
        <input
          type="text"
          value={value}
          onChange={(e) => onChange(e.target.value)}
          className="h-6 w-20 rounded-[3px] border border-[#3F3F3F] bg-[#161616] px-1.5 font-mono text-[10px] text-[#E4E4E4] outline-none"
        />
      </div>
    </label>
  );
}

const DEFAULT_SUBTITLE: SubtitleHudConfig = {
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
};

const DEFAULT_NAMEPLATE: NameplateHudConfig = {
  enabled: true,
  style: "broadcast_bar",
  placement: "auto_actor",
  x: 0.08,
  y: 0.82,
  font_size: 24,
};

const DEFAULT_VISUALIZER: VisualizerHudConfig = {
  enabled: false,
  style: "bars",
  x: 0.5,
  y: 0.96,
  width: 0.36,
  height: 0.05,
  color_mode: "speaker",
  custom_color: "#E4E4E4",
  opacity: 0.8,
};

const DEFAULT_BADGE: BadgeHudConfig = {
  show_ai_compliance: true,
  ai_badge_position: "top_right",
  logo_url: null,
  logo_x: 0.07,
  logo_y: 0.08,
  logo_scale: 0.12,
};

export const StagePropertiesTab: React.FC<StagePropertiesTabProps> = ({
  stage,
  script,
  assets,
  onRefreshAssets,
}) => {
  const selectedLayerId = useProjectStore((s) => s.selectedStageLayerId);
  const selectStageLayer = useProjectStore((s) => s.selectStageLayer);
  const updateStageLayer = useProjectStore((s) => s.updateStageLayer);
  const updateCharacter = useProjectStore((s) => s.updateCharacter);

  const [uploadingScreen, setUploadingScreen] = useState(false);
  const screenUploadRef = useRef<HTMLInputElement | null>(null);

  const selectedLayer: StageLayer | null =
    stage.layers.find((item) => item.id === selectedLayerId) ?? null;

  if (!selectedLayer) {
    return (
      <div className="flex h-full flex-col justify-between px-3 py-4 text-[11px] text-[#999999]">
        <div className="space-y-3">
          <div className="text-[12px] font-medium text-[#E4E4E4]">未选中图层</div>
          <p className="leading-relaxed text-[#888888]">
            在中央舞台画布点击演员、大屏或道具，或在「图层」页签中选择任意图层（含背景、灯光、字幕
            HUD）即可在此精确调节。
          </p>
          <div className="space-y-1 border-t border-[#2E2E2E] pt-2.5">
            <div className="text-[10px] uppercase text-[#777777]">快速定位</div>
            {stage.layers.map((layer) => (
              <button
                key={layer.id}
                type="button"
                onClick={() => selectStageLayer(layer.id)}
                className="flex w-full items-center justify-between rounded-[3px] border border-[#2A2A2A] bg-[#1A1A1A] px-2 py-1 text-left text-[#CCCCCC] hover:bg-[#2A2A2A]"
              >
                <span className="truncate">{layer.name}</span>
                <span className="font-mono text-[10px] text-[#777777]">{layer.type}</span>
              </button>
            ))}
          </div>
        </div>
      </div>
    );
  }

  const transform = resolveLayerTransform(selectedLayer.transform);
  const patchTransform = (patch: Partial<typeof transform>, mergeSuffix = "transform") => {
    updateStageLayer(
      selectedLayer.id,
      { transform: { ...transform, ...patch } },
      { mergeKey: `stage-tr:${selectedLayer.id}:${mergeSuffix}` },
    );
  };

  const renderTransformSection = () => (
    <section className="space-y-1.5 border-b border-[#2E2E2E] pb-3">
      <div className="flex items-center justify-between">
        <span className="text-[11px] font-medium uppercase tracking-wide text-[#999999]">
          空间变换
        </span>
        <button
          type="button"
          title="重置位置、缩放与旋转"
          onClick={() =>
            patchTransform({ x: 0.5, y: 0.5, scale: 1, rotation: 0, flip_x: false, opacity: 1 })
          }
          className="flex items-center gap-1 rounded-[2px] px-1.5 py-0.5 text-[10px] text-[#888888] hover:bg-[#2C2C2C] hover:text-[#E4E4E4]"
        >
          <RotateCcw className="h-3 w-3" strokeWidth={1.5} />
          <span>重置</span>
        </button>
      </div>

      {selectedLayer.type !== "hud" && (
        <>
          <SliderRow
            label="水平 X"
            value={transform.x}
            min={-0.3}
            max={1.3}
            step={0.005}
            onChange={(x) => patchTransform({ x }, "x")}
          />
          <SliderRow
            label="垂直 Y"
            value={transform.y}
            min={-0.3}
            max={1.3}
            step={0.005}
            onChange={(y) => patchTransform({ y }, "y")}
          />
          <SliderRow
            label="缩放"
            value={transform.scale}
            min={0.15}
            max={3.0}
            step={0.01}
            format={(v) => `${Math.round(v * 100)}%`}
            onChange={(scale) => patchTransform({ scale }, "scale")}
          />
          {(selectedLayer.type === "media_screen" || selectedLayer.type === "prop") && (
            <>
              <SliderRow
                label="相对宽"
                value={transform.width ?? (selectedLayer.type === "media_screen" ? 0.64 : 0.25)}
                min={0.05}
                max={1.2}
                step={0.01}
                format={(v) => `${Math.round(v * 100)}%`}
                onChange={(width) => patchTransform({ width }, "width")}
              />
              <SliderRow
                label="相对高"
                value={transform.height ?? (selectedLayer.type === "media_screen" ? 0.64 : 0.25)}
                min={0.05}
                max={1.2}
                step={0.01}
                format={(v) => `${Math.round(v * 100)}%`}
                onChange={(height) => patchTransform({ height }, "height")}
              />
            </>
          )}
          <SliderRow
            label="旋转"
            value={transform.rotation}
            min={-180}
            max={180}
            step={1}
            format={(v) => `${Math.round(v)}°`}
            onChange={(rotation) => patchTransform({ rotation }, "rot")}
          />
          <SliderRow
            label="2.5D 视差"
            value={transform.parallax}
            min={0}
            max={1}
            step={0.02}
            onChange={(parallax) => patchTransform({ parallax }, "parallax")}
          />
        </>
      )}

      <SliderRow
        label="不透明度"
        value={transform.opacity}
        min={0}
        max={1}
        step={0.02}
        format={(v) => `${Math.round(v * 100)}%`}
        onChange={(opacity) => patchTransform({ opacity }, "opacity")}
      />

      {selectedLayer.type !== "hud" && selectedLayer.type !== "lighting" && (
        <label className="flex items-center justify-between pt-0.5">
          <span className="text-[#999999]">水平镜像翻转</span>
          <input
            type="checkbox"
            checked={transform.flip_x}
            onChange={(e) => patchTransform({ flip_x: e.target.checked }, "flip")}
            className="accent-[#A3A3A3]"
          />
        </label>
      )}
    </section>
  );

  const renderBackdropInspector = (layer: BackdropLayer) => {
    const mediaCandidates = assets.media.filter(
      (item) => item.category === "backdrop" || item.category === "screen",
    );
    return (
      <section className="space-y-2 py-3">
        <div className="text-[11px] font-medium uppercase tracking-wide text-[#999999]">
          背景样式
        </div>
        <label className="flex items-center justify-between gap-2">
          <span className="text-[#999999]">背景类型</span>
          <select
            value={layer.kind}
            onChange={(e) =>
              updateStageLayer(layer.id, { kind: e.target.value as BackdropLayer["kind"] })
            }
            className={`${INPUT_CLS} w-36`}
          >
            <option value="gradient">双色渐变</option>
            <option value="color">纯色</option>
            <option value="chroma_key">标准绿幕 (#00B140)</option>
            <option value="image">自定义图片</option>
            <option value="video">循环视频</option>
            <option value="source_video">原视频同步</option>
          </select>
        </label>

        {(layer.kind === "color" || layer.kind === "gradient" || layer.kind === "chroma_key") && (
          <ColorRow
            label={layer.kind === "gradient" ? "起始颜色" : "背景颜色"}
            value={layer.color}
            onChange={(color) => updateStageLayer(layer.id, { color })}
          />
        )}

        {layer.kind === "gradient" && (
          <>
            <ColorRow
              label="结束颜色"
              value={layer.gradient_end}
              onChange={(gradient_end) => updateStageLayer(layer.id, { gradient_end })}
            />
            <SliderRow
              label="渐变角度"
              value={layer.gradient_angle}
              min={0}
              max={360}
              step={5}
              format={(v) => `${Math.round(v)}°`}
              onChange={(gradient_angle) => updateStageLayer(layer.id, { gradient_angle })}
            />
          </>
        )}

        {(layer.kind === "image" || layer.kind === "video") && (
          <>
            <label className="flex items-center justify-between gap-2">
              <span className="text-[#999999]">选择已传素材</span>
              <select
                value={layer.asset_url ?? ""}
                onChange={(e) => updateStageLayer(layer.id, { asset_url: e.target.value || null })}
                className={`${INPUT_CLS} w-36`}
              >
                <option value="">自定义 URL</option>
                {mediaCandidates.map((item) => (
                  <option key={item.id} value={item.url}>
                    {item.label}
                  </option>
                ))}
              </select>
            </label>
            <input
              type="text"
              value={layer.asset_url ?? ""}
              onChange={(e) => updateStageLayer(layer.id, { asset_url: e.target.value || null })}
              placeholder="/assets/stage_assets/media/..."
              className={`${INPUT_CLS} w-full font-mono text-[10px]`}
            />
          </>
        )}

        <label className="flex items-center justify-between gap-2">
          <span className="text-[#999999]">填充方式</span>
          <select
            value={layer.fit}
            onChange={(e) =>
              updateStageLayer(layer.id, { fit: e.target.value as BackdropLayer["fit"] })
            }
            className={`${INPUT_CLS} w-36`}
          >
            <option value="cover">铺满裁切 (Cover)</option>
            <option value="contain">完整适应 (Contain)</option>
            <option value="stretch">拉伸填充 (Stretch)</option>
          </select>
        </label>

        <SliderRow
          label="模糊强度"
          value={layer.blur}
          min={0}
          max={40}
          step={0.5}
          format={(v) => `${v.toFixed(1)}px`}
          onChange={(blur) => updateStageLayer(layer.id, { blur })}
        />
        <SliderRow
          label="亮度"
          value={layer.brightness}
          min={0.2}
          max={1.8}
          step={0.02}
          onChange={(brightness) => updateStageLayer(layer.id, { brightness })}
        />
        <SliderRow
          label="对比度"
          value={layer.contrast}
          min={0.4}
          max={1.8}
          step={0.02}
          onChange={(contrast) => updateStageLayer(layer.id, { contrast })}
        />
        <SliderRow
          label="饱和度"
          value={layer.saturate}
          min={0}
          max={2}
          step={0.05}
          onChange={(saturate) => updateStageLayer(layer.id, { saturate })}
        />
        <SliderRow
          label="四周暗角"
          value={layer.vignette}
          min={0}
          max={1}
          step={0.02}
          format={(v) => `${Math.round(v * 100)}%`}
          onChange={(vignette) => updateStageLayer(layer.id, { vignette })}
        />
      </section>
    );
  };

  const renderActorInspector = (layer: ActorLayer) => {
    const char = script.characters[layer.speaker];
    const avatar = layer.avatar_override ?? char?.avatar ?? null;
    const avatarMode =
      avatar?.type === "sprite_2d" && avatar.sprite_pack
        ? "sprite_2d"
        : avatar?.type === "live2d" && avatar.model_url
          ? "live2d"
          : "fallback";
    const live2dList =
      assets.live2d.length > 0
        ? assets.live2d.map((m) => ({ label: m.label, url: m.url }))
        : LIVE2D_MODELS.map((m) => ({ label: m.label, url: m.url }));

    const commitAvatar = (nextAvatar: ActorLayer["avatar_override"]) => {
      if (char) {
        updateCharacter(layer.speaker, { avatar: nextAvatar });
        if (layer.avatar_override) {
          updateStageLayer(layer.id, { avatar_override: null });
        }
      } else {
        updateStageLayer(layer.id, { avatar_override: nextAvatar });
      }
    };

    return (
      <section className="space-y-2 py-3">
        <div className="text-[11px] font-medium uppercase tracking-wide text-[#999999]">
          演员绑定与形象
        </div>
        <label className="flex items-center justify-between gap-2">
          <span className="text-[#999999]">绑定剧本角色</span>
          <select
            value={layer.speaker}
            onChange={(e) => {
              const nextSpeaker = e.target.value;
              const name = script.characters[nextSpeaker]?.display_name ?? nextSpeaker;
              updateStageLayer(layer.id, { speaker: nextSpeaker, name });
            }}
            className={`${INPUT_CLS} w-36`}
          >
            {Object.entries(script.characters).map(([key, cfg]) => (
              <option key={key} value={key}>
                {cfg.display_name} ({key})
              </option>
            ))}
            {!script.characters[layer.speaker] && (
              <option value={layer.speaker}>{layer.speaker}</option>
            )}
          </select>
        </label>

        <label className="flex items-center justify-between gap-2">
          <span className="text-[#999999]">形象渲染引擎</span>
          <select
            value={avatarMode}
            onChange={(e) => {
              const nextMode = e.target.value;
              if (nextMode === "fallback") {
                commitAvatar(null);
              } else if (nextMode === "live2d") {
                commitAvatar({
                  type: "live2d",
                  model_url: avatar?.model_url || live2dList[0]?.url || "",
                  sprite_pack: avatar?.sprite_pack ?? null,
                  expression_overrides: avatar?.expression_overrides ?? {},
                  motion_overrides: avatar?.motion_overrides ?? {},
                });
              } else if (nextMode === "sprite_2d") {
                const defaultPack = avatar?.sprite_pack ?? assets.sprites[0]?.sprite_pack ?? null;
                commitAvatar({
                  type: "sprite_2d",
                  model_url: assets.sprites[0]?.preview_url ?? "",
                  sprite_pack: defaultPack,
                  expression_overrides: {},
                  motion_overrides: {},
                });
              }
            }}
            className={`${INPUT_CLS} w-36`}
          >
            <option value="live2d">Live2D 模型</option>
            <option value="sprite_2d">2D 立绘 / PNGTuber</option>
            <option value="fallback">轻量占位形象</option>
          </select>
        </label>

        {avatarMode === "live2d" && (
          <label className="flex items-center justify-between gap-2">
            <span className="text-[#999999]">Live2D 资产</span>
            <select
              value={avatar?.model_url ?? ""}
              onChange={(e) =>
                commitAvatar({
                  type: "live2d",
                  model_url: e.target.value,
                  sprite_pack: avatar?.sprite_pack ?? null,
                  expression_overrides: avatar?.expression_overrides ?? {},
                  motion_overrides: avatar?.motion_overrides ?? {},
                })
              }
              className={`${INPUT_CLS} w-36`}
            >
              <option value="">选择 Live2D 模型</option>
              {live2dList.map((item) => (
                <option key={item.url} value={item.url}>
                  {item.label}
                </option>
              ))}
              {avatar?.model_url && !live2dList.some((m) => m.url === avatar.model_url) && (
                <option value={avatar.model_url}>自定义路径</option>
              )}
            </select>
          </label>
        )}

        {avatarMode === "sprite_2d" && (
          <>
            <label className="flex items-center justify-between gap-2">
              <span className="text-[#999999]">2D 立绘包</span>
              <select
                value={avatar?.sprite_pack?.pack_id ?? ""}
                onChange={(e) => {
                  const chosen = assets.sprites.find((item) => item.id === e.target.value);
                  if (!chosen) return;
                  commitAvatar({
                    type: "sprite_2d",
                    model_url: chosen.preview_url,
                    sprite_pack: chosen.sprite_pack,
                    expression_overrides: {},
                    motion_overrides: {},
                  });
                }}
                className={`${INPUT_CLS} w-36`}
              >
                <option value="">请先在资产库上传立绘</option>
                {assets.sprites.map((pack) => (
                  <option key={pack.id} value={pack.id}>
                    {pack.label}
                  </option>
                ))}
              </select>
            </label>
            {avatar?.sprite_pack && (
              <>
                <SliderRow
                  label="说话弹跳"
                  value={avatar.sprite_pack.talk_bounce}
                  min={0}
                  max={0.08}
                  step={0.002}
                  format={(v) => `${(v * 100).toFixed(1)}%`}
                  onChange={(talk_bounce) =>
                    commitAvatar({
                      ...avatar,
                      sprite_pack: { ...avatar.sprite_pack!, talk_bounce },
                    })
                  }
                />
                <SliderRow
                  label="张嘴阈值"
                  value={avatar.sprite_pack.mouth_threshold}
                  min={0.02}
                  max={0.5}
                  step={0.01}
                  onChange={(mouth_threshold) =>
                    commitAvatar({
                      ...avatar,
                      sprite_pack: { ...avatar.sprite_pack!, mouth_threshold },
                    })
                  }
                />
              </>
            )}
          </>
        )}

        <div className="space-y-1.5 border-t border-[#2A2A2A] pt-2">
          <SliderRow
            label="说话放大"
            value={layer.speaking_scale_boost}
            min={1.0}
            max={1.25}
            step={0.01}
            format={(v) => `${Math.round(v * 100)}%`}
            onChange={(speaking_scale_boost) =>
              updateStageLayer(layer.id, { speaking_scale_boost })
            }
          />
          <SliderRow
            label="倾听压暗"
            value={layer.idle_dim}
            min={0.25}
            max={1.0}
            step={0.02}
            format={(v) => `${Math.round(v * 100)}%`}
            onChange={(idle_dim) => updateStageLayer(layer.id, { idle_dim })}
          />
          <label className="flex items-center justify-between gap-2">
            <span className="text-[#999999]">出场模式</span>
            <select
              value={layer.enter_mode}
              onChange={(e) =>
                updateStageLayer(layer.id, {
                  enter_mode: e.target.value as ActorLayer["enter_mode"],
                })
              }
              className={`${INPUT_CLS} w-36`}
            >
              <option value="always_on">全程常驻</option>
              <option value="on_speak">仅说话时显示</option>
              <option value="cue_controlled">由时间轴控制</option>
            </select>
          </label>
          <label className="flex items-center justify-between">
            <span className="text-[#999999]">待机呼吸微动</span>
            <input
              type="checkbox"
              checked={layer.idle_breath}
              onChange={(e) => updateStageLayer(layer.id, { idle_breath: e.target.checked })}
              className="accent-[#A3A3A3]"
            />
          </label>
          <label className="flex items-center justify-between">
            <span className="text-[#999999]">地面软阴影</span>
            <input
              type="checkbox"
              checked={layer.show_shadow}
              onChange={(e) => updateStageLayer(layer.id, { show_shadow: e.target.checked })}
              className="accent-[#A3A3A3]"
            />
          </label>
        </div>
      </section>
    );
  };

  const renderMediaScreenInspector = (layer: MediaScreenLayer) => {
    const handleDirectScreenUpload = async (event: React.ChangeEvent<HTMLInputElement>) => {
      const files = event.target.files ? Array.from(event.target.files) : [];
      event.target.value = "";
      if (!files.length) return;
      setUploadingScreen(true);
      try {
        const added: ScreenMediaItem[] = [];
        for (const file of files) {
          const uploaded = await uploadStageMedia({
            file,
            scope: "project",
            category: "screen",
            projectId: script.project_id,
          });
          added.push({
            id: uploaded.id,
            label: uploaded.label,
            asset_url: uploaded.url,
            kind: uploaded.kind === "video" ? "video" : "image",
            notes: "",
          });
        }
        const nextItems = [...layer.items, ...added];
        updateStageLayer(layer.id, {
          source_mode: "media_list",
          items: nextItems,
          active_item_id: added[0]?.id ?? layer.active_item_id,
        });
        await onRefreshAssets();
      } finally {
        setUploadingScreen(false);
      }
    };

    const moveItem = (idx: number, delta: -1 | 1) => {
      const target = idx + delta;
      if (target < 0 || target >= layer.items.length) return;
      const next = [...layer.items];
      const [item] = next.splice(idx, 1);
      next.splice(target, 0, item);
      updateStageLayer(layer.id, { items: next });
    };

    return (
      <section className="space-y-2 py-3">
        <div className="text-[11px] font-medium uppercase tracking-wide text-[#999999]">
          演播大屏内容
        </div>
        <label className="flex items-center justify-between gap-2">
          <span className="text-[#999999]">画面来源</span>
          <select
            value={layer.source_mode}
            onChange={(e) =>
              updateStageLayer(layer.id, {
                source_mode: e.target.value as MediaScreenLayer["source_mode"],
              })
            }
            className={`${INPUT_CLS} w-36`}
          >
            <option value="source_video">原视频同步播放</option>
            <option value="media_list">图片/短视频列表</option>
          </select>
        </label>

        {layer.source_mode === "media_list" && (
          <div className="space-y-1.5 rounded-[3px] border border-[#2C2C2C] bg-[#181818] p-2">
            <div className="flex items-center justify-between">
              <span className="text-[10px] text-[#999999]">素材列表 ({layer.items.length})</span>
              <button
                type="button"
                disabled={uploadingScreen}
                onClick={() => screenUploadRef.current?.click()}
                className="flex h-5 items-center gap-1 rounded-[2px] border border-[#3F3F3F] bg-[#2A2A2A] px-1.5 text-[10px] hover:bg-[#353535]"
              >
                <Upload className="h-2.5 w-2.5" strokeWidth={1.5} />
                <span>{uploadingScreen ? "上传中…" : "批量添加图/视频"}</span>
              </button>
              <input
                ref={screenUploadRef}
                type="file"
                multiple
                accept="image/png,image/jpeg,image/webp,image/gif,video/mp4,video/webm,video/quicktime"
                onChange={(e) => void handleDirectScreenUpload(e)}
                className="hidden"
              />
            </div>

            {layer.items.length === 0 ? (
              <div className="py-3 text-center text-[10px] text-[#666666]">
                暂无大屏素材，点击右上角上传图片或短视频（PPT 可导出 PNG 后批量拖入）。
              </div>
            ) : (
              <div className="space-y-1">
                {layer.items.map((item, idx) => {
                  const active = item.id === (layer.active_item_id ?? layer.items[0]?.id);
                  return (
                    <div
                      key={item.id}
                      className={`space-y-1 rounded-[3px] border p-1.5 ${
                        active ? "border-[#525252] bg-[#282828]" : "border-[#2A2A2A] bg-[#151515]"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-1">
                        <button
                          type="button"
                          onClick={() => updateStageLayer(layer.id, { active_item_id: item.id })}
                          className="min-w-0 flex-1 truncate text-left text-[11px] font-medium"
                        >
                          {idx + 1}. {item.label}
                        </button>
                        <div className="flex items-center gap-0.5">
                          <button
                            type="button"
                            disabled={idx === 0}
                            onClick={() => moveItem(idx, -1)}
                            className="p-0.5 text-[#888888] hover:text-[#E4E4E4] disabled:opacity-25"
                          >
                            <ArrowUp className="h-3 w-3" strokeWidth={1.5} />
                          </button>
                          <button
                            type="button"
                            disabled={idx === layer.items.length - 1}
                            onClick={() => moveItem(idx, 1)}
                            className="p-0.5 text-[#888888] hover:text-[#E4E4E4] disabled:opacity-25"
                          >
                            <ArrowDown className="h-3 w-3" strokeWidth={1.5} />
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              const next = layer.items.filter((x) => x.id !== item.id);
                              updateStageLayer(layer.id, {
                                items: next,
                                active_item_id:
                                  layer.active_item_id === item.id
                                    ? (next[0]?.id ?? null)
                                    : layer.active_item_id,
                              });
                            }}
                            className="p-0.5 text-[#888888] hover:text-[#C95252]"
                          >
                            <Trash2 className="h-3 w-3" strokeWidth={1.5} />
                          </button>
                        </div>
                      </div>
                      <input
                        type="text"
                        value={item.notes}
                        onChange={(e) => {
                          const notes = e.target.value;
                          updateStageLayer(
                            layer.id,
                            {
                              items: layer.items.map((x) =>
                                x.id === item.id ? { ...x, notes } : x,
                              ),
                            },
                            { mergeKey: `screen-note:${item.id}` },
                          );
                        }}
                        placeholder="内容备注（供 AI 导演自动匹配切图时机）"
                        className="h-5 w-full rounded-[2px] border border-[#303030] bg-[#121212] px-1.5 text-[10px] text-[#CCCCCC] outline-none placeholder:text-[#555555]"
                      />
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}

        <div className="space-y-1.5 border-t border-[#2A2A2A] pt-2">
          <label className="flex items-center justify-between gap-2">
            <span className="text-[#999999]">画框样式</span>
            <select
              value={layer.frame_style}
              onChange={(e) =>
                updateStageLayer(layer.id, {
                  frame_style: e.target.value as MediaScreenLayer["frame_style"],
                })
              }
              className={`${INPUT_CLS} w-36`}
            >
              <option value="monitor">演播显示器</option>
              <option value="card">极简卡片</option>
              <option value="cinema">影院双线框</option>
              <option value="none">无边框</option>
            </select>
          </label>
          <label className="flex items-center justify-between gap-2">
            <span className="text-[#999999]">内容适配</span>
            <select
              value={layer.fit}
              onChange={(e) =>
                updateStageLayer(layer.id, { fit: e.target.value as MediaScreenLayer["fit"] })
              }
              className={`${INPUT_CLS} w-36`}
            >
              <option value="contain">完整显示 (Contain)</option>
              <option value="cover">铺满裁切 (Cover)</option>
            </select>
          </label>
          <label className="flex items-center justify-between gap-2">
            <span className="text-[#999999]">切页转场</span>
            <select
              value={layer.transition}
              onChange={(e) =>
                updateStageLayer(layer.id, {
                  transition: e.target.value as MediaScreenLayer["transition"],
                })
              }
              className={`${INPUT_CLS} w-36`}
            >
              <option value="fade">淡入淡出</option>
              <option value="slide_left">左滑切入</option>
              <option value="cut">硬切</option>
            </select>
          </label>
          <SliderRow
            label="圆角半径"
            value={layer.border_radius}
            min={0}
            max={48}
            step={1}
            format={(v) => `${Math.round(v)}px`}
            onChange={(border_radius) => updateStageLayer(layer.id, { border_radius })}
          />
          <SliderRow
            label="边框粗细"
            value={layer.border_width}
            min={0}
            max={10}
            step={0.5}
            format={(v) => `${v.toFixed(1)}px`}
            onChange={(border_width) => updateStageLayer(layer.id, { border_width })}
          />
          <ColorRow
            label="边框颜色"
            value={layer.border_color}
            onChange={(border_color) => updateStageLayer(layer.id, { border_color })}
          />
          <label className="flex items-center justify-between">
            <span className="text-[#999999]">大屏投影</span>
            <input
              type="checkbox"
              checked={layer.shadow}
              onChange={(e) => updateStageLayer(layer.id, { shadow: e.target.checked })}
              className="accent-[#A3A3A3]"
            />
          </label>
        </div>
      </section>
    );
  };

  const renderPropInspector = (layer: PropLayer) => {
    const allProps = [
      ...assets.builtin_props,
      ...assets.media.filter((item) => item.category === "prop" || item.category === "logo"),
    ];
    return (
      <section className="space-y-2 py-3">
        <div className="text-[11px] font-medium uppercase tracking-wide text-[#999999]">
          道具素材与动效
        </div>
        <label className="flex items-center justify-between gap-2">
          <span className="text-[#999999]">选择道具</span>
          <select
            value={layer.asset_url}
            onChange={(e) => {
              const hit = allProps.find((p) => p.url === e.target.value);
              updateStageLayer(layer.id, {
                asset_url: e.target.value,
                kind: hit?.kind ?? layer.kind,
                name: hit?.label ?? layer.name,
              });
            }}
            className={`${INPUT_CLS} w-36`}
          >
            {allProps.map((item) => (
              <option key={item.id} value={item.url}>
                {item.label}
              </option>
            ))}
            {!allProps.some((p) => p.url === layer.asset_url) && (
              <option value={layer.asset_url}>自定义素材</option>
            )}
          </select>
        </label>
        <label className="flex items-center justify-between gap-2">
          <span className="text-[#999999]">缩放模式</span>
          <select
            value={layer.fit}
            onChange={(e) =>
              updateStageLayer(layer.id, { fit: e.target.value as PropLayer["fit"] })
            }
            className={`${INPUT_CLS} w-36`}
          >
            <option value="contain">保持比例</option>
            <option value="cover">裁切铺满</option>
          </select>
        </label>
        <label className="flex items-center justify-between gap-2">
          <span className="text-[#999999]">待机微动画</span>
          <select
            value={layer.idle_motion}
            onChange={(e) =>
              updateStageLayer(layer.id, {
                idle_motion: e.target.value as PropLayer["idle_motion"],
              })
            }
            className={`${INPUT_CLS} w-36`}
          >
            <option value="none">静止</option>
            <option value="float">缓慢悬浮</option>
            <option value="pulse">柔和呼吸</option>
          </select>
        </label>
      </section>
    );
  };

  const renderLightingInspector = (layer: LightingLayer) => (
    <section className="space-y-2 py-3">
      <div className="text-[11px] font-medium uppercase tracking-wide text-[#999999]">
        聚光与氛围粒子
      </div>
      <label className="flex items-center justify-between">
        <span className="text-[#999999]">开启演播聚光灯</span>
        <input
          type="checkbox"
          checked={layer.spotlight_enabled}
          onChange={(e) => updateStageLayer(layer.id, { spotlight_enabled: e.target.checked })}
          className="accent-[#A3A3A3]"
        />
      </label>
      {layer.spotlight_enabled && (
        <>
          <label className="flex items-center justify-between">
            <span className="text-[#999999]">聚光自动追焦说话人</span>
            <input
              type="checkbox"
              checked={layer.spotlight_follow_speaker}
              onChange={(e) =>
                updateStageLayer(layer.id, { spotlight_follow_speaker: e.target.checked })
              }
              className="accent-[#A3A3A3]"
            />
          </label>
          <ColorRow
            label="聚光颜色"
            value={layer.spotlight_color}
            onChange={(spotlight_color) => updateStageLayer(layer.id, { spotlight_color })}
          />
          <SliderRow
            label="聚光强度"
            value={layer.spotlight_intensity}
            min={0}
            max={1}
            step={0.02}
            onChange={(spotlight_intensity) => updateStageLayer(layer.id, { spotlight_intensity })}
          />
          <SliderRow
            label="聚光半径"
            value={layer.spotlight_radius}
            min={0.15}
            max={1.2}
            step={0.02}
            onChange={(spotlight_radius) => updateStageLayer(layer.id, { spotlight_radius })}
          />
        </>
      )}

      <div className="space-y-1.5 border-t border-[#2A2A2A] pt-2">
        <ColorRow
          label="环境染色"
          value={layer.ambient_tint}
          onChange={(ambient_tint) => updateStageLayer(layer.id, { ambient_tint })}
        />
        <SliderRow
          label="染色强度"
          value={layer.ambient_strength}
          min={0}
          max={0.5}
          step={0.01}
          onChange={(ambient_strength) => updateStageLayer(layer.id, { ambient_strength })}
        />
        <label className="flex items-center justify-between">
          <span className="text-[#999999]">跟随台词情绪微调色温</span>
          <input
            type="checkbox"
            checked={layer.follow_emotion}
            onChange={(e) => updateStageLayer(layer.id, { follow_emotion: e.target.checked })}
            className="accent-[#A3A3A3]"
          />
        </label>
      </div>

      <div className="space-y-1.5 border-t border-[#2A2A2A] pt-2">
        <label className="flex items-center justify-between gap-2">
          <span className="text-[#999999]">氛围粒子</span>
          <select
            value={layer.particles}
            onChange={(e) =>
              updateStageLayer(layer.id, {
                particles: e.target.value as LightingLayer["particles"],
              })
            }
            className={`${INPUT_CLS} w-36`}
          >
            <option value="none">关闭</option>
            <option value="dust">演播微尘</option>
            <option value="bokeh">柔焦光斑</option>
            <option value="stars">微闪星点</option>
          </select>
        </label>
        {layer.particles !== "none" && (
          <SliderRow
            label="粒子密度"
            value={layer.particle_density}
            min={0.05}
            max={1}
            step={0.05}
            onChange={(particle_density) => updateStageLayer(layer.id, { particle_density })}
          />
        )}
      </div>
    </section>
  );

  const renderHudInspector = (layer: HudLayer) => {
    const sub = layer.subtitle ?? DEFAULT_SUBTITLE;
    const plate = layer.nameplate ?? DEFAULT_NAMEPLATE;
    const vis = layer.visualizer ?? DEFAULT_VISUALIZER;
    const badge = layer.badge ?? DEFAULT_BADGE;

    const patchSub = (patch: Partial<SubtitleHudConfig>) =>
      updateStageLayer(
        layer.id,
        { subtitle: { ...sub, ...patch } },
        { mergeKey: `hud-sub:${layer.id}:${Object.keys(patch).join(",")}` },
      );
    const patchPlate = (patch: Partial<NameplateHudConfig>) =>
      updateStageLayer(
        layer.id,
        { nameplate: { ...plate, ...patch } },
        { mergeKey: `hud-plate:${layer.id}` },
      );
    const patchVis = (patch: Partial<VisualizerHudConfig>) =>
      updateStageLayer(
        layer.id,
        { visualizer: { ...vis, ...patch } },
        { mergeKey: `hud-vis:${layer.id}` },
      );
    const patchBadge = (patch: Partial<BadgeHudConfig>) =>
      updateStageLayer(
        layer.id,
        { badge: { ...badge, ...patch } },
        { mergeKey: `hud-badge:${layer.id}` },
      );

    const logoCandidates = assets.media.filter((item) => item.kind === "image");

    return (
      <div className="space-y-3 py-3">
        {/* 1. 字幕样式工坊 */}
        <section className="space-y-1.5 border-b border-[#2E2E2E] pb-3">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-medium uppercase tracking-wide text-[#999999]">
              Canvas 字幕工坊
            </span>
            <input
              type="checkbox"
              checked={sub.enabled}
              onChange={(e) => patchSub({ enabled: e.target.checked })}
              className="accent-[#A3A3A3]"
            />
          </div>
          {sub.enabled && (
            <>
              <label className="flex items-center justify-between gap-2">
                <span className="text-[#999999]">字幕模式</span>
                <select
                  value={sub.mode}
                  onChange={(e) => patchSub({ mode: e.target.value as SubtitleHudConfig["mode"] })}
                  className={`${INPUT_CLS} w-36`}
                >
                  <option value="target">仅译文 / 台词</option>
                  <option value="bilingual">双语对照</option>
                  <option value="source">仅原文</option>
                </select>
              </label>
              <label className="flex items-center justify-between gap-2">
                <span className="text-[#999999]">对齐方式</span>
                <select
                  value={sub.align}
                  onChange={(e) =>
                    patchSub({ align: e.target.value as SubtitleHudConfig["align"] })
                  }
                  className={`${INPUT_CLS} w-36`}
                >
                  <option value="center">居中对齐</option>
                  <option value="left">左对齐</option>
                  <option value="right">右对齐</option>
                </select>
              </label>
              <SliderRow
                label="垂直位置 Y"
                value={sub.y}
                min={0.1}
                max={0.96}
                step={0.01}
                onChange={(y) => patchSub({ y })}
              />
              <SliderRow
                label="最大宽度"
                value={sub.max_width}
                min={0.3}
                max={0.96}
                step={0.02}
                format={(v) => `${Math.round(v * 100)}%`}
                onChange={(max_width) => patchSub({ max_width })}
              />
              <SliderRow
                label="主字号"
                value={sub.font_size}
                min={18}
                max={78}
                step={1}
                format={(v) => `${Math.round(v)}px`}
                onChange={(font_size) => patchSub({ font_size })}
              />
              {sub.mode === "bilingual" && (
                <SliderRow
                  label="副字号"
                  value={sub.secondary_font_size}
                  min={14}
                  max={52}
                  step={1}
                  format={(v) => `${Math.round(v)}px`}
                  onChange={(secondary_font_size) => patchSub({ secondary_font_size })}
                />
              )}
              <ColorRow
                label="主文字色"
                value={sub.color}
                onChange={(color) => patchSub({ color })}
              />
              <ColorRow
                label="描边颜色"
                value={sub.outline_color}
                onChange={(outline_color) => patchSub({ outline_color })}
              />
              <SliderRow
                label="描边粗细"
                value={sub.outline_width}
                min={0}
                max={10}
                step={0.5}
                format={(v) => `${v.toFixed(1)}px`}
                onChange={(outline_width) => patchSub({ outline_width })}
              />
              <ColorRow
                label="底框颜色"
                value={sub.bg_color}
                onChange={(bg_color) => patchSub({ bg_color })}
              />
              <SliderRow
                label="底框不透明"
                value={sub.bg_opacity}
                min={0}
                max={1}
                step={0.02}
                format={(v) => `${Math.round(v * 100)}%`}
                onChange={(bg_opacity) => patchSub({ bg_opacity })}
              />
              <SliderRow
                label="底框圆角"
                value={sub.border_radius}
                min={0}
                max={28}
                step={1}
                format={(v) => `${Math.round(v)}px`}
                onChange={(border_radius) => patchSub({ border_radius })}
              />
              <label className="flex items-center justify-between">
                <span className="text-[#999999]">显示说话人前缀</span>
                <input
                  type="checkbox"
                  checked={sub.show_speaker_prefix}
                  onChange={(e) => patchSub({ show_speaker_prefix: e.target.checked })}
                  className="accent-[#A3A3A3]"
                />
              </label>
            </>
          )}
        </section>

        {/* 2. 角色名牌 */}
        <section className="space-y-1.5 border-b border-[#2E2E2E] pb-3">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-medium uppercase tracking-wide text-[#999999]">
              角色名牌
            </span>
            <input
              type="checkbox"
              checked={plate.enabled}
              onChange={(e) => patchPlate({ enabled: e.target.checked })}
              className="accent-[#A3A3A3]"
            />
          </div>
          {plate.enabled && (
            <>
              <label className="flex items-center justify-between gap-2">
                <span className="text-[#999999]">名牌样式</span>
                <select
                  value={plate.style}
                  onChange={(e) =>
                    patchPlate({ style: e.target.value as NameplateHudConfig["style"] })
                  }
                  className={`${INPUT_CLS} w-36`}
                >
                  <option value="broadcast_bar">广电色条</option>
                  <option value="pill_tag">圆点胶囊</option>
                  <option value="minimal">极简半透</option>
                </select>
              </label>
              <label className="flex items-center justify-between gap-2">
                <span className="text-[#999999]">定位方式</span>
                <select
                  value={plate.placement}
                  onChange={(e) =>
                    patchPlate({ placement: e.target.value as NameplateHudConfig["placement"] })
                  }
                  className={`${INPUT_CLS} w-36`}
                >
                  <option value="auto_actor">自动跟随说话人</option>
                  <option value="bottom_left">固定左下</option>
                  <option value="top_left">固定左上</option>
                </select>
              </label>
              <SliderRow
                label="名牌字号"
                value={plate.font_size}
                min={14}
                max={44}
                step={1}
                format={(v) => `${Math.round(v)}px`}
                onChange={(font_size) => patchPlate({ font_size })}
              />
            </>
          )}
        </section>

        {/* 3. 16 频段音频频谱 */}
        <section className="space-y-1.5 border-b border-[#2E2E2E] pb-3">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-medium uppercase tracking-wide text-[#999999]">
              音频频谱 HUD
            </span>
            <input
              type="checkbox"
              checked={vis.enabled}
              onChange={(e) => patchVis({ enabled: e.target.checked })}
              className="accent-[#A3A3A3]"
            />
          </div>
          {vis.enabled && (
            <>
              <label className="flex items-center justify-between gap-2">
                <span className="text-[#999999]">频谱样式</span>
                <select
                  value={vis.style}
                  onChange={(e) =>
                    patchVis({ style: e.target.value as VisualizerHudConfig["style"] })
                  }
                  className={`${INPUT_CLS} w-36`}
                >
                  <option value="bars">16 频段柱状</option>
                  <option value="wave">对称声波曲线</option>
                </select>
              </label>
              <label className="flex items-center justify-between gap-2">
                <span className="text-[#999999]">配色策略</span>
                <select
                  value={vis.color_mode}
                  onChange={(e) =>
                    patchVis({ color_mode: e.target.value as VisualizerHudConfig["color_mode"] })
                  }
                  className={`${INPUT_CLS} w-36`}
                >
                  <option value="speaker">跟随说话人色</option>
                  <option value="custom">自定义单色</option>
                </select>
              </label>
              {vis.color_mode === "custom" && (
                <ColorRow
                  label="频谱颜色"
                  value={vis.custom_color}
                  onChange={(custom_color) => patchVis({ custom_color })}
                />
              )}
              <SliderRow
                label="垂直位置 Y"
                value={vis.y}
                min={0.06}
                max={0.98}
                step={0.01}
                onChange={(y) => patchVis({ y })}
              />
              <SliderRow
                label="频谱宽度"
                value={vis.width}
                min={0.12}
                max={0.9}
                step={0.02}
                format={(v) => `${Math.round(v * 100)}%`}
                onChange={(width) => patchVis({ width })}
              />
              <SliderRow
                label="频谱高度"
                value={vis.height}
                min={0.02}
                max={0.2}
                step={0.005}
                format={(v) => `${Math.round(v * 100)}%`}
                onChange={(height) => patchVis({ height })}
              />
            </>
          )}
        </section>

        {/* 4. 台标 Logo 与合规标识 */}
        <section className="space-y-1.5">
          <div className="text-[11px] font-medium uppercase tracking-wide text-[#999999]">
            台标与合规角标
          </div>
          <label className="flex items-center justify-between">
            <span className="text-[#999999]">显示「AI 合成语音」标识</span>
            <input
              type="checkbox"
              checked={badge.show_ai_compliance}
              onChange={(e) => patchBadge({ show_ai_compliance: e.target.checked })}
              className="accent-[#A3A3A3]"
            />
          </label>
          {badge.show_ai_compliance && (
            <label className="flex items-center justify-between gap-2">
              <span className="text-[#999999]">角标位置</span>
              <select
                value={badge.ai_badge_position}
                onChange={(e) =>
                  patchBadge({
                    ai_badge_position: e.target.value as BadgeHudConfig["ai_badge_position"],
                  })
                }
                className={`${INPUT_CLS} w-36`}
              >
                <option value="top_right">右上角</option>
                <option value="top_left">左上角</option>
                <option value="bottom_right">右下角</option>
              </select>
            </label>
          )}
          <label className="flex items-center justify-between gap-2">
            <span className="text-[#999999]">台标 Logo</span>
            <select
              value={badge.logo_url ?? ""}
              onChange={(e) => patchBadge({ logo_url: e.target.value || null })}
              className={`${INPUT_CLS} w-36`}
            >
              <option value="">无台标</option>
              {logoCandidates.map((img) => (
                <option key={img.id} value={img.url}>
                  {img.label}
                </option>
              ))}
            </select>
          </label>
          {badge.logo_url && (
            <>
              <SliderRow
                label="Logo 大小"
                value={badge.logo_scale}
                min={0.04}
                max={0.35}
                step={0.01}
                format={(v) => `${Math.round(v * 100)}%`}
                onChange={(logo_scale) => patchBadge({ logo_scale })}
              />
              <SliderRow
                label="Logo X"
                value={badge.logo_x}
                min={0.04}
                max={0.96}
                step={0.01}
                onChange={(logo_x) => patchBadge({ logo_x })}
              />
              <SliderRow
                label="Logo Y"
                value={badge.logo_y}
                min={0.04}
                max={0.96}
                step={0.01}
                onChange={(logo_y) => patchBadge({ logo_y })}
              />
            </>
          )}
        </section>
      </div>
    );
  };

  return (
    <div className="h-full overflow-y-auto px-2.5 py-2 text-[11px] text-[#E4E4E4]">
      {/* 图层基础信息 */}
      <div className="mb-2.5 flex items-center justify-between gap-2 border-b border-[#2E2E2E] pb-2">
        <input
          type="text"
          value={selectedLayer.name}
          onChange={(e) =>
            updateStageLayer(
              selectedLayer.id,
              { name: e.target.value },
              { mergeKey: `stage-name:${selectedLayer.id}` },
            )
          }
          className={`${INPUT_CLS} min-w-0 flex-1 font-medium`}
        />
        <span className="shrink-0 rounded-[2px] border border-[#333333] bg-[#1A1A1A] px-1.5 py-0.5 font-mono text-[10px] text-[#888888]">
          {selectedLayer.type}
        </span>
      </div>

      {renderTransformSection()}

      {selectedLayer.type === "backdrop" && renderBackdropInspector(selectedLayer)}
      {selectedLayer.type === "actor" && renderActorInspector(selectedLayer)}
      {selectedLayer.type === "media_screen" && renderMediaScreenInspector(selectedLayer)}
      {selectedLayer.type === "prop" && renderPropInspector(selectedLayer)}
      {selectedLayer.type === "lighting" && renderLightingInspector(selectedLayer)}
      {selectedLayer.type === "hud" && renderHudInspector(selectedLayer)}
    </div>
  );
};
