import { Box, Image as ImageIcon, Plus, Trash2, Upload, User } from "lucide-react";
import type React from "react";
import { useRef, useState } from "react";
import {
  deleteStageAsset,
  uploadStageLive2D,
  uploadStageMedia,
  uploadStageSpritePack,
} from "../../../services/avatarApi";
import { useProjectStore } from "../../../store/useProjectStore";
import type {
  ActorLayer,
  BackdropLayer,
  HudLayer,
  MediaScreenLayer,
  ProjectScript,
  PropLayer,
  StageAssetsResponse,
  StageConfig,
  StageLive2DAsset,
  StageMediaAsset,
  StageSpritePackAsset,
} from "../../../types/script";

interface StageAssetsTabProps {
  stage: StageConfig;
  script: ProjectScript;
  assets: StageAssetsResponse;
  onRefreshAssets: () => Promise<void>;
}

const MULTI_SPRITE_SLOTS = [
  { slot: "neutral:idle_closed", label: "平静 · 闭嘴睁眼（必填）" },
  { slot: "neutral:idle_open", label: "平静 · 张嘴睁眼" },
  { slot: "neutral:blink_closed", label: "平静 · 闭嘴眨眼" },
  { slot: "happy:idle_closed", label: "喜悦 · 闭嘴" },
  { slot: "happy:idle_open", label: "喜悦 · 张嘴" },
  { slot: "angry:idle_closed", label: "愤怒 · 闭嘴" },
  { slot: "sad:idle_closed", label: "悲伤 · 闭嘴" },
] as const;

export const StageAssetsTab: React.FC<StageAssetsTabProps> = ({
  stage,
  script,
  assets,
  onRefreshAssets,
}) => {
  const selectedLayerId = useProjectStore((s) => s.selectedStageLayerId);
  const selectStageLayer = useProjectStore((s) => s.selectStageLayer);
  const setStageLayers = useProjectStore((s) => s.setStageLayers);
  const updateStageLayer = useProjectStore((s) => s.updateStageLayer);
  const updateCharacter = useProjectStore((s) => s.updateCharacter);

  const [busyMessage, setBusyMessage] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  // Live2D 上传
  const live2dInputRef = useRef<HTMLInputElement | null>(null);
  const [live2dLabel, setLive2dLabel] = useState("");

  // 2D 立绘上传
  const [spriteMode, setSpriteMode] = useState<"single" | "multi">("single");
  const [spriteLabel, setSpriteLabel] = useState("");
  const [multiSlotFiles, setMultiSlotFiles] = useState<Record<string, File | null>>({});
  const singleSpriteInputRef = useRef<HTMLInputElement | null>(null);

  // 通用背景 / 道具 / 大屏 / 台标上传
  const [mediaCategory, setMediaCategory] = useState<"backdrop" | "prop" | "screen" | "logo">(
    "prop",
  );
  const [mediaScope, setMediaScope] = useState<"global" | "project">("project");
  const mediaInputRef = useRef<HTMLInputElement | null>(null);

  const targetActorLayer: ActorLayer | null =
    (stage.layers.find(
      (layer): layer is ActorLayer => layer.type === "actor" && layer.id === selectedLayerId,
    ) ??
      stage.layers.find((layer): layer is ActorLayer => layer.type === "actor")) ||
    null;

  const handleUploadLive2D = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    setBusyMessage("正在安全解压并校验 Live2D 模型包…");
    setNotice(null);
    try {
      const created = await uploadStageLive2D(file, live2dLabel || undefined);
      setLive2dLabel("");
      await onRefreshAssets();
      setNotice(`Live2D 模型「${created.label}」导入成功（${created.size_mb} MB）`);
    } catch (err) {
      setNotice(err instanceof Error ? err.message : "Live2D 上传失败");
    } finally {
      setBusyMessage(null);
    }
  };

  const handleUploadSingleSprite = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    const label = spriteLabel.trim() || file.name.replace(/\.[^.]+$/, "") || "2D 立绘";
    setBusyMessage("正在上传 2D 立绘…");
    setNotice(null);
    try {
      const created = await uploadStageSpritePack({
        label,
        entries: [{ slot: "neutral:idle_closed", file }],
      });
      setSpriteLabel("");
      await onRefreshAssets();
      setNotice(`已上传单图立绘「${created.label}」`);
    } catch (err) {
      setNotice(err instanceof Error ? err.message : "立绘上传失败");
    } finally {
      setBusyMessage(null);
    }
  };

  const handleUploadMultiSprite = async () => {
    const entries: Array<{ slot: string; file: File }> = [];
    for (const [slot, file] of Object.entries(multiSlotFiles)) {
      if (file) entries.push({ slot, file });
    }
    if (entries.length === 0) {
      setNotice("请至少选择「平静 · 闭嘴睁眼」图片");
      return;
    }
    const label = spriteLabel.trim() || "多状态立绘包";
    setBusyMessage("正在打包多状态 2D 立绘…");
    setNotice(null);
    try {
      const created = await uploadStageSpritePack({ label, entries });
      setSpriteLabel("");
      setMultiSlotFiles({});
      await onRefreshAssets();
      setNotice(`已创建立绘包「${created.label}」（${entries.length} 张状态帧）`);
    } catch (err) {
      setNotice(err instanceof Error ? err.message : "多状态立绘上传失败");
    } finally {
      setBusyMessage(null);
    }
  };

  const handleUploadMedia = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const fileList = event.target.files ? Array.from(event.target.files) : [];
    event.target.value = "";
    if (!fileList.length) return;
    setBusyMessage(`正在上传 ${fileList.length} 个素材文件…`);
    setNotice(null);
    try {
      for (const file of fileList) {
        await uploadStageMedia({
          file,
          scope: mediaScope,
          category: mediaCategory,
          projectId: mediaScope === "project" ? script.project_id : null,
        });
      }
      await onRefreshAssets();
      setNotice(`成功上传 ${fileList.length} 个素材`);
    } catch (err) {
      setNotice(err instanceof Error ? err.message : "素材上传失败");
    } finally {
      setBusyMessage(null);
    }
  };

  const handleBindLive2DToActor = (asset: StageLive2DAsset) => {
    if (!targetActorLayer) {
      setNotice("当前舞台暂无演员图层，请先在「图层」中添加演员");
      return;
    }
    const char = script.characters[targetActorLayer.speaker];
    const nextAvatar = {
      type: "live2d" as const,
      model_url: asset.url,
      sprite_pack: char?.avatar?.sprite_pack ?? null,
      expression_overrides: char?.avatar?.expression_overrides ?? {},
      motion_overrides: char?.avatar?.motion_overrides ?? {},
    };
    if (char) {
      updateCharacter(targetActorLayer.speaker, { avatar: nextAvatar });
    } else {
      updateStageLayer(targetActorLayer.id, { avatar_override: nextAvatar });
    }
    setNotice(`已将「${asset.label}」绑定到 ${char?.display_name ?? targetActorLayer.name}`);
  };

  const handleBindSpriteToActor = (asset: StageSpritePackAsset) => {
    if (!targetActorLayer) {
      setNotice("当前舞台暂无演员图层，请先在「图层」中添加演员");
      return;
    }
    const char = script.characters[targetActorLayer.speaker];
    const nextAvatar = {
      type: "sprite_2d" as const,
      model_url: asset.preview_url,
      sprite_pack: asset.sprite_pack,
      expression_overrides: {},
      motion_overrides: {},
    };
    if (char) {
      updateCharacter(targetActorLayer.speaker, { avatar: nextAvatar });
    } else {
      updateStageLayer(targetActorLayer.id, { avatar_override: nextAvatar });
    }
    setNotice(
      `已将 2D 立绘「${asset.label}」绑定到 ${char?.display_name ?? targetActorLayer.name}`,
    );
  };

  const handleApplyMediaToStage = (asset: StageMediaAsset) => {
    if (asset.category === "backdrop") {
      const bg = stage.layers.find((l): l is BackdropLayer => l.type === "backdrop");
      if (bg) {
        updateStageLayer(bg.id, {
          kind: asset.kind === "video" ? "video" : "image",
          asset_url: asset.url,
        });
        selectStageLayer(bg.id);
        setNotice(`已将「${asset.label}」设为舞台背景`);
        return;
      }
    }

    if (asset.category === "logo") {
      const hud = stage.layers.find((l): l is HudLayer => l.type === "hud");
      if (hud) {
        updateStageLayer(hud.id, {
          badge: {
            show_ai_compliance: hud.badge?.show_ai_compliance ?? true,
            ai_badge_position: hud.badge?.ai_badge_position ?? "top_right",
            logo_url: asset.url,
            logo_x: hud.badge?.logo_x ?? 0.07,
            logo_y: hud.badge?.logo_y ?? 0.08,
            logo_scale: hud.badge?.logo_scale ?? 0.12,
          },
        });
        selectStageLayer(hud.id);
        setNotice(`已将「${asset.label}」设为台标 Logo`);
        return;
      }
    }

    if (asset.category === "screen") {
      const screen = stage.layers.find((l): l is MediaScreenLayer => l.type === "media_screen");
      if (screen) {
        const itemId = `item_${Date.now().toString(36)}`;
        const nextItems = [
          ...screen.items,
          {
            id: itemId,
            label: asset.label,
            asset_url: asset.url,
            kind: (asset.kind === "video" ? "video" : "image") as "image" | "video",
            notes: "",
          },
        ];
        updateStageLayer(screen.id, {
          source_mode: "media_list",
          items: nextItems,
          active_item_id: itemId,
        });
        selectStageLayer(screen.id);
        setNotice(`已将「${asset.label}」加入演播大屏素材列表`);
        return;
      }
    }

    // 默认作为前景道具层加入画布
    const existingIds = new Set(stage.layers.map((item) => item.id));
    let idx = 1;
    while (existingIds.has(`prop_${idx}`)) idx += 1;
    const propLayer: PropLayer = {
      id: `prop_${idx}`,
      name: asset.label,
      type: "prop",
      visible: true,
      locked: false,
      asset_url: asset.url,
      kind: asset.kind,
      fit: "contain",
      idle_motion: "none",
      transform: {
        x: 0.5,
        y: 0.72,
        scale: 1,
        width: asset.id === "builtin_podcast_desk" ? 0.9 : 0.22,
        height: asset.id === "builtin_podcast_desk" ? 0.24 : 0.24,
        rotation: 0,
        flip_x: false,
        opacity: 1,
        parallax: 0.26,
      },
    };
    const next = [...stage.layers];
    const hudIdx = next.findIndex((item) => item.type === "hud");
    if (hudIdx >= 0) {
      next.splice(hudIdx, 0, propLayer);
    } else {
      next.push(propLayer);
    }
    setStageLayers(next);
    selectStageLayer(propLayer.id);
    setNotice(`已添加道具「${asset.label}」到画布`);
  };

  const handleDeleteAsset = async (
    kind: "live2d" | "sprite" | "media",
    assetId: string,
    scope?: string,
  ) => {
    setBusyMessage("正在删除资产…");
    try {
      await deleteStageAsset(kind, assetId, scope === "project" ? script.project_id : null);
      await onRefreshAssets();
      setNotice("已删除资产");
    } catch (err) {
      setNotice(err instanceof Error ? err.message : "删除失败");
    } finally {
      setBusyMessage(null);
    }
  };

  return (
    <div className="h-full overflow-y-auto px-2.5 py-2 text-[11px] text-[#E4E4E4]">
      {(busyMessage || notice) && (
        <div className="mb-2 rounded-[3px] border border-[#383838] bg-[#181818] px-2 py-1 text-[10px] text-[#CCCCCC]">
          {busyMessage ?? notice}
        </div>
      )}

      {/* 1. Live2D (.zip) */}
      <section className="space-y-2 border-b border-[#2E2E2E] pb-3">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-medium uppercase tracking-wide text-[#999999]">
            Live2D 模型 (.zip)
          </span>
          <span className="font-mono text-[10px] text-[#666666]">{assets.live2d.length}</span>
        </div>
        <div className="flex gap-1.5">
          <input
            type="text"
            value={live2dLabel}
            onChange={(e) => setLive2dLabel(e.target.value)}
            placeholder="可选显示名称"
            className="h-7 min-w-0 flex-1 rounded-[3px] border border-[#3F3F3F] bg-[#161616] px-2 text-[11px] text-[#E4E4E4] outline-none placeholder:text-[#666666]"
          />
          <button
            type="button"
            disabled={Boolean(busyMessage)}
            onClick={() => live2dInputRef.current?.click()}
            className="flex h-7 shrink-0 items-center gap-1 rounded-[3px] border border-[#3F3F3F] bg-[#2A2A2A] px-2.5 text-[11px] hover:bg-[#333333] disabled:opacity-50"
          >
            <Upload className="h-3 w-3" strokeWidth={1.5} />
            <span>上传 .zip</span>
          </button>
          <input
            ref={live2dInputRef}
            type="file"
            accept=".zip,application/zip"
            onChange={(e) => void handleUploadLive2D(e)}
            className="hidden"
          />
        </div>
        <div className="space-y-1">
          {assets.live2d.map((item) => (
            <div
              key={item.id}
              className="flex items-center justify-between gap-1.5 rounded-[3px] border border-[#2A2A2A] bg-[#1A1A1A] px-2 py-1"
            >
              <div className="min-w-0">
                <div className="truncate font-medium">{item.label}</div>
                <div className="font-mono text-[10px] text-[#777777]">
                  {item.format} · {item.size_mb} MB
                </div>
              </div>
              <div className="flex shrink-0 items-center gap-1">
                <button
                  type="button"
                  onClick={() => handleBindLive2DToActor(item)}
                  className="h-5 rounded-[3px] border border-[#3F3F3F] bg-[#2A2A2A] px-1.5 text-[10px] hover:bg-[#363636]"
                >
                  绑定演员
                </button>
                <button
                  type="button"
                  title="删除模型"
                  onClick={() => void handleDeleteAsset("live2d", item.id)}
                  className="rounded-[2px] p-1 text-[#777777] hover:text-[#C95252]"
                >
                  <Trash2 className="h-3 w-3" strokeWidth={1.5} />
                </button>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* 2. 2D 立绘 / PNGTuber */}
      <section className="space-y-2 border-b border-[#2E2E2E] py-3">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-medium uppercase tracking-wide text-[#999999]">
            2D 立绘 / PNGTuber
          </span>
          <div className="flex rounded-[3px] border border-[#333333] bg-[#161616] p-0.5 text-[10px]">
            <button
              type="button"
              onClick={() => setSpriteMode("single")}
              className={`rounded-[2px] px-1.5 py-0.5 ${
                spriteMode === "single" ? "bg-[#303030] text-[#E4E4E4]" : "text-[#888888]"
              }`}
            >
              单图极速
            </button>
            <button
              type="button"
              onClick={() => setSpriteMode("multi")}
              className={`rounded-[2px] px-1.5 py-0.5 ${
                spriteMode === "multi" ? "bg-[#303030] text-[#E4E4E4]" : "text-[#888888]"
              }`}
            >
              多状态包
            </button>
          </div>
        </div>

        <input
          type="text"
          value={spriteLabel}
          onChange={(e) => setSpriteLabel(e.target.value)}
          placeholder="立绘角色名（如：科普主播）"
          className="h-7 w-full rounded-[3px] border border-[#3F3F3F] bg-[#161616] px-2 text-[11px] text-[#E4E4E4] outline-none placeholder:text-[#666666]"
        />

        {spriteMode === "single" ? (
          <div>
            <button
              type="button"
              disabled={Boolean(busyMessage)}
              onClick={() => singleSpriteInputRef.current?.click()}
              className="flex h-7 w-full items-center justify-center gap-1.5 rounded-[3px] border border-[#3F3F3F] bg-[#2A2A2A] text-[11px] hover:bg-[#333333] disabled:opacity-50"
            >
              <User className="h-3.5 w-3.5" strokeWidth={1.5} />
              <span>上传 1 张透明 PNG 立即使用</span>
            </button>
            <input
              ref={singleSpriteInputRef}
              type="file"
              accept="image/png,image/webp,image/jpeg,image/gif"
              onChange={(e) => void handleUploadSingleSprite(e)}
              className="hidden"
            />
          </div>
        ) : (
          <div className="space-y-1.5">
            {MULTI_SPRITE_SLOTS.map(({ slot, label }) => (
              <label
                key={slot}
                className="flex items-center justify-between gap-2 rounded-[3px] border border-[#2A2A2A] bg-[#191919] px-2 py-1 text-[10px]"
              >
                <span className="truncate text-[#AAAAAA]">{label}</span>
                <input
                  type="file"
                  accept="image/png,image/webp,image/jpeg,image/gif"
                  onChange={(e) => {
                    const f = e.target.files?.[0] ?? null;
                    setMultiSlotFiles((prev) => ({ ...prev, [slot]: f }));
                  }}
                  className="w-28 text-[10px] text-[#999999] file:mr-1 file:rounded-[2px] file:border-0 file:bg-[#2A2A2A] file:px-1.5 file:py-0.5 file:text-[10px] file:text-[#E4E4E4]"
                />
              </label>
            ))}
            <button
              type="button"
              disabled={Boolean(busyMessage)}
              onClick={() => void handleUploadMultiSprite()}
              className="flex h-7 w-full items-center justify-center gap-1 rounded-[3px] border border-[#3F3F3F] bg-[#2A2A2A] text-[11px] hover:bg-[#333333] disabled:opacity-50"
            >
              <Upload className="h-3.5 w-3.5" strokeWidth={1.5} />
              <span>创建多状态立绘包</span>
            </button>
          </div>
        )}

        {assets.sprites.length > 0 && (
          <div className="grid grid-cols-2 gap-1.5 pt-1">
            {assets.sprites.map((pack) => (
              <div
                key={pack.id}
                className="flex flex-col rounded-[3px] border border-[#2C2C2C] bg-[#181818] p-1.5"
              >
                <div className="flex h-20 items-center justify-center overflow-hidden rounded-[2px] bg-[#121212]">
                  <img
                    src={pack.preview_url}
                    alt={pack.label}
                    className="max-h-full max-w-full object-contain"
                  />
                </div>
                <div className="mt-1 truncate text-[10px] font-medium">{pack.label}</div>
                <div className="mt-1 flex items-center gap-1">
                  <button
                    type="button"
                    onClick={() => handleBindSpriteToActor(pack)}
                    className="h-5 flex-1 rounded-[2px] border border-[#3F3F3F] bg-[#2A2A2A] text-[10px] hover:bg-[#363636]"
                  >
                    绑定演员
                  </button>
                  <button
                    type="button"
                    title="删除立绘包"
                    onClick={() => void handleDeleteAsset("sprite", pack.id)}
                    className="rounded-[2px] p-1 text-[#777777] hover:text-[#C95252]"
                  >
                    <Trash2 className="h-3 w-3" strokeWidth={1.5} />
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* 3. 背景 / 道具 / 讲解大屏 / 台标素材上传 */}
      <section className="space-y-2 border-b border-[#2E2E2E] py-3">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-medium uppercase tracking-wide text-[#999999]">
            背景 / 道具 / 大屏素材
          </span>
          <span className="font-mono text-[10px] text-[#666666]">{assets.media.length}</span>
        </div>

        <div className="grid grid-cols-2 gap-1.5">
          <select
            value={mediaCategory}
            onChange={(e) =>
              setMediaCategory(e.target.value as "backdrop" | "prop" | "screen" | "logo")
            }
            className="h-7 rounded-[3px] border border-[#3F3F3F] bg-[#161616] px-2 text-[11px] text-[#E4E4E4] outline-none"
          >
            <option value="screen">演播大屏素材</option>
            <option value="backdrop">舞台背景</option>
            <option value="prop">前景/中景道具</option>
            <option value="logo">台标 Logo</option>
          </select>
          <select
            value={mediaScope}
            onChange={(e) => setMediaScope(e.target.value as "global" | "project")}
            className="h-7 rounded-[3px] border border-[#3F3F3F] bg-[#161616] px-2 text-[11px] text-[#E4E4E4] outline-none"
          >
            <option value="project">仅当前项目</option>
            <option value="global">全局跨项目复用</option>
          </select>
        </div>

        <button
          type="button"
          disabled={Boolean(busyMessage)}
          onClick={() => mediaInputRef.current?.click()}
          className="flex h-7 w-full items-center justify-center gap-1.5 rounded-[3px] border border-[#3F3F3F] bg-[#2A2A2A] text-[11px] hover:bg-[#333333] disabled:opacity-50"
        >
          <ImageIcon className="h-3.5 w-3.5" strokeWidth={1.5} />
          <span>多选上传图片 / 短视频</span>
        </button>
        <input
          ref={mediaInputRef}
          type="file"
          multiple
          accept="image/png,image/jpeg,image/webp,image/gif,image/svg+xml,video/mp4,video/webm,video/quicktime"
          onChange={(e) => void handleUploadMedia(e)}
          className="hidden"
        />

        {assets.media.length > 0 && (
          <div className="grid grid-cols-2 gap-1.5 pt-1">
            {assets.media.map((item) => (
              <div
                key={item.id}
                className="flex flex-col rounded-[3px] border border-[#2C2C2C] bg-[#181818] p-1.5"
              >
                <div className="flex h-16 items-center justify-center overflow-hidden rounded-[2px] bg-[#121212]">
                  {item.kind === "video" ? (
                    <video src={item.url} muted className="max-h-full max-w-full object-contain" />
                  ) : (
                    <img
                      src={item.url}
                      alt={item.label}
                      className="max-h-full max-w-full object-contain"
                    />
                  )}
                </div>
                <div className="mt-1 truncate text-[10px] font-medium">{item.label}</div>
                <div className="text-[9px] text-[#777777]">
                  {item.category} · {item.scope === "project" ? "本项目" : "全局"}
                </div>
                <div className="mt-1 flex items-center gap-1">
                  <button
                    type="button"
                    onClick={() => handleApplyMediaToStage(item)}
                    className="h-5 flex-1 rounded-[2px] border border-[#3F3F3F] bg-[#2A2A2A] text-[10px] hover:bg-[#363636]"
                  >
                    应用到舞台
                  </button>
                  <button
                    type="button"
                    title="删除素材"
                    onClick={() => void handleDeleteAsset("media", item.id, item.scope)}
                    className="rounded-[2px] p-1 text-[#777777] hover:text-[#C95252]"
                  >
                    <Trash2 className="h-3 w-3" strokeWidth={1.5} />
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* 4. 内置演播室 SVG 道具 */}
      <section className="space-y-2 py-3">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-medium uppercase tracking-wide text-[#999999]">
            内置演播室道具
          </span>
          <Box className="h-3.5 w-3.5 text-[#777777]" strokeWidth={1.5} />
        </div>
        <div className="grid grid-cols-2 gap-1.5">
          {assets.builtin_props.map((prop) => (
            <div
              key={prop.id}
              className="flex flex-col rounded-[3px] border border-[#2C2C2C] bg-[#181818] p-1.5"
            >
              <div className="flex h-14 items-center justify-center overflow-hidden rounded-[2px] bg-[#121212] p-1">
                <img
                  src={prop.url}
                  alt={prop.label}
                  className="max-h-full max-w-full object-contain"
                />
              </div>
              <div className="mt-1 truncate text-[10px] text-[#CCCCCC]">{prop.label}</div>
              <button
                type="button"
                onClick={() => handleApplyMediaToStage(prop)}
                className="mt-1 flex h-5 items-center justify-center gap-1 rounded-[2px] border border-[#3F3F3F] bg-[#2A2A2A] text-[10px] hover:bg-[#363636]"
              >
                <Plus className="h-3 w-3" strokeWidth={1.5} />
                <span>添加到画布</span>
              </button>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
};
