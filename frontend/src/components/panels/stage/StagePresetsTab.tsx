import { Camera, Download, Plus, Save, Trash2, Upload } from "lucide-react";
import type React from "react";
import { useRef, useState } from "react";
import { createStagePreset, deleteStagePreset } from "../../../services/avatarApi";
import { useProjectStore } from "../../../store/useProjectStore";
import type { StageCameraPreset, StageConfig, StagePreset } from "../../../types/script";

interface StagePresetsTabProps {
  stage: StageConfig;
  projectId: string;
  presets: StagePreset[];
  onRefreshPresets: () => Promise<void>;
}

export const StagePresetsTab: React.FC<StagePresetsTabProps> = ({
  stage,
  projectId,
  presets,
  onRefreshPresets,
}) => {
  const updateStage = useProjectStore((s) => s.updateStage);
  const applyStageTemplate = useProjectStore((s) => s.applyStageTemplate);

  const [presetName, setPresetName] = useState("");
  const [presetDesc, setPresetDesc] = useState("");
  const [detachSpeakers, setDetachSpeakers] = useState(true);
  const [savingPreset, setSavingPreset] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const importInputRef = useRef<HTMLInputElement | null>(null);

  const activeCamera = stage.cameras.find((cam) => cam.id === stage.active_camera_id) ??
    stage.cameras[0] ?? { id: "wide", label: "全景", x: 0.5, y: 0.5, zoom: 1.0 };

  const handleAddCamera = () => {
    const existing = new Set(stage.cameras.map((cam) => cam.id));
    let idx = stage.cameras.length + 1;
    while (existing.has(`cam_${idx}`)) idx += 1;
    const newCam: StageCameraPreset = {
      id: `cam_${idx}`,
      label: `机位 ${idx}`,
      x: activeCamera.x,
      y: activeCamera.y,
      zoom: activeCamera.zoom,
    };
    updateStage({
      cameras: [...stage.cameras, newCam],
      active_camera_id: newCam.id,
    });
  };

  const handleUpdateCamera = (camId: string, patch: Partial<StageCameraPreset>) => {
    updateStage(
      (cur) => ({
        ...cur,
        cameras: cur.cameras.map((cam) => (cam.id === camId ? { ...cam, ...patch } : cam)),
      }),
      { mergeKey: `stage-cam:${camId}` },
    );
  };

  const handleDeleteCamera = (camId: string) => {
    if (stage.cameras.length <= 1) return;
    const remaining = stage.cameras.filter((cam) => cam.id !== camId);
    updateStage({
      cameras: remaining,
      active_camera_id:
        stage.active_camera_id === camId ? (remaining[0]?.id ?? "wide") : stage.active_camera_id,
    });
  };

  const handleSaveAsPreset = async () => {
    const clean = presetName.trim();
    if (!clean) {
      setStatusMessage("请先输入模板名称");
      return;
    }
    setSavingPreset(true);
    setStatusMessage(null);
    try {
      await createStagePreset({
        name: clean,
        description: presetDesc.trim(),
        stage,
        detach_speakers: detachSpeakers,
      });
      setPresetName("");
      setPresetDesc("");
      await onRefreshPresets();
      setStatusMessage(`已保存自定义模板「${clean}」`);
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : "保存模板失败");
    } finally {
      setSavingPreset(false);
    }
  };

  const handleDeletePreset = async (preset: StagePreset) => {
    if (preset.builtin) return;
    try {
      await deleteStagePreset(preset.preset_id);
      await onRefreshPresets();
      setStatusMessage(`已删除模板「${preset.name}」`);
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : "删除模板失败");
    }
  };

  const handleExportJson = () => {
    const blob = new Blob([JSON.stringify(stage, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `stage_${projectId}.json`;
    link.click();
    URL.revokeObjectURL(url);
    setStatusMessage("已导出舞台配置 JSON");
  };

  const handleImportJson = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as Partial<StageConfig>;
      if (!parsed || !Array.isArray(parsed.layers)) {
        throw new Error("无效的舞台 JSON（缺少 layers 数组）");
      }
      const nextStage: StageConfig = {
        version: "1.0",
        template_id: parsed.template_id ?? null,
        aspect_ratio: parsed.aspect_ratio ?? stage.aspect_ratio,
        width: parsed.width ?? stage.width,
        height: parsed.height ?? stage.height,
        layers: parsed.layers,
        cameras: Array.isArray(parsed.cameras) ? parsed.cameras : stage.cameras,
        active_camera_id: parsed.active_camera_id ?? "wide",
        auto_focus_speaker: Boolean(parsed.auto_focus_speaker),
        auto_focus_zoom: parsed.auto_focus_zoom ?? 1.18,
        default_transition_sec: parsed.default_transition_sec ?? 0.45,
        cues: Array.isArray(parsed.cues) ? parsed.cues : [],
      };
      updateStage(nextStage);
      setStatusMessage(`已导入舞台配置（${nextStage.layers.length} 个图层）`);
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : "导入 JSON 失败");
    }
  };

  return (
    <div className="h-full overflow-y-auto px-2.5 py-2 text-[11px] text-[#E4E4E4]">
      {/* 1. 机位预设管理 */}
      <section className="space-y-2 border-b border-[#2E2E2E] pb-3">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-medium uppercase tracking-wide text-[#999999]">
            机位预设
          </span>
          <button
            type="button"
            onClick={handleAddCamera}
            className="flex h-6 items-center gap-1 rounded-[3px] border border-[#3F3F3F] bg-[#2A2A2A] px-2 text-[10px] hover:bg-[#333333]"
          >
            <Plus className="h-3 w-3" strokeWidth={1.5} />
            <span>新增机位</span>
          </button>
        </div>

        <div className="space-y-1">
          {stage.cameras.map((cam) => {
            const active = cam.id === stage.active_camera_id;
            return (
              <div
                key={cam.id}
                className={`flex items-center justify-between gap-1.5 rounded-[3px] border px-2 py-1 ${
                  active
                    ? "border-[#525252] bg-[#2D2D2D]"
                    : "border-[#2A2A2A] bg-[#1B1B1B] hover:bg-[#252525]"
                }`}
              >
                <button
                  type="button"
                  onClick={() => updateStage({ active_camera_id: cam.id })}
                  className="flex min-w-0 flex-1 items-center gap-1.5 text-left"
                >
                  <Camera className="h-3 w-3 shrink-0 text-[#999999]" strokeWidth={1.5} />
                  <span className="truncate">{cam.label}</span>
                  <span className="ml-auto shrink-0 font-mono tabular-nums text-[10px] text-[#777777]">
                    {cam.zoom.toFixed(2)}x
                  </span>
                </button>
                {stage.cameras.length > 1 && (
                  <button
                    type="button"
                    title="删除机位"
                    onClick={() => handleDeleteCamera(cam.id)}
                    className="rounded-[2px] p-0.5 text-[#777777] hover:text-[#C95252]"
                  >
                    <Trash2 className="h-3 w-3" strokeWidth={1.5} />
                  </button>
                )}
              </div>
            );
          })}
        </div>

        {/* 当前机位精调 */}
        <div className="space-y-1.5 pt-1">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[#999999]">机位名称</span>
            <input
              type="text"
              value={activeCamera.label}
              onChange={(e) => handleUpdateCamera(activeCamera.id, { label: e.target.value })}
              className="h-6 w-36 rounded-[3px] border border-[#3F3F3F] bg-[#161616] px-2 text-[11px] text-[#E4E4E4] outline-none"
            />
          </div>
          <label className="flex items-center justify-between gap-2">
            <span className="text-[#999999]">中心 X</span>
            <div className="flex items-center gap-1.5">
              <input
                type="range"
                min={0.1}
                max={0.9}
                step={0.01}
                value={activeCamera.x}
                onChange={(e) => handleUpdateCamera(activeCamera.id, { x: Number(e.target.value) })}
                className="w-24 accent-[#A3A3A3]"
              />
              <span className="w-10 text-right font-mono tabular-nums text-[10px] text-[#999999]">
                {activeCamera.x.toFixed(2)}
              </span>
            </div>
          </label>
          <label className="flex items-center justify-between gap-2">
            <span className="text-[#999999]">中心 Y</span>
            <div className="flex items-center gap-1.5">
              <input
                type="range"
                min={0.1}
                max={0.9}
                step={0.01}
                value={activeCamera.y}
                onChange={(e) => handleUpdateCamera(activeCamera.id, { y: Number(e.target.value) })}
                className="w-24 accent-[#A3A3A3]"
              />
              <span className="w-10 text-right font-mono tabular-nums text-[10px] text-[#999999]">
                {activeCamera.y.toFixed(2)}
              </span>
            </div>
          </label>
          <label className="flex items-center justify-between gap-2">
            <span className="text-[#999999]">变焦倍率</span>
            <div className="flex items-center gap-1.5">
              <input
                type="range"
                min={0.6}
                max={2.4}
                step={0.02}
                value={activeCamera.zoom}
                onChange={(e) =>
                  handleUpdateCamera(activeCamera.id, { zoom: Number(e.target.value) })
                }
                className="w-24 accent-[#A3A3A3]"
              />
              <span className="w-10 text-right font-mono tabular-nums text-[10px] text-[#999999]">
                {activeCamera.zoom.toFixed(2)}x
              </span>
            </div>
          </label>
        </div>

        {/* 自动跟焦设置 */}
        <div className="space-y-1.5 border-t border-[#2A2A2A] pt-2">
          <label className="flex items-center justify-between">
            <span className="text-[#999999]">自动跟焦当前说话人</span>
            <input
              type="checkbox"
              checked={stage.auto_focus_speaker}
              onChange={(e) => updateStage({ auto_focus_speaker: e.target.checked })}
              className="accent-[#A3A3A3]"
            />
          </label>
          <label className="flex items-center justify-between gap-2">
            <span className="text-[#999999]">跟焦推近倍率</span>
            <div className="flex items-center gap-1.5">
              <input
                type="range"
                min={1.0}
                max={1.8}
                step={0.02}
                value={stage.auto_focus_zoom}
                onChange={(e) =>
                  updateStage({ auto_focus_zoom: Number(e.target.value) }, { mergeKey: "af-zoom" })
                }
                className="w-24 accent-[#A3A3A3]"
              />
              <span className="w-10 text-right font-mono tabular-nums text-[10px] text-[#999999]">
                {stage.auto_focus_zoom.toFixed(2)}x
              </span>
            </div>
          </label>
          <label className="flex items-center justify-between gap-2">
            <span className="text-[#999999]">默认运镜时长</span>
            <div className="flex items-center gap-1.5">
              <input
                type="range"
                min={0}
                max={1.5}
                step={0.05}
                value={stage.default_transition_sec}
                onChange={(e) =>
                  updateStage(
                    { default_transition_sec: Number(e.target.value) },
                    { mergeKey: "trans-sec" },
                  )
                }
                className="w-24 accent-[#A3A3A3]"
              />
              <span className="w-10 text-right font-mono tabular-nums text-[10px] text-[#999999]">
                {stage.default_transition_sec.toFixed(2)}s
              </span>
            </div>
          </label>
        </div>
      </section>

      {/* 2. 内置与自定义舞台模板库 */}
      <section className="space-y-2 border-b border-[#2E2E2E] py-3">
        <div className="text-[11px] font-medium uppercase tracking-wide text-[#999999]">
          舞台模板库
        </div>
        <div className="space-y-1.5">
          {presets.map((preset) => {
            const isCurrent = stage.template_id === preset.preset_id;
            return (
              <div
                key={preset.preset_id}
                className={`rounded-[3px] border p-2 ${
                  isCurrent ? "border-[#525252] bg-[#2B2B2B]" : "border-[#2A2A2A] bg-[#1A1A1A]"
                }`}
              >
                <div className="flex items-center justify-between gap-1.5">
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5">
                      <span className="truncate font-medium text-[#E4E4E4]">{preset.name}</span>
                      <span className="rounded-[2px] bg-[#262626] px-1 py-0.5 text-[9px] text-[#888888]">
                        {preset.builtin ? "内置" : "自定义"}
                      </span>
                    </div>
                    {preset.description && (
                      <p className="mt-0.5 text-[10px] leading-snug text-[#888888]">
                        {preset.description}
                      </p>
                    )}
                  </div>
                  <div className="flex shrink-0 items-center gap-1">
                    <button
                      type="button"
                      onClick={() => applyStageTemplate(preset.stage, stage.aspect_ratio)}
                      className="h-6 rounded-[3px] border border-[#3F3F3F] bg-[#2A2A2A] px-2 text-[10px] text-[#E4E4E4] hover:bg-[#383838]"
                    >
                      套用
                    </button>
                    {!preset.builtin && (
                      <button
                        type="button"
                        title="删除自定义模板"
                        onClick={() => void handleDeletePreset(preset)}
                        className="rounded-[3px] p-1 text-[#888888] hover:bg-[#333333] hover:text-[#C95252]"
                      >
                        <Trash2 className="h-3 w-3" strokeWidth={1.5} />
                      </button>
                    )}
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* 3. 另存为自定义模板 */}
      <section className="space-y-2 border-b border-[#2E2E2E] py-3">
        <div className="text-[11px] font-medium uppercase tracking-wide text-[#999999]">
          另存当前舞台为全局模板
        </div>
        <input
          type="text"
          value={presetName}
          onChange={(e) => setPresetName(e.target.value)}
          placeholder="模板名称（如：双人深夜播客）"
          className="h-7 w-full rounded-[3px] border border-[#3F3F3F] bg-[#161616] px-2 text-[11px] text-[#E4E4E4] outline-none placeholder:text-[#666666]"
        />
        <input
          type="text"
          value={presetDesc}
          onChange={(e) => setPresetDesc(e.target.value)}
          placeholder="可选说明"
          className="h-7 w-full rounded-[3px] border border-[#3F3F3F] bg-[#161616] px-2 text-[11px] text-[#E4E4E4] outline-none placeholder:text-[#666666]"
        />
        <label className="flex items-center justify-between text-[10px] text-[#999999]">
          <span>抽离当前项目角色为通用槽位（跨项目复用）</span>
          <input
            type="checkbox"
            checked={detachSpeakers}
            onChange={(e) => setDetachSpeakers(e.target.checked)}
            className="accent-[#A3A3A3]"
          />
        </label>
        <button
          type="button"
          disabled={savingPreset}
          onClick={() => void handleSaveAsPreset()}
          className="flex h-7 w-full items-center justify-center gap-1.5 rounded-[3px] border border-[#3F3F3F] bg-[#2A2A2A] text-[11px] text-[#E4E4E4] hover:bg-[#333333] disabled:opacity-50"
        >
          <Save className="h-3.5 w-3.5" strokeWidth={1.5} />
          <span>{savingPreset ? "保存中…" : "保存为跨项目模板"}</span>
        </button>
      </section>

      {/* 4. JSON 导入导出 */}
      <section className="space-y-2 py-3">
        <div className="text-[11px] font-medium uppercase tracking-wide text-[#999999]">
          配置文件导入 / 导出
        </div>
        <div className="grid grid-cols-2 gap-1.5">
          <button
            type="button"
            onClick={handleExportJson}
            className="flex h-7 items-center justify-center gap-1 rounded-[3px] border border-[#3F3F3F] bg-[#2A2A2A] text-[11px] text-[#E4E4E4] hover:bg-[#333333]"
          >
            <Download className="h-3.5 w-3.5" strokeWidth={1.5} />
            <span>导出 JSON</span>
          </button>
          <button
            type="button"
            onClick={() => importInputRef.current?.click()}
            className="flex h-7 items-center justify-center gap-1 rounded-[3px] border border-[#3F3F3F] bg-[#2A2A2A] text-[11px] text-[#E4E4E4] hover:bg-[#333333]"
          >
            <Upload className="h-3.5 w-3.5" strokeWidth={1.5} />
            <span>导入 JSON</span>
          </button>
          <input
            ref={importInputRef}
            type="file"
            accept=".json,application/json"
            onChange={(e) => void handleImportJson(e)}
            className="hidden"
          />
        </div>
        {statusMessage && (
          <div className="rounded-[3px] border border-[#333333] bg-[#181818] px-2 py-1 text-[10px] text-[#CCCCCC]">
            {statusMessage}
          </div>
        )}
      </section>
    </div>
  );
};
