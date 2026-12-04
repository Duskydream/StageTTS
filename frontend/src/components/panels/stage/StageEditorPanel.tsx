import { Camera, FolderOpen, Layers, type LucideIcon, Sliders } from "lucide-react";
import type React from "react";
import { useCallback, useEffect, useState } from "react";
import { fetchStageAssets, fetchStagePresets } from "../../../services/avatarApi";
import { BUILTIN_STAGE_PRESETS, createDefaultStageForProject } from "../../../stage/stageTemplates";
import { useProjectStore } from "../../../store/useProjectStore";
import type { StageAssetsResponse, StagePreset } from "../../../types/script";
import { StageAssetsTab } from "./StageAssetsTab";
import { StageLayersTab } from "./StageLayersTab";
import { StagePresetsTab } from "./StagePresetsTab";
import { StagePropertiesTab } from "./StagePropertiesTab";

type StageSubTab = "layers" | "properties" | "presets" | "assets";

const EMPTY_ASSETS: StageAssetsResponse = {
  live2d: [],
  sprites: [],
  media: [],
  builtin_props: [],
};

/**
 * 右侧停靠面板「舞台」编辑器：
 * 提供「图层 / 属性 / 机位模板 / 资产库」4 个紧凑子页签，全部修改纳入统一撤销/重做闭环。
 */
export const StageEditorPanel: React.FC = () => {
  const script = useProjectStore((s) => s.script);
  const ensureStageInitialized = useProjectStore((s) => s.ensureStageInitialized);
  const selectedLayerId = useProjectStore((s) => s.selectedStageLayerId);
  const previewMode = useProjectStore((s) => s.previewMode);
  const setPreviewMode = useProjectStore((s) => s.setPreviewMode);

  const [subTab, setSubTab] = useState<StageSubTab>("layers");
  const [assets, setAssets] = useState<StageAssetsResponse>(EMPTY_ASSETS);
  const [presets, setPresets] = useState<StagePreset[]>(BUILTIN_STAGE_PRESETS);

  const projectId = script?.project_id ?? null;

  useEffect(() => {
    if (script && !script.stage) {
      ensureStageInitialized();
    }
  }, [script, ensureStageInitialized]);

  const refreshAssets = useCallback(async () => {
    try {
      const data = await fetchStageAssets(projectId);
      setAssets(data);
    } catch {
      /* 离线时保留已有缓存 */
    }
  }, [projectId]);

  const refreshPresets = useCallback(async () => {
    try {
      const list = await fetchStagePresets();
      if (list.length > 0) {
        setPresets(list);
      }
    } catch {
      setPresets(BUILTIN_STAGE_PRESETS);
    }
  }, []);

  useEffect(() => {
    void refreshAssets();
    void refreshPresets();
  }, [refreshAssets, refreshPresets]);

  if (!script) {
    return (
      <div className="flex h-full items-center justify-center px-4 text-center text-[11px] text-[#777777]">
        打开项目后即可在此自定义 2.5D 虚拟舞台
      </div>
    );
  }

  const stage = script.stage ?? createDefaultStageForProject(script);

  const tabs: Array<{
    id: StageSubTab;
    label: string;
    icon: LucideIcon;
  }> = [
    { id: "layers", label: "图层", icon: Layers },
    { id: "properties", label: "属性", icon: Sliders },
    { id: "presets", label: "机位模板", icon: Camera },
    { id: "assets", label: "资产库", icon: FolderOpen },
  ];

  return (
    <div className="flex h-full min-h-0 flex-col bg-[#212121]">
      {/* 若用户仍在原视频预览模式，提供极简一键切换提示 */}
      {previewMode !== "stage" && (
        <div className="flex items-center justify-between border-b border-[#2E2E2E] bg-[#1A1A1A] px-2.5 py-1.5 text-[10px] text-[#999999]">
          <span>当前主画布为原视频预览</span>
          <button
            type="button"
            onClick={() => setPreviewMode("stage")}
            className="rounded-[3px] border border-[#3F3F3F] bg-[#2A2A2A] px-2 py-0.5 text-[#E4E4E4] hover:bg-[#333333]"
          >
            切到舞台预览
          </button>
        </div>
      )}

      {/* 4 个紧凑子页签 */}
      <div className="grid shrink-0 grid-cols-4 gap-0.5 border-b border-[#2E2E2E] bg-[#1A1A1A] p-1">
        {tabs.map((tab) => {
          const Icon = tab.icon;
          const active = subTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => setSubTab(tab.id)}
              className={`flex h-6 items-center justify-center gap-1 rounded-[3px] text-[10px] transition-colors ${
                active
                  ? "border border-[#3F3F3F] bg-[#303030] font-medium text-[#E4E4E4]"
                  : "border border-transparent text-[#999999] hover:bg-[#262626] hover:text-[#E4E4E4]"
              }`}
            >
              <Icon className="h-3 w-3 shrink-0" strokeWidth={1.5} />
              <span className="truncate">{tab.label}</span>
              {tab.id === "properties" && selectedLayerId && !active && (
                <span className="h-1.5 w-1.5 rounded-full bg-[#A3A3A3]" />
              )}
            </button>
          );
        })}
      </div>

      {/* 子页签正文 */}
      <div className="min-h-0 flex-1 overflow-hidden">
        {subTab === "layers" && (
          <StageLayersTab
            stage={stage}
            script={script}
            onJumpToProperties={() => setSubTab("properties")}
          />
        )}
        {subTab === "properties" && (
          <StagePropertiesTab
            stage={stage}
            script={script}
            assets={assets}
            onRefreshAssets={refreshAssets}
          />
        )}
        {subTab === "presets" && (
          <StagePresetsTab
            stage={stage}
            projectId={script.project_id}
            presets={presets}
            onRefreshPresets={refreshPresets}
          />
        )}
        {subTab === "assets" && (
          <StageAssetsTab
            stage={stage}
            script={script}
            assets={assets}
            onRefreshAssets={refreshAssets}
          />
        )}
      </div>
    </div>
  );
};
