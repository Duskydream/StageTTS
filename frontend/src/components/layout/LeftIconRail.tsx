import { Activity, Film, Home, Users } from "lucide-react";
import type React from "react";
import { useProjectStore } from "../../store/useProjectStore";
import { useWorkflowStore } from "../../store/useWorkflowStore";
import { confirmAction } from "../modals/ConfirmDialog";

/**
 * 左侧 40px 停靠竖向图标栏（#222222 哑光面板，无边框）。
 */
export const LeftIconRail: React.FC = () => {
  const script = useProjectStore((s) => s.script);
  const isDirty = useProjectStore((s) => s.isDirty);
  const isExporting = useProjectStore((s) => s.isExporting);
  const closeProject = useProjectStore((s) => s.closeProject);

  const leftDrawer = useWorkflowStore((s) => s.leftDrawer);
  const isPipelineRunning = useWorkflowStore((s) => s.isPipelineRunning);
  const toggleLeftDrawer = useWorkflowStore((s) => s.toggleLeftDrawer);

  if (!script) {
    return null;
  }

  return (
    <aside className="flex w-10 shrink-0 flex-col items-center justify-between bg-[#222222] py-2">
      <div className="flex flex-col items-center gap-1.5">
        <button
          type="button"
          title="角色与情绪音色"
          onClick={() => toggleLeftDrawer("characters")}
          className={`flex h-7 w-7 items-center justify-center rounded-[4px] transition-colors ${
            leftDrawer === "characters"
              ? "bg-[#333333] text-[#FFFFFF]"
              : "text-secondary hover:bg-[#2C2C2C] hover:text-primary"
          }`}
        >
          <Users className="h-4 w-4" strokeWidth={1.5} />
        </button>

        <button
          type="button"
          title="项目媒体素材"
          onClick={() => toggleLeftDrawer("media")}
          className={`flex h-7 w-7 items-center justify-center rounded-[4px] transition-colors ${
            leftDrawer === "media"
              ? "bg-[#333333] text-[#FFFFFF]"
              : "text-secondary hover:bg-[#2C2C2C] hover:text-primary"
          }`}
        >
          <Film className="h-4 w-4" strokeWidth={1.5} />
        </button>

        <button
          type="button"
          title="质量看板（切分/时长/音频健康）"
          onClick={() => toggleLeftDrawer("quality")}
          className={`flex h-7 w-7 items-center justify-center rounded-[4px] transition-colors ${
            leftDrawer === "quality"
              ? "bg-[#333333] text-[#FFFFFF]"
              : "text-secondary hover:bg-[#2C2C2C] hover:text-primary"
          }`}
        >
          <Activity className="h-4 w-4" strokeWidth={1.5} />
        </button>
      </div>

      <button
        type="button"
        title="返回首页（关闭当前项目）"
        onClick={async () => {
          if (isExporting || isPipelineRunning) {
            const ok = await confirmAction({
              title: "当前有后台任务正在运行",
              message: isExporting
                ? "正在导出成片，现在返回首页可能会中断当前视图反馈。确定要返回首页吗？"
                : "管线任务正在运行中，返回首页不会中止后端任务。确定要关闭当前项目视图吗？",
              confirmLabel: "返回首页",
              tone: "danger",
            });
            if (!ok) return;
          } else if (isDirty) {
            const ok = await confirmAction({
              title: "放弃未保存更改？",
              message: "当前项目有未保存的编辑记录，返回首页将丢弃本次未保存更改。",
              confirmLabel: "返回首页",
              tone: "danger",
            });
            if (!ok) return;
          }
          closeProject();
        }}
        className="flex h-7 w-7 items-center justify-center rounded-[4px] text-secondary transition-colors hover:bg-[#2C2C2C] hover:text-primary"
      >
        <Home className="h-4 w-4" strokeWidth={1.5} />
      </button>
    </aside>
  );
};
