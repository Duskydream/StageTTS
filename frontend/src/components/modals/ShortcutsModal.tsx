import { Keyboard, X } from "lucide-react";
import type React from "react";
import { useEffect, useRef } from "react";
import { createPortal } from "react-dom";
import { create } from "zustand";

interface ShortcutsModalState {
  open: boolean;
  setOpen: (open: boolean) => void;
  toggle: () => void;
}

export const useShortcutsModal = create<ShortcutsModalState>((set) => ({
  open: false,
  setOpen: (open) => set({ open }),
  toggle: () => set((state) => ({ open: !state.open })),
}));

const SHORTCUT_GROUPS: Array<{
  title: string;
  items: Array<{ keys: string[]; desc: string }>;
}> = [
  {
    title: "播放与对比",
    items: [
      { keys: ["Space"], desc: "播放 / 暂停" },
      { keys: ["←", "→"], desc: "切换上一句 / 下一句并滚动定位" },
      { keys: ["A"], desc: "快速 A/B 切换配音与原声对比" },
      { keys: ["L"], desc: "开启 / 关闭单句循环播放" },
    ],
  },
  {
    title: "剪辑与选区",
    items: [
      { keys: ["B"], desc: "在播放头位置分割选中片段" },
      { keys: ["I", "O"], desc: "以播放头设置配音选区起点 / 终点" },
      { keys: ["Delete"], desc: "删除当前选中片段" },
      { keys: ["Ctrl", "Enter"], desc: "台词框内快速重配本句 / 发送 AI 指令" },
      { keys: ["Ctrl", "S"], desc: "保存剧本至后端" },
      { keys: ["Ctrl", "Z"], desc: "撤销上一步修改（Shift+Z / Y 重做）" },
    ],
  },
  {
    title: "时间轴操作",
    items: [
      { keys: ["=", "-"], desc: "放大 / 缩小时间轴" },
      { keys: ["Ctrl", "滚轮"], desc: "以指针为中心缩放时间轴" },
      { keys: ["滚轮 / 中键拖拽"], desc: "横向滚动或拖动画布平移（支持 Alt+左键）" },
      { keys: ["Shift", "拖拽"], desc: "拖动片段或边缘时临时关闭磁吸" },
      { keys: ["Ctrl", "拖边缘"], desc: "联动修剪相邻片段共享边界（Rolling Edit）" },
      { keys: ["Shift / Ctrl", "点击"], desc: "连选 / 复选多个片段进行批量操作" },
      { keys: ["右键片段"], desc: "打开片段快捷操作菜单" },
      { keys: ["?"], desc: "打开 / 关闭快捷键速查" },
    ],
  },
];

/**
 * 哑光暗灰快捷键速查面板（按 ? 或点顶栏键盘图标打开）。
 */
export const ShortcutsModal: React.FC = () => {
  const open = useShortcutsModal((s) => s.open);
  const setOpen = useShortcutsModal((s) => s.setOpen);
  const dialogRef = useRef<HTMLDialogElement>(null);
  const backdropDownRef = useRef(false);

  useEffect(() => {
    const el = dialogRef.current;
    if (!el || !open) return;
    if (!el.open) el.showModal();
    return () => {
      if (el.open) el.close();
    };
  }, [open]);

  if (!open) return null;

  return createPortal(
    <dialog
      ref={dialogRef}
      onPointerDown={(e) => {
        backdropDownRef.current = e.target === dialogRef.current;
      }}
      onClick={(e) => {
        const shouldClose = backdropDownRef.current && e.target === dialogRef.current;
        backdropDownRef.current = false;
        if (shouldClose) setOpen(false);
      }}
      onCancel={(e) => {
        e.preventDefault();
        setOpen(false);
      }}
      onClose={() => setOpen(false)}
      aria-labelledby="shortcuts-modal-title"
      className="m-auto w-[min(560px,calc(100vw-32px))] max-h-[calc(100vh-32px)] overflow-y-auto rounded-[4px] border border-white/[0.1] bg-[#222222] p-0 text-[12px] text-primary shadow-2xl backdrop:bg-black/65"
    >
      <div className="flex h-9 items-center justify-between border-b border-white/[0.06] bg-[#1C1C1C] px-4">
        <h2 id="shortcuts-modal-title" className="flex items-center gap-2 text-[13px] font-medium">
          <Keyboard className="h-4 w-4 text-secondary" strokeWidth={1.5} />
          <span>快捷键与时间轴手势</span>
        </h2>
        <button
          type="button"
          aria-label="关闭快捷键面板"
          onClick={() => setOpen(false)}
          className="flex h-6 w-6 items-center justify-center rounded-[4px] text-secondary hover:bg-[#333333] hover:text-primary"
        >
          <X className="h-3.5 w-3.5" strokeWidth={1.5} />
        </button>
      </div>

      <div className="space-y-4 p-4">
        {SHORTCUT_GROUPS.map((group) => (
          <section key={group.title} className="space-y-1.5">
            <h3 className="text-[11px] font-medium text-muted">{group.title}</h3>
            <div className="divide-y divide-white/[0.05] rounded-[4px] border border-white/[0.06] bg-[#181818]">
              {group.items.map((item) => (
                <div
                  key={item.desc}
                  className="flex items-center justify-between gap-3 px-3 py-1.5 text-[11px]"
                >
                  <span className="text-secondary">{item.desc}</span>
                  <span className="flex shrink-0 items-center gap-1">
                    {item.keys.map((key) => (
                      <kbd
                        key={key}
                        className="rounded-[3px] border border-white/[0.12] bg-[#262626] px-1.5 py-0.5 font-mono text-[10px] text-primary"
                      >
                        {key}
                      </kbd>
                    ))}
                  </span>
                </div>
              ))}
            </div>
          </section>
        ))}
      </div>
    </dialog>,
    document.body,
  );
};
