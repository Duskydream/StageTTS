import {
  Crosshair,
  GitMerge,
  Mic,
  Scissors,
  ScissorsLineDashed,
  Trash2,
  Volume2,
} from "lucide-react";
import type React from "react";
import { useEffect, useRef } from "react";
import { createPortal } from "react-dom";
import type { Segment } from "../../types/script";

export interface ClipContextMenuProps {
  x: number;
  y: number;
  segment: Segment;
  editsDisabled: boolean;
  onClose: () => void;
  onFocus: () => void;
  onResynthesize: () => void;
  onSplit: () => void;
  onMergeNext: () => void;
  onToggleKeepOriginal: () => void;
  onSetDubbingRange: () => void;
  onDelete: () => void;
}

/**
 * 时间轴片段右键菜单（哑光深灰单色 NLE 风格，自动贴边防溢出）。
 */
export const ClipContextMenu: React.FC<ClipContextMenuProps> = ({
  x,
  y,
  segment,
  editsDisabled,
  onClose,
  onFocus,
  onResynthesize,
  onSplit,
  onMergeNext,
  onToggleKeepOriginal,
  onSetDubbingRange,
  onDelete,
}) => {
  const menuRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const onPointerDown = (e: PointerEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        onClose();
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("pointerdown", onPointerDown, true);
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("scroll", onClose, true);
    return () => {
      window.removeEventListener("pointerdown", onPointerDown, true);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("scroll", onClose, true);
    };
  }, [onClose]);

  const menuWidth = 176;
  const menuHeight = 264;
  const left = Math.max(8, Math.min(x, window.innerWidth - menuWidth - 8));
  const top = Math.max(8, Math.min(y, window.innerHeight - menuHeight - 8));
  const canSplit = !editsDisabled && segment.end - segment.start >= 0.4;

  const itemCls =
    "flex w-full items-center gap-2 rounded-[3px] px-2.5 py-1.5 text-left text-[11px] text-primary transition-colors hover:bg-[#333333] disabled:opacity-40";

  return createPortal(
    <div
      ref={menuRef}
      role="menu"
      style={{ left: `${left}px`, top: `${top}px`, width: `${menuWidth}px` }}
      className="fixed z-50 rounded-[4px] border border-white/[0.1] bg-[#222222] p-1 text-[11px] shadow-xl"
    >
      <div className="mb-1 flex items-center justify-between border-b border-white/[0.06] px-2 pb-1 font-mono text-[10px] text-muted">
        <span>片段 #{segment.id}</span>
        <span>{(segment.end - segment.start).toFixed(2)}s</span>
      </div>

      <button
        type="button"
        role="menuitem"
        onClick={() => {
          onFocus();
          onClose();
        }}
        className={itemCls}
      >
        <Crosshair className="h-3.5 w-3.5 text-secondary" strokeWidth={1.5} />
        <span>聚焦并定位起点</span>
      </button>

      <button
        type="button"
        role="menuitem"
        disabled={editsDisabled || segment.keep_original}
        onClick={() => {
          onResynthesize();
          onClose();
        }}
        className={itemCls}
      >
        <Mic className="h-3.5 w-3.5 text-secondary" strokeWidth={1.5} />
        <span>重新配音本句</span>
      </button>

      <button
        type="button"
        role="menuitem"
        disabled={!canSplit}
        onClick={() => {
          onSplit();
          onClose();
        }}
        className={itemCls}
      >
        <Scissors className="h-3.5 w-3.5 text-secondary" strokeWidth={1.5} />
        <span>分割片段</span>
      </button>

      <button
        type="button"
        role="menuitem"
        disabled={editsDisabled}
        onClick={() => {
          onMergeNext();
          onClose();
        }}
        className={itemCls}
      >
        <GitMerge className="h-3.5 w-3.5 text-secondary" strokeWidth={1.5} />
        <span>与下一句合并</span>
      </button>

      <button
        type="button"
        role="menuitem"
        disabled={editsDisabled}
        onClick={() => {
          onToggleKeepOriginal();
          onClose();
        }}
        className={itemCls}
      >
        <Volume2 className="h-3.5 w-3.5 text-secondary" strokeWidth={1.5} />
        <span>{segment.keep_original ? "改为配音替换" : "标记保留原声"}</span>
      </button>

      <button
        type="button"
        role="menuitem"
        disabled={editsDisabled}
        onClick={() => {
          onSetDubbingRange();
          onClose();
        }}
        className={itemCls}
      >
        <ScissorsLineDashed className="h-3.5 w-3.5 text-[#4FA882]" strokeWidth={1.5} />
        <span>设为配音选区</span>
      </button>

      <div className="my-1 border-t border-white/[0.06]" />

      <button
        type="button"
        role="menuitem"
        disabled={editsDisabled}
        onClick={() => {
          onDelete();
          onClose();
        }}
        className="flex w-full items-center gap-2 rounded-[3px] px-2.5 py-1.5 text-left text-[11px] text-status-error transition-colors hover:bg-status-error/15 disabled:opacity-40"
      >
        <Trash2 className="h-3.5 w-3.5" strokeWidth={1.5} />
        <span>删除片段</span>
      </button>
    </div>,
    document.body,
  );
};
