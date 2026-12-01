import { AlertTriangle } from "lucide-react";
import type React from "react";
import { useEffect, useRef } from "react";
import { createPortal } from "react-dom";
import { create } from "zustand";

export interface ConfirmOptions {
  title: string;
  message: string;
  confirmLabel?: string;
  cancelLabel?: string;
  tone?: "primary" | "danger";
}

interface PendingConfirm extends ConfirmOptions {
  resolve: (accepted: boolean) => void;
}

interface ConfirmStoreState {
  current: PendingConfirm | null;
  open: (options: ConfirmOptions) => Promise<boolean>;
  close: (accepted: boolean) => void;
}

const useConfirmStore = create<ConfirmStoreState>((set, get) => ({
  current: null,
  open: (options) =>
    new Promise<boolean>((resolve) => {
      const existing = get().current;
      if (existing) {
        existing.resolve(false);
      }
      set({ current: { ...options, resolve } });
    }),
  close: (accepted) => {
    const existing = get().current;
    if (existing) {
      set({ current: null });
      existing.resolve(accepted);
    }
  },
}));

/**
 * 统一暗色哑光确认弹窗，替代浏览器原生 window.confirm。
 */
export function confirmAction(options: ConfirmOptions): Promise<boolean> {
  return useConfirmStore.getState().open(options);
}

export const ConfirmDialogHost: React.FC = () => {
  const current = useConfirmStore((s) => s.current);
  const close = useConfirmStore((s) => s.close);
  const dialogRef = useRef<HTMLDialogElement>(null);
  const backdropDownRef = useRef(false);
  const cancelBtnRef = useRef<HTMLButtonElement>(null);
  const confirmBtnRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    return () => {
      useConfirmStore.getState().close(false);
    };
  }, []);

  useEffect(() => {
    const el = dialogRef.current;
    if (!el || !current) return;
    if (!el.open) el.showModal();
    if (current.tone === "danger") {
      cancelBtnRef.current?.focus();
    } else {
      confirmBtnRef.current?.focus();
    }
    return () => {
      if (el.open) el.close();
    };
  }, [current]);

  if (!current) {
    return null;
  }

  const isDanger = current.tone === "danger";

  return createPortal(
    <dialog
      ref={dialogRef}
      onPointerDown={(e) => {
        backdropDownRef.current = e.target === dialogRef.current;
      }}
      onClick={(e) => {
        const shouldClose = backdropDownRef.current && e.target === dialogRef.current;
        backdropDownRef.current = false;
        if (shouldClose) close(false);
      }}
      onCancel={(e) => {
        e.preventDefault();
        close(false);
      }}
      onClose={() => close(false)}
      aria-labelledby="confirm-dialog-title"
      className="m-auto w-[min(400px,calc(100vw-32px))] rounded-[4px] border border-white/[0.1] bg-[#222222] p-0 text-[12px] text-primary shadow-2xl backdrop:bg-black/65"
    >
      <div className="flex items-center gap-2 border-b border-white/[0.06] bg-[#1C1C1C] px-4 py-2.5">
        <AlertTriangle
          className={`h-4 w-4 shrink-0 ${isDanger ? "text-status-error" : "text-status-warning"}`}
          strokeWidth={1.6}
        />
        <h2 id="confirm-dialog-title" className="text-[13px] font-medium text-primary">
          {current.title}
        </h2>
      </div>
      <div className="px-4 py-3.5 text-[12px] leading-relaxed text-secondary">
        {current.message}
      </div>
      <div className="flex justify-end gap-2 border-t border-white/[0.06] bg-[#1C1C1C] px-4 py-2.5">
        <button
          ref={cancelBtnRef}
          type="button"
          onClick={() => close(false)}
          className="h-7 rounded-[4px] border border-white/[0.08] bg-[#2C2C2C] px-3 text-[12px] text-secondary transition-colors hover:bg-[#363636] hover:text-primary"
        >
          {current.cancelLabel ?? "取消"}
        </button>
        <button
          ref={confirmBtnRef}
          type="button"
          onClick={() => close(true)}
          className={`h-7 rounded-[4px] px-3.5 text-[12px] font-medium text-white transition-colors ${
            isDanger ? "bg-[#A84242] hover:bg-[#B94C4C]" : "bg-[#3A6EA5] hover:bg-[#467DB8]"
          }`}
        >
          {current.confirmLabel ?? "确定"}
        </button>
      </div>
    </dialog>,
    document.body,
  );
};
