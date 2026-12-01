import type React from "react";
import { useCallback, useEffect, useRef, useState } from "react";

interface ResizableSplitProps {
  direction: "horizontal" | "vertical";
  initialSize: number;
  minSize?: number;
  maxSize?: number;
  storageKey?: string;
  first: React.ReactNode;
  second: React.ReactNode;
  className?: string;
}

function readStoredSize(
  storageKey: string | undefined,
  fallback: number,
  minSize: number,
  maxSize: number,
): number {
  if (!storageKey) return fallback;
  try {
    const raw = window.localStorage.getItem(`stagetts:${storageKey}`);
    const parsed = raw ? Number(raw) : Number.NaN;
    if (Number.isFinite(parsed)) {
      return Math.max(minSize, Math.min(maxSize, parsed));
    }
  } catch {
    // ignore storage errors
  }
  return fallback;
}

/**
 * 2px #121212 暗槽面板分隔容器（若隐若现、无亮线网格感，支持双击复位与布局持久化）。
 */
export const ResizableSplit: React.FC<ResizableSplitProps> = ({
  direction,
  initialSize,
  minSize = 15,
  maxSize = 85,
  storageKey,
  first,
  second,
  className = "",
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState<number>(() =>
    readStoredSize(storageKey, initialSize, minSize, maxSize),
  );
  const sizeRef = useRef(size);
  sizeRef.current = size;
  const [isDragging, setIsDragging] = useState(false);

  const persistSize = useCallback(
    (next: number) => {
      if (!storageKey) return;
      try {
        window.localStorage.setItem(`stagetts:${storageKey}`, next.toFixed(2));
      } catch {
        // ignore storage errors
      }
    },
    [storageKey],
  );

  useEffect(() => {
    setSize(readStoredSize(storageKey, initialSize, minSize, maxSize));
  }, [storageKey, initialSize, minSize, maxSize]);

  const handlePointerMove = useCallback(
    (event: PointerEvent) => {
      const el = containerRef.current;
      if (!el) {
        return;
      }
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) {
        return;
      }
      const rawPercent =
        direction === "horizontal"
          ? ((event.clientX - rect.left) / rect.width) * 100
          : ((event.clientY - rect.top) / rect.height) * 100;
      const clamped = Math.max(minSize, Math.min(maxSize, rawPercent));
      sizeRef.current = clamped;
      setSize(clamped);
    },
    [direction, maxSize, minSize],
  );

  useEffect(() => {
    if (!isDragging) {
      return;
    }
    const handleUp = () => {
      setIsDragging(false);
      document.body.style.userSelect = "";
      persistSize(sizeRef.current);
    };
    document.body.style.userSelect = "none";
    window.addEventListener("pointermove", handlePointerMove);
    window.addEventListener("pointerup", handleUp);
    window.addEventListener("pointercancel", handleUp);
    window.addEventListener("blur", handleUp);
    return () => {
      document.body.style.userSelect = "";
      window.removeEventListener("pointermove", handlePointerMove);
      window.removeEventListener("pointerup", handleUp);
      window.removeEventListener("pointercancel", handleUp);
      window.removeEventListener("blur", handleUp);
    };
  }, [handlePointerMove, isDragging, persistSize]);

  const isHorizontal = direction === "horizontal";

  return (
    <div
      ref={containerRef}
      className={`flex min-h-0 min-w-0 bg-[#121212] ${
        isHorizontal ? "flex-row" : "flex-col"
      } ${className}`}
    >
      <div
        style={isHorizontal ? { width: `${size}%` } : { height: `${size}%` }}
        className="min-h-0 min-w-0 shrink-0"
      >
        {first}
      </div>

      <div
        role="separator"
        aria-orientation={isHorizontal ? "vertical" : "horizontal"}
        title="拖拽调整面板大小 · 双击恢复默认"
        onPointerDown={(e) => {
          if (e.button !== 0) return;
          e.preventDefault();
          setIsDragging(true);
        }}
        onDoubleClick={() => {
          sizeRef.current = initialSize;
          setSize(initialSize);
          persistSize(initialSize);
        }}
        className={`relative shrink-0 transition-colors after:absolute after:z-10 after:content-[''] ${
          isHorizontal
            ? "w-[2px] cursor-col-resize after:inset-y-0 after:-left-[3px] after:-right-[3px]"
            : "h-[2px] cursor-row-resize after:inset-x-0 after:-top-[3px] after:-bottom-[3px]"
        } ${isDragging ? "bg-[#2C2C2C]" : "bg-[#121212] hover:bg-[#242424]"}`}
      />

      <div className="min-h-0 min-w-0 flex-1">{second}</div>
    </div>
  );
};
