import type React from "react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { projectLayerToScreen } from "../../stage/cameraMath";
import { type ResolvedCamera, clamp, resolveLayerTransform } from "../../stage/types";
import { useProjectStore } from "../../store/useProjectStore";
import type { StageConfig, StageLayer } from "../../types/script";

interface StageGizmoOverlayProps {
  stage: StageConfig;
  camera: ResolvedCamera;
  enabled: boolean;
  showGrid: boolean;
  snapEnabled: boolean;
}

interface LayerBox {
  layer: StageLayer;
  index: number;
  cx: number; // 0..1 screen norm
  cy: number; // 0..1 screen norm
  w: number; // 0..1 screen norm
  h: number; // 0..1 screen norm
  rotation: number;
  effectiveZoom: number;
}

interface SnapGuide {
  axis: "x" | "y";
  value: number; // 0..1
  label?: string;
}

interface ContextMenuState {
  x: number;
  y: number;
  layerId: string;
}

const SNAP_THRESHOLD = 0.015;
const SPATIAL_LAYER_TYPES = new Set<StageLayer["type"]>(["actor", "media_screen", "prop"]);

function computeLayerBox(
  layer: StageLayer,
  index: number,
  camera: ResolvedCamera,
  canvasWidth: number,
  canvasHeight: number,
): LayerBox {
  const transform = resolveLayerTransform(layer.transform);
  const isBackdrop = layer.type === "backdrop";
  const projected = projectLayerToScreen(transform, camera, canvasWidth, canvasHeight, isBackdrop);
  const cx = projected.screenX / Math.max(1, canvasWidth);
  const cy = projected.screenY / Math.max(1, canvasHeight);
  const zoomMult = projected.scaleMultiplier;

  let w = 0.28;
  let h = 0.45;
  if (layer.type === "media_screen") {
    w = (transform.width ?? 0.64) * transform.scale * zoomMult;
    h = (transform.height ?? 0.64) * transform.scale * zoomMult;
  } else if (layer.type === "prop") {
    w = (transform.width ?? 0.25) * transform.scale * zoomMult;
    h = (transform.height ?? 0.25) * transform.scale * zoomMult;
  } else if (layer.type === "actor") {
    w = 0.26 * transform.scale * zoomMult;
    h = 0.68 * transform.scale * zoomMult;
  } else if (layer.type === "backdrop") {
    w = 0.96;
    h = 0.96;
  }

  return {
    layer,
    index,
    cx,
    cy,
    w: clamp(w, 0.04, 1.8),
    h: clamp(h, 0.04, 1.8),
    rotation: transform.rotation,
    effectiveZoom: Math.max(0.2, zoomMult),
  };
}

function round3(v: number): number {
  return Math.round(v * 1000) / 1000;
}

function duplicateLayer(layer: StageLayer): StageLayer {
  const copy = JSON.parse(JSON.stringify(layer)) as StageLayer;
  const suffix = Math.random().toString(36).slice(2, 6);
  copy.id = `${layer.id}_${suffix}`;
  copy.name = `${layer.name} 副本`;
  copy.locked = false;
  if (copy.transform) {
    copy.transform = {
      ...copy.transform,
      x: round3(clamp((copy.transform.x ?? 0.5) + 0.04, -0.5, 1.5)),
      y: round3(clamp((copy.transform.y ?? 0.5) + 0.03, -0.5, 1.5)),
    };
  }
  return copy;
}

/**
 * 仅编辑期可见的画布 Gizmo 交互层（不写入 PixiJS 画布，不影响 MP4 导出）：
 * 支持点选、拖拽平移、四角等比缩放、顶部旋转手柄、中心/三分线对齐吸附、方向键微调与右键菜单。
 */
export const StageGizmoOverlay: React.FC<StageGizmoOverlayProps> = ({
  stage,
  camera,
  enabled,
  showGrid,
  snapEnabled,
}) => {
  const selectedLayerId = useProjectStore((s) => s.selectedStageLayerId);
  const selectStageLayer = useProjectStore((s) => s.selectStageLayer);
  const updateStageLayer = useProjectStore((s) => s.updateStageLayer);
  const setStageLayers = useProjectStore((s) => s.setStageLayers);
  const commitHistoryCheckpoint = useProjectStore((s) => s.commitHistoryCheckpoint);

  const overlayRef = useRef<HTMLDivElement | null>(null);
  const [snapGuides, setSnapGuides] = useState<SnapGuide[]>([]);
  const [hudReadout, setHudReadout] = useState<string | null>(null);
  const [contextMenu, setContextMenu] = useState<ContextMenuState | null>(null);

  const layerBoxes = useMemo<LayerBox[]>(() => {
    const W = Math.max(640, stage.width || 1920);
    const H = Math.max(640, stage.height || 1080);
    const boxes: LayerBox[] = [];
    stage.layers.forEach((layer, index) => {
      if (!layer.visible) return;
      if (SPATIAL_LAYER_TYPES.has(layer.type)) {
        boxes.push(computeLayerBox(layer, index, camera, W, H));
      }
    });
    return boxes;
  }, [stage.layers, stage.width, stage.height, camera]);

  const selectedBox = useMemo(
    () => layerBoxes.find((item) => item.layer.id === selectedLayerId) ?? null,
    [layerBoxes, selectedLayerId],
  );

  // 关闭右键菜单
  useEffect(() => {
    if (!contextMenu) return;
    const close = () => setContextMenu(null);
    window.addEventListener("pointerdown", close);
    window.addEventListener("blur", close);
    return () => {
      window.removeEventListener("pointerdown", close);
      window.removeEventListener("blur", close);
    };
  }, [contextMenu]);

  // 键盘微调（方向键、Shift 加速微调、Delete 删除图层、Escape 取消选中）
  useEffect(() => {
    if (!enabled || !selectedLayerId) {
      return;
    }
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      const tag = target?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target?.isContentEditable) {
        return;
      }
      const state = useProjectStore.getState();
      const curStage = state.script?.stage;
      if (!curStage) return;
      const layer = curStage.layers.find((item) => item.id === selectedLayerId);
      if (!layer) return;

      if (event.key === "Escape") {
        selectStageLayer(null);
        setContextMenu(null);
        return;
      }

      if (layer.locked) return;

      if (event.key === "Delete" || event.key === "Backspace") {
        // 仅在存在空间图层选中且未选中时间轴片段焦点时拦截 Delete
        if (SPATIAL_LAYER_TYPES.has(layer.type)) {
          event.preventDefault();
          event.stopPropagation();
          setStageLayers(curStage.layers.filter((item) => item.id !== layer.id));
          selectStageLayer(null);
        }
        return;
      }

      const step = event.shiftKey ? 0.02 : 0.005;
      let dx = 0;
      let dy = 0;
      if (event.key === "ArrowLeft") dx = -step;
      else if (event.key === "ArrowRight") dx = step;
      else if (event.key === "ArrowUp") dy = -step;
      else if (event.key === "ArrowDown") dy = step;
      else return;

      if (!SPATIAL_LAYER_TYPES.has(layer.type)) return;
      event.preventDefault();
      event.stopPropagation();
      const curT = resolveLayerTransform(layer.transform);
      updateStageLayer(
        layer.id,
        {
          transform: {
            ...curT,
            x: round3(clamp(curT.x + dx, -0.5, 1.5)),
            y: round3(clamp(curT.y + dy, -0.5, 1.5)),
          },
        },
        { mergeKey: `gizmo-nudge:${layer.id}` },
      );
    };

    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [enabled, selectedLayerId, selectStageLayer, setStageLayers, updateStageLayer]);

  const computeSnappedPosition = useCallback(
    (
      rawX: number,
      rawY: number,
      layerId: string,
      disableSnap: boolean,
    ): { x: number; y: number; guides: SnapGuide[] } => {
      if (!snapEnabled || disableSnap) {
        return { x: rawX, y: rawY, guides: [] };
      }
      const xTargets: Array<{ value: number; label?: string }> = [
        { value: 0.5, label: "中线" },
        { value: 1 / 3 },
        { value: 2 / 3 },
      ];
      const yTargets: Array<{ value: number; label?: string }> = [
        { value: 0.5, label: "中线" },
        { value: 1 / 3 },
        { value: 2 / 3 },
      ];
      for (const other of stage.layers) {
        if (other.id === layerId || !other.visible || !SPATIAL_LAYER_TYPES.has(other.type)) {
          continue;
        }
        const ot = resolveLayerTransform(other.transform);
        xTargets.push({ value: ot.x });
        yTargets.push({ value: ot.y });
      }

      let snappedX = rawX;
      let snappedY = rawY;
      const guides: SnapGuide[] = [];

      let bestXDist = SNAP_THRESHOLD;
      let bestXTarget: { value: number; label?: string } | null = null;
      for (const candidate of xTargets) {
        const dist = Math.abs(rawX - candidate.value);
        if (dist < bestXDist) {
          bestXDist = dist;
          bestXTarget = candidate;
        }
      }
      if (bestXTarget) {
        snappedX = bestXTarget.value;
        guides.push({ axis: "x", value: bestXTarget.value, label: bestXTarget.label });
      }

      let bestYDist = SNAP_THRESHOLD;
      let bestYTarget: { value: number; label?: string } | null = null;
      for (const candidate of yTargets) {
        const dist = Math.abs(rawY - candidate.value);
        if (dist < bestYDist) {
          bestYDist = dist;
          bestYTarget = candidate;
        }
      }
      if (bestYTarget) {
        snappedY = bestYTarget.value;
        guides.push({ axis: "y", value: bestYTarget.value, label: bestYTarget.label });
      }

      return { x: snappedX, y: snappedY, guides };
    },
    [snapEnabled, stage.layers],
  );

  const beginMoveDrag = (event: React.PointerEvent, box: LayerBox) => {
    if (event.button !== 0) return;
    event.stopPropagation();
    setContextMenu(null);
    selectStageLayer(box.layer.id);
    if (box.layer.locked) return;

    const host = overlayRef.current;
    if (!host) return;
    const rect = host.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const startClientX = event.clientX;
    const startClientY = event.clientY;
    const startTransform = resolveLayerTransform(box.layer.transform);
    let checkpointCommitted = false;

    const onMove = (moveEvent: PointerEvent) => {
      const dxPx = moveEvent.clientX - startClientX;
      const dyPx = moveEvent.clientY - startClientY;
      if (!checkpointCommitted && Math.hypot(dxPx, dyPx) < 2) {
        return;
      }
      if (!checkpointCommitted) {
        commitHistoryCheckpoint();
        checkpointCommitted = true;
      }
      const rawX = clamp(startTransform.x + dxPx / rect.width / box.effectiveZoom, -0.5, 1.5);
      const rawY = clamp(startTransform.y + dyPx / rect.height / box.effectiveZoom, -0.5, 1.5);
      const { x, y, guides } = computeSnappedPosition(rawX, rawY, box.layer.id, moveEvent.altKey);
      setSnapGuides(guides);
      setHudReadout(`X ${x.toFixed(3)} · Y ${y.toFixed(3)}`);
      updateStageLayer(
        box.layer.id,
        {
          transform: {
            ...startTransform,
            x: round3(x),
            y: round3(y),
          },
        },
        { skipHistory: true },
      );
    };

    const onUp = () => {
      setSnapGuides([]);
      setHudReadout(null);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };

    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
  };

  const beginScaleDrag = (event: React.PointerEvent, box: LayerBox) => {
    if (event.button !== 0 || box.layer.locked) return;
    event.stopPropagation();
    const host = overlayRef.current;
    if (!host) return;
    const rect = host.getBoundingClientRect();
    const centerPxX = rect.left + box.cx * rect.width;
    const centerPxY = rect.top + box.cy * rect.height;
    const startDist = Math.max(
      12,
      Math.hypot(event.clientX - centerPxX, event.clientY - centerPxY),
    );
    const startTransform = resolveLayerTransform(box.layer.transform);
    let checkpointCommitted = false;

    const onMove = (moveEvent: PointerEvent) => {
      const curDist = Math.max(
        8,
        Math.hypot(moveEvent.clientX - centerPxX, moveEvent.clientY - centerPxY),
      );
      if (!checkpointCommitted && Math.abs(curDist - startDist) < 2) {
        return;
      }
      if (!checkpointCommitted) {
        commitHistoryCheckpoint();
        checkpointCommitted = true;
      }
      const ratio = curDist / startDist;
      const nextScale = round3(clamp(startTransform.scale * ratio, 0.12, 4.0));
      setHudReadout(`缩放 ${Math.round(nextScale * 100)}%`);
      updateStageLayer(
        box.layer.id,
        {
          transform: {
            ...startTransform,
            scale: nextScale,
          },
        },
        { skipHistory: true },
      );
    };

    const onUp = () => {
      setHudReadout(null);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };

    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
  };

  const beginRotateDrag = (event: React.PointerEvent, box: LayerBox) => {
    if (event.button !== 0 || box.layer.locked) return;
    event.stopPropagation();
    const host = overlayRef.current;
    if (!host) return;
    const rect = host.getBoundingClientRect();
    const centerPxX = rect.left + box.cx * rect.width;
    const centerPxY = rect.top + box.cy * rect.height;
    const startTransform = resolveLayerTransform(box.layer.transform);
    const startAngle = Math.atan2(event.clientY - centerPxY, event.clientX - centerPxX);
    let checkpointCommitted = false;

    const onMove = (moveEvent: PointerEvent) => {
      const curAngle = Math.atan2(moveEvent.clientY - centerPxY, moveEvent.clientX - centerPxX);
      const deltaDeg = ((curAngle - startAngle) * 180) / Math.PI;
      if (!checkpointCommitted && Math.abs(deltaDeg) < 0.8) {
        return;
      }
      if (!checkpointCommitted) {
        commitHistoryCheckpoint();
        checkpointCommitted = true;
      }
      let nextRot = startTransform.rotation + deltaDeg;
      if (moveEvent.shiftKey) {
        nextRot = Math.round(nextRot / 15) * 15;
      }
      while (nextRot > 180) nextRot -= 360;
      while (nextRot < -180) nextRot += 360;
      const rounded = Math.round(nextRot * 10) / 10;
      setHudReadout(`旋转 ${rounded.toFixed(1)}°`);
      updateStageLayer(
        box.layer.id,
        {
          transform: {
            ...startTransform,
            rotation: rounded,
          },
        },
        { skipHistory: true },
      );
    };

    const onUp = () => {
      setHudReadout(null);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };

    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
  };

  const moveLayerOrder = (layerId: string, direction: "up" | "down" | "top" | "bottom") => {
    const idx = stage.layers.findIndex((item) => item.id === layerId);
    if (idx === -1) return;
    const next = [...stage.layers];
    const [removed] = next.splice(idx, 1);
    if (direction === "up") {
      next.splice(Math.min(next.length, idx + 1), 0, removed);
    } else if (direction === "down") {
      next.splice(Math.max(0, idx - 1), 0, removed);
    } else if (direction === "top") {
      // 保持 HUD 仍在最顶层，其它图层置顶到 HUD 之下
      const hudIdx = next.findIndex((item) => item.type === "hud");
      next.splice(hudIdx >= 0 ? hudIdx : next.length, 0, removed);
    } else {
      const bgIdx = next.findIndex((item) => item.type === "backdrop");
      next.splice(bgIdx >= 0 ? bgIdx + 1 : 0, 0, removed);
    }
    setStageLayers(next);
  };

  const contextLayer = contextMenu
    ? (stage.layers.find((item) => item.id === contextMenu.layerId) ?? null)
    : null;

  return (
    <div
      ref={overlayRef}
      onPointerDown={(event) => {
        if (event.target === overlayRef.current) {
          selectStageLayer(null);
          setContextMenu(null);
        }
      }}
      className={`absolute inset-0 select-none ${enabled ? "pointer-events-auto" : "pointer-events-none"}`}
    >
      {/* 可选三分线构图参考网格 */}
      {showGrid && (
        <div className="pointer-events-none absolute inset-0">
          <div className="absolute inset-y-0 left-1/3 w-px bg-white/[0.12]" />
          <div className="absolute inset-y-0 left-2/3 w-px bg-white/[0.12]" />
          <div className="absolute inset-x-0 top-1/3 h-px bg-white/[0.12]" />
          <div className="absolute inset-x-0 top-2/3 h-px bg-white/[0.12]" />
          <div className="absolute inset-y-0 left-1/2 w-px border-l border-dashed border-white/[0.14]" />
          <div className="absolute inset-x-0 top-1/2 h-px border-t border-dashed border-white/[0.14]" />
        </div>
      )}

      {/* 对齐吸附动态参考线 */}
      {snapGuides.map((guide, i) =>
        guide.axis === "x" ? (
          <div
            key={`guide-x-${i}-${guide.value}`}
            style={{ left: `${guide.value * 100}%` }}
            className="pointer-events-none absolute inset-y-0 z-30 w-px bg-[#C99A4E]/90"
          />
        ) : (
          <div
            key={`guide-y-${i}-${guide.value}`}
            style={{ top: `${guide.value * 100}%` }}
            className="pointer-events-none absolute inset-x-0 z-30 h-px bg-[#C99A4E]/90"
          />
        ),
      )}

      {/* 可交互空间图层命中区 */}
      {enabled &&
        layerBoxes.map((box) => {
          const isSelected = box.layer.id === selectedLayerId;
          return (
            <div
              key={box.layer.id}
              onPointerDown={(event) => beginMoveDrag(event, box)}
              onContextMenu={(event) => {
                event.preventDefault();
                event.stopPropagation();
                selectStageLayer(box.layer.id);
                const hostRect = overlayRef.current?.getBoundingClientRect();
                if (!hostRect) return;
                setContextMenu({
                  x: clamp(event.clientX - hostRect.left, 8, Math.max(8, hostRect.width - 156)),
                  y: clamp(event.clientY - hostRect.top, 8, Math.max(8, hostRect.height - 220)),
                  layerId: box.layer.id,
                });
              }}
              style={{
                left: `${box.cx * 100}%`,
                top: `${box.cy * 100}%`,
                width: `${box.w * 100}%`,
                height: `${box.h * 100}%`,
                transform: `translate(-50%, -50%) rotate(${box.rotation}deg)`,
                zIndex: isSelected ? 25 : 10 + box.index,
              }}
              className={`group absolute touch-none ${
                box.layer.locked
                  ? "cursor-not-allowed"
                  : isSelected
                    ? "cursor-move"
                    : "cursor-pointer"
              }`}
            >
              {/* 悬停/选中边框 */}
              <div
                className={`h-full w-full border transition-colors ${
                  isSelected
                    ? box.layer.locked
                      ? "border-dashed border-[#C98A3E]/80"
                      : "border-[#E4E4E4]/90"
                    : "border-transparent group-hover:border-white/30"
                }`}
              />

              {/* 选中图层名称标签与控制柄 */}
              {isSelected && (
                <>
                  <div className="pointer-events-none absolute -top-5 left-0 flex items-center gap-1 whitespace-nowrap rounded-[2px] border border-[#3f3f3f] bg-[#1a1a1a]/95 px-1.5 py-0.5 text-[10px] text-[#e4e4e4]">
                    <span>{box.layer.name}</span>
                    {box.layer.locked && <span className="text-[#C98A3E]">已锁</span>}
                  </div>

                  {!box.layer.locked && (
                    <>
                      {/* 顶部旋转手柄 */}
                      <div className="pointer-events-none absolute -top-6 left-1/2 h-6 w-px -translate-x-1/2 bg-[#E4E4E4]/65" />
                      <div
                        role="button"
                        aria-label="旋转图层"
                        title="拖动旋转（按住 Shift 15° 吸附）"
                        onPointerDown={(event) => beginRotateDrag(event, box)}
                        className="absolute -top-7 left-1/2 h-2.5 w-2.5 -translate-x-1/2 cursor-grab rounded-full border border-[#141414] bg-[#E4E4E4] active:cursor-grabbing"
                      />

                      {/* 四角等比缩放手柄 */}
                      {(
                        [
                          ["nw", "-left-1.5 -top-1.5 cursor-nwse-resize"],
                          ["ne", "-right-1.5 -top-1.5 cursor-nesw-resize"],
                          ["sw", "-left-1.5 -bottom-1.5 cursor-nesw-resize"],
                          ["se", "-right-1.5 -bottom-1.5 cursor-nwse-resize"],
                        ] as const
                      ).map(([corner, posClass]) => (
                        <div
                          key={corner}
                          role="button"
                          aria-label={`缩放 ${corner}`}
                          title="拖动等比缩放"
                          onPointerDown={(event) => beginScaleDrag(event, box)}
                          className={`absolute h-2.5 w-2.5 rounded-[1px] border border-[#141414] bg-[#E4E4E4] ${posClass}`}
                        />
                      ))}
                    </>
                  )}
                </>
              )}
            </div>
          );
        })}

      {/* 拖拽实时坐标/缩放/角度读数 */}
      {hudReadout && selectedBox && (
        <div
          style={{
            left: `${clamp(selectedBox.cx * 100, 12, 88)}%`,
            top: `${clamp(selectedBox.cy * 100 - selectedBox.h * 50 - 5, 4, 92)}%`,
          }}
          className="pointer-events-none absolute z-40 -translate-x-1/2 whitespace-nowrap rounded-[3px] border border-[#3f3f3f] bg-[#141414]/95 px-2 py-0.5 font-mono tabular-nums text-[10px] text-[#E4E4E4]"
        >
          {hudReadout}
        </div>
      )}

      {/* 右键层级与变换快捷菜单 */}
      {contextMenu && contextLayer && (
        <div
          onPointerDown={(event) => event.stopPropagation()}
          style={{ left: contextMenu.x, top: contextMenu.y }}
          className="absolute z-50 w-36 rounded-[4px] border border-[#3F3F3F] bg-[#212121] py-1 text-[11px] text-[#E4E4E4]"
        >
          <div className="truncate border-b border-[#2E2E2E] px-2.5 py-1 text-[10px] text-[#999999]">
            {contextLayer.name}
          </div>
          <button
            type="button"
            onClick={() => {
              moveLayerOrder(contextLayer.id, "up");
              setContextMenu(null);
            }}
            className="block w-full px-2.5 py-1 text-left hover:bg-[#333333]"
          >
            上移一层
          </button>
          <button
            type="button"
            onClick={() => {
              moveLayerOrder(contextLayer.id, "down");
              setContextMenu(null);
            }}
            className="block w-full px-2.5 py-1 text-left hover:bg-[#333333]"
          >
            下移一层
          </button>
          <button
            type="button"
            onClick={() => {
              moveLayerOrder(contextLayer.id, "top");
              setContextMenu(null);
            }}
            className="block w-full px-2.5 py-1 text-left hover:bg-[#333333]"
          >
            置于前景顶层
          </button>
          <button
            type="button"
            onClick={() => {
              moveLayerOrder(contextLayer.id, "bottom");
              setContextMenu(null);
            }}
            className="block w-full px-2.5 py-1 text-left hover:bg-[#333333]"
          >
            置于底层
          </button>
          <div className="my-1 border-t border-[#2E2E2E]" />
          <button
            type="button"
            onClick={() => {
              const curT = resolveLayerTransform(contextLayer.transform);
              updateStageLayer(contextLayer.id, {
                transform: { ...curT, flip_x: !curT.flip_x },
              });
              setContextMenu(null);
            }}
            className="block w-full px-2.5 py-1 text-left hover:bg-[#333333]"
          >
            水平镜像翻转
          </button>
          <button
            type="button"
            onClick={() => {
              const curT = resolveLayerTransform(contextLayer.transform);
              updateStageLayer(contextLayer.id, {
                transform: { ...curT, x: 0.5, y: 0.5, scale: 1.0, rotation: 0 },
              });
              setContextMenu(null);
            }}
            className="block w-full px-2.5 py-1 text-left hover:bg-[#333333]"
          >
            重置位置与缩放
          </button>
          <button
            type="button"
            onClick={() => {
              updateStageLayer(contextLayer.id, { locked: !contextLayer.locked });
              setContextMenu(null);
            }}
            className="block w-full px-2.5 py-1 text-left hover:bg-[#333333]"
          >
            {contextLayer.locked ? "解锁图层" : "锁定图层"}
          </button>
          <button
            type="button"
            onClick={() => {
              const cloned = duplicateLayer(contextLayer);
              const idx = stage.layers.findIndex((item) => item.id === contextLayer.id);
              const next = [...stage.layers];
              next.splice(idx + 1, 0, cloned);
              setStageLayers(next);
              selectStageLayer(cloned.id);
              setContextMenu(null);
            }}
            className="block w-full px-2.5 py-1 text-left hover:bg-[#333333]"
          >
            复制图层
          </button>
          <div className="my-1 border-t border-[#2E2E2E]" />
          <button
            type="button"
            onClick={() => {
              setStageLayers(stage.layers.filter((item) => item.id !== contextLayer.id));
              if (selectedLayerId === contextLayer.id) {
                selectStageLayer(null);
              }
              setContextMenu(null);
            }}
            className="block w-full px-2.5 py-1 text-left text-[#C95252] hover:bg-[#333333]"
          >
            删除图层
          </button>
        </div>
      )}
    </div>
  );
};
