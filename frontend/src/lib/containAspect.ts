import type React from "react";

const SUPPORTS_CONTAINER_UNITS =
  typeof CSS !== "undefined" && typeof CSS.supports === "function" && CSS.supports("width", "1cqw");

/**
 * 在 `container-type: size` 的父容器内，按宽高比「contain」铺满盒子：
 * 任意面板比例下都保留完整画面（letterbox），绝不拉伸内容。
 */
export function containAspectStyle(width: number, height: number): React.CSSProperties {
  const css = `${width} / ${height}`;
  if (!SUPPORTS_CONTAINER_UNITS) {
    return {
      aspectRatio: css,
      width: width >= height ? "100%" : "auto",
      height: width >= height ? "auto" : "100%",
      maxWidth: "100%",
      maxHeight: "100%",
    };
  }
  return {
    aspectRatio: css,
    width: `min(100cqw, ${((width / height) * 100).toFixed(4)}cqh)`,
    height: `min(100cqh, ${((height / width) * 100).toFixed(4)}cqw)`,
  };
}
