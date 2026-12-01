import type { Segment } from "../types/script";

/**
 * 统一判断片段是否存在待校对项（时间边界 / 词级对齐 / 说话人归属）。
 * 用于筛选标签与待校对小红点展示，包含 speaker === "UNKNOWN" 的片段以便定位修复。
 */
export function isSegmentNeedsReview(
  seg: Pick<
    Segment,
    "segment_timing_needs_review" | "alignment_needs_review" | "speaker_needs_review"
  >,
): boolean {
  return (
    seg.segment_timing_needs_review !== false ||
    seg.alignment_needs_review !== false ||
    seg.speaker_needs_review !== false
  );
}

/**
 * 判断片段是否可被「一键确认」按钮批量确认。
 * 排除 speaker === "UNKNOWN" 且仅说话人待确认的情况（UNKNOWN 必须人工改派）。
 */
export function isSegmentConfirmableReview(
  seg: Pick<
    Segment,
    "segment_timing_needs_review" | "alignment_needs_review" | "speaker_needs_review" | "speaker"
  >,
): boolean {
  return (
    seg.segment_timing_needs_review !== false ||
    seg.alignment_needs_review !== false ||
    (seg.speaker_needs_review !== false && seg.speaker !== "UNKNOWN")
  );
}
