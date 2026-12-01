/**
 * 符合 NLE 哑光克制质感的低饱和角色配色板（8 色轮换，避免高饱和蓝/绿刺眼）。
 */
export const SPEAKER_COLOR_PALETTE = [
  "#5B8DEF", // 雾霾蓝
  "#4FA882", // 鼠尾草绿
  "#C99A4E", // 哑光赭黄
  "#9A86B8", // 灰薰衣草
  "#C87D6B", // 陶土珊瑚
  "#5DA3A3", // 静谧青
  "#B587A2", // 烟粉紫
  "#8A9B68", // 橄榄绿
] as const;

/**
 * 将高饱和度旧色值映射为设计规范中的低饱和语义角色色，
 * 避免改变后端 script.json 契约同时维持工作台整体克制质感。
 */
const LEGACY_SPEAKER_COLOR_MAP: Record<string, string> = {
  "#3b82f6": "#5B8DEF",
  "#2563eb": "#5B8DEF",
  "#10b981": "#4FA882",
  "#059669": "#4FA882",
  "#f59e0b": "#C99A4E",
  "#d97706": "#C99A4E",
};

export function normalizeSpeakerColor(rawColor?: string | null): string {
  if (!rawColor) {
    return SPEAKER_COLOR_PALETTE[0];
  }
  const key = rawColor.trim().toLowerCase();
  return LEGACY_SPEAKER_COLOR_MAP[key] ?? rawColor;
}

export function pickNextSpeakerColor(existingColors: Array<string | null | undefined>): string {
  const counts = new Map<string, number>();
  for (const hex of SPEAKER_COLOR_PALETTE) {
    counts.set(hex.toLowerCase(), 0);
  }
  for (const raw of existingColors) {
    const norm = normalizeSpeakerColor(raw).toLowerCase();
    counts.set(norm, (counts.get(norm) ?? 0) + 1);
  }
  let chosen: string = SPEAKER_COLOR_PALETTE[0];
  let minCount = Number.POSITIVE_INFINITY;
  for (const hex of SPEAKER_COLOR_PALETTE) {
    const count = counts.get(hex.toLowerCase()) ?? 0;
    if (count < minCount) {
      minCount = count;
      chosen = hex;
    }
  }
  return chosen;
}
