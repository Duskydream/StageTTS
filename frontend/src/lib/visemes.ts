import { pinyin } from "pinyin-pro";

/**
 * 中文多音素口型：把每个汉字映射到一个口型（韵母决定开口度与圆展）。
 * 输出与 cue.mouth 包络同帧率，供舞台逐帧驱动。
 */

export interface Viseme {
  /** 开口度系数：0..1，乘到音频包络上 */
  open: number;
  /** 嘴形：>0 扁（i/e），<0 圆（o/u），0 中性 */
  form: number;
}

/** 韵母 → 口型。顺序按前缀匹配，长的放前面。 */
const FINALS: Array<[string, Viseme]> = [
  ["iang", { open: 0.85, form: 0.55 }],
  ["uang", { open: 0.8, form: -0.4 }],
  ["iong", { open: 0.75, form: -0.35 }],
  ["ang", { open: 0.95, form: 0.1 }],
  ["eng", { open: 0.8, form: 0.3 }],
  ["ing", { open: 0.7, form: 0.55 }],
  ["ong", { open: 0.9, form: -0.45 }],
  ["ian", { open: 0.75, form: 0.5 }],
  ["uan", { open: 0.8, form: -0.35 }],
  ["van", { open: 0.75, form: -0.3 }],
  ["ian", { open: 0.75, form: 0.5 }],
  ["iao", { open: 0.75, form: 0.35 }],
  ["uai", { open: 0.8, form: -0.2 }],
  ["ai", { open: 0.9, form: 0.2 }],
  ["ei", { open: 0.6, form: 0.45 }],
  ["ui", { open: 0.55, form: 0.4 }],
  ["iu", { open: 0.6, form: -0.3 }],
  ["ao", { open: 0.9, form: -0.25 }],
  ["ou", { open: 0.7, form: -0.45 }],
  ["an", { open: 0.85, form: 0.1 }],
  ["en", { open: 0.65, form: 0.25 }],
  ["in", { open: 0.55, form: 0.5 }],
  ["un", { open: 0.6, form: -0.3 }],
  ["vn", { open: 0.6, form: -0.35 }],
  ["ia", { open: 0.8, form: 0.55 }],
  ["ua", { open: 0.85, form: -0.3 }],
  ["uo", { open: 0.85, form: -0.45 }],
  ["ie", { open: 0.6, form: 0.5 }],
  ["ve", { open: 0.6, form: -0.35 }],
  ["er", { open: 0.7, form: -0.1 }],
  ["a", { open: 0.95, form: 0.15 }],
  ["o", { open: 0.85, form: -0.5 }],
  ["e", { open: 0.7, form: 0.2 }],
  ["i", { open: 0.45, form: 0.6 }],
  ["u", { open: 0.55, form: -0.55 }],
  ["v", { open: 0.5, form: -0.45 }],
];

const NEUTRAL: Viseme = { open: 0.7, form: 0 };

function visemeForSyllable(py: string): Viseme {
  const bare = py.replace(/[1-5]/g, "").toLowerCase();
  for (const [final, viseme] of FINALS) {
    if (bare.endsWith(final)) {
      return viseme;
    }
  }
  return NEUTRAL;
}

function isSpeechChar(char: string): boolean {
  return /[\u4e00-\u9fffA-Za-z0-9]/.test(char);
}

/**
 * 按文本与音频包络生成逐帧口型。
 * 节奏分配：以包络中"有声音"的帧为总时长，按每个字的拼音长度（音节）比例分配。
 */
export function buildVisemeTrack(text: string, mouth: number[], fps: number): Viseme[] | null {
  const chars = Array.from(text).filter(isSpeechChar);
  if (!chars.length || !mouth.length || fps <= 0) {
    return null;
  }
  const syllables = pinyin(chars.join(""), { type: "array", toneType: "none" });
  const visemes = syllables
    .slice(0, chars.length)
    .map((syllable) => visemeForSyllable(String(syllable)));

  const voicedFrames = mouth
    .map((value, index) => ({ value, index }))
    .filter((item) => item.value > 0.02);
  if (voicedFrames.length < visemes.length) {
    return null;
  }
  // 每字分到的有声帧数，按开口度略作加权（开音占时更久）
  const weights = visemes.map((viseme) => 0.6 + viseme.open * 0.8);
  const totalWeight = weights.reduce((sum, value) => sum + value, 0);
  const counts = weights.map((weight) =>
    Math.max(1, Math.round((voicedFrames.length * weight) / totalWeight)),
  );

  // 修正总数，确保正好铺满有声区间
  let diff = voicedFrames.length - counts.reduce((sum, value) => sum + value, 0);
  for (let i = 0; diff !== 0 && i < counts.length; i += 1) {
    if (diff > 0) {
      counts[i] += 1;
      diff -= 1;
    } else if (counts[i] > 1) {
      counts[i] -= 1;
      diff += 1;
    }
  }

  const track: Viseme[] = mouth.map(() => ({ open: 0, form: 0 }));
  let cursor = 0;
  visemes.forEach((viseme, index) => {
    const count = counts[index];
    for (let step = 0; step < count && cursor < voicedFrames.length; step += 1, cursor += 1) {
      const frameIndex = voicedFrames[cursor].index;
      track[frameIndex] = { open: viseme.open, form: viseme.form };
    }
  });
  // 句首句尾的无音帧用中性口型
  return track;
}
