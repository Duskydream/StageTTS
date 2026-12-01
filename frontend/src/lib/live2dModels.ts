/** 内置的免费 Live2D 模型（Free Material License / 公开免费素材，仅本地与教学使用）。 */
export interface Live2DModelOption {
  label: string;
  url: string;
  note: string;
}

export const LIVE2D_MODELS: Live2DModelOption[] = [
  {
    label: "Mao",
    url: "/assets/models/mao/Mao.model3.json",
    note: "132 参数，双臂三段 + 手腕，动作最完整",
  },
  {
    label: "Hiyori",
    url: "/assets/models/Hiyori/Hiyori.model3.json",
    note: "70 参数，双臂 + 手部",
  },

  {
    label: "Rice",
    url: "/assets/models/Rice/Rice.model3.json",
    note: "96 参数，双臂 + 手部灯光",
  },

  {
    label: "abeikelongbi_3",
    url: "/assets/models/abeikelongbi_3/abeikelongbi_3.model3.json",
    note: "多段手臂（29 个手臂参数），体量较大",
  },
];

export function modelByUrl(url: string | null | undefined): Live2DModelOption | undefined {
  if (!url) {
    return undefined;
  }
  return LIVE2D_MODELS.find((item) => item.url === url);
}
