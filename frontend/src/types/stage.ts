/** 虚拟舞台驱动数据（后端 /avatar/cues 返回的结构）。 */

export type AttrTrack = Array<[number, number]>;

export interface AvatarActionCue {
  segment_id: number | null;
  speaker: string;
  start: number;
  end: number;
  emotion: string;
  action: string | null;
  action_duration: number;
  curve: string;
  intensity: number;
  params: Record<string, number>;
  action_params: Record<string, AttrTrack>;
  vrm_expression: string;
  mouth_fps: number;
  mouth: number[] | null;
  spectrum_fps?: number;
  spectrum?: number[][] | null;
}

export type StagePreviewMode = "video" | "stage";
