"""StageTTS 核心数据契约（Pydantic v2）。

必须与 ARCHITECTURE.md 及 frontend/src/types/script.ts 保持 1:1 严格一致。
"""

from __future__ import annotations

from typing import Annotated, Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ProjectMode = Literal["video_dubbing", "virtual_stage"]
EmotionType = Literal["neutral", "angry", "happy", "sad", "whisper"]
SegmentStatus = Literal["pending", "synthesizing", "ready", "error"]
AvatarType = Literal["live2d", "sprite_2d", "vrm"]
SubtitleBurnMode = Literal["none", "source", "target", "bilingual"]
SubtitleLayout = Literal["source", "target", "bilingual"]


class CinematicStems(BaseModel):
    dialogue: str
    singing: str
    music: str
    effects: str


class StemVolumes(BaseModel):
    """Banquet 四轨分离后各背景子轨独立音量系数（0.0 ~ 2.0）。"""

    singing: float = Field(default=1.0, ge=0.0, le=2.0, description="歌声轨音量系数")
    music: float = Field(default=1.0, ge=0.0, le=2.0, description="伴奏音乐轨音量系数")
    effects: float = Field(default=1.0, ge=0.0, le=2.0, description="环境与音效轨音量系数")


class MediaInfo(BaseModel):
    """项目关联音视频资源与全局混音参数。"""

    source_video: Optional[str] = Field(default=None, description="源视频或源音频 URL")
    vocals_wav: Optional[str] = Field(default=None, description="识别和参考音使用的对白轨 URL")
    bgm_wav: Optional[str] = Field(default=None, description="歌声、伴奏和音效合成的背景轨 URL")
    cinematic_stems: Optional[CinematicStems] = Field(default=None, description="影视四轨分离结果")
    stem_volumes: Optional[StemVolumes] = Field(default=None, description="四轨分离背景子轨独立音量系数")
    output_video: Optional[str] = Field(default=None, description="最终混音成片 URL")
    duration: float = Field(ge=0.0, description="媒体总时长（秒）")
    bgm_volume: float = Field(default=0.75, ge=0.0, le=2.0, description="BGM 混音音量系数")
    auto_ducking: bool = Field(default=True, description="人声出现时是否自动闪避背景音乐")


class EmotionRef(BaseModel):
    """单种情绪对应的 GPT-SoVITS 参考音频元数据。"""

    wav: str = Field(description="参考音频路径或 URL")
    text: str = Field(description="参考音频对应台词文本")
    lang: str = Field(default="zh", description="参考音频语种代码")


class SpriteEmotionFrames(BaseModel):
    """单一情绪下的 2D 立绘帧（最简只需提供 idle_closed 1 张图即可工作）。"""

    idle_closed: str = Field(min_length=1, description="闭嘴睁眼立绘 URL（最简单图模式入口）")
    idle_open: Optional[str] = Field(default=None, description="张嘴睁眼立绘 URL")
    blink_closed: Optional[str] = Field(default=None, description="闭嘴闭眼立绘 URL")
    blink_open: Optional[str] = Field(default=None, description="张嘴闭眼立绘 URL")


class SpritePackConfig(BaseModel):
    """2D 立绘 / PNGTuber 配置包。"""

    pack_id: Optional[str] = Field(default=None, description="立绘包唯一标识")
    emotions: Dict[str, SpriteEmotionFrames] = Field(
        default_factory=dict,
        json_schema_extra={"default": {}},
        description="按情绪标签映射的 2D 立绘帧组（至少包含 neutral）",
    )
    talk_bounce: float = Field(default=0.015, ge=0.0, le=0.1, description="说话微弹跳幅度")
    mouth_threshold: float = Field(default=0.12, ge=0.01, le=0.8, description="张嘴切换阈值")


class AvatarConfig(BaseModel):
    """虚拟舞台角色形象配置（支持 Live2D、2D 立绘与预留 VRM）。"""

    type: AvatarType = Field(default="live2d", description="虚拟形象渲染类型：live2d、sprite_2d 或 vrm")
    model_url: str = Field(default="", description="模型入口文件 URL（Live2D 为 .model3.json，sprite_2d 可留空或为封面图）")
    sprite_pack: Optional[SpritePackConfig] = Field(default=None, description="2D 立绘 / PNGTuber 配置包")
    expression_overrides: Dict[str, str] = Field(
        default_factory=dict,
        json_schema_extra={"default": {}},
        description="情绪标签到 Live2D 原生表情名的覆盖映射",
    )
    motion_overrides: Dict[str, str] = Field(
        default_factory=dict,
        json_schema_extra={"default": {}},
        description="动作 ID 到 Live2D 原生动作组的覆盖映射",
    )


class LayerTransform(BaseModel):
    """2.5D 虚拟舞台图层归一化空间变换。"""

    x: float = Field(default=0.5, ge=-2.0, le=3.0)
    y: float = Field(default=0.5, ge=-2.0, le=3.0)
    scale: float = Field(default=1.0, gt=0.0, le=10.0)
    width: Optional[float] = Field(default=None, gt=0.0, le=5.0)
    height: Optional[float] = Field(default=None, gt=0.0, le=5.0)
    rotation: float = Field(default=0.0, ge=-360.0, le=360.0)
    flip_x: bool = False
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    parallax: float = Field(default=0.0, ge=0.0, le=1.0)


class StageLayerBase(BaseModel):
    """虚拟舞台图层公共基类。"""

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    visible: bool = True
    locked: bool = False
    transform: LayerTransform = Field(default_factory=LayerTransform)


class BackdropLayer(StageLayerBase):
    """舞台背景层（纯色 / 渐变 / 图片 / 视频 / 原视频 / 绿幕）。"""

    type: Literal["backdrop"] = "backdrop"
    kind: Literal["color", "gradient", "image", "video", "source_video", "chroma_key"] = "gradient"
    color: str = "#0d1119"
    gradient_end: str = "#07090d"
    gradient_angle: float = 180.0
    asset_url: Optional[str] = None
    fit: Literal["cover", "contain", "stretch"] = "cover"
    blur: float = Field(default=0.0, ge=0.0, le=40.0)
    brightness: float = Field(default=1.0, ge=0.1, le=2.0)
    contrast: float = Field(default=1.0, ge=0.2, le=2.0)
    saturate: float = Field(default=1.0, ge=0.0, le=2.0)
    vignette: float = Field(default=0.35, ge=0.0, le=1.0)


class ScreenMediaItem(BaseModel):
    """演播大屏可切换素材项（图片或短视频）。"""

    id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    asset_url: str = Field(min_length=1)
    kind: Literal["image", "video"] = "image"
    notes: str = ""


class MediaScreenLayer(StageLayerBase):
    """演播大屏层（同步原视频或展示用户上传的图片/视频素材列表）。"""

    type: Literal["media_screen"] = "media_screen"
    source_mode: Literal["source_video", "media_list"] = "source_video"
    items: List[ScreenMediaItem] = Field(
        default_factory=list, json_schema_extra={"default": []},
    )
    active_item_id: Optional[str] = None
    fit: Literal["contain", "cover"] = "contain"
    frame_style: Literal["none", "card", "monitor", "cinema"] = "monitor"
    border_radius: float = Field(default=12.0, ge=0.0, le=64.0)
    border_color: str = "#383838"
    border_width: float = Field(default=2.0, ge=0.0, le=12.0)
    shadow: bool = True
    transition: Literal["cut", "fade", "slide_left"] = "fade"


class ActorLayer(StageLayerBase):
    """舞台角色演员层（关联 script.characters[speaker]，常驻同台不重载）。"""

    type: Literal["actor"] = "actor"
    speaker: str = Field(min_length=1)
    avatar_override: Optional[AvatarConfig] = None
    speaking_scale_boost: float = Field(default=1.04, ge=1.0, le=1.25)
    idle_dim: float = Field(default=0.72, ge=0.2, le=1.0)
    idle_breath: bool = True
    show_shadow: bool = True
    enter_mode: Literal["always_on", "on_speak", "cue_controlled"] = "always_on"


class PropLayer(StageLayerBase):
    """前景/中景道具层（自定义图片、循环视频或内置 SVG 演播室道具）。"""

    type: Literal["prop"] = "prop"
    asset_url: str = Field(min_length=1)
    kind: Literal["image", "video", "builtin_svg"] = "image"
    fit: Literal["contain", "cover"] = "contain"
    idle_motion: Literal["none", "float", "pulse"] = "none"


class LightingLayer(StageLayerBase):
    """2.5D 灯光、聚光追焦与确定性氛围粒子层。"""

    type: Literal["lighting"] = "lighting"
    ambient_tint: str = "#ffffff"
    ambient_strength: float = Field(default=0.0, ge=0.0, le=0.6)
    spotlight_enabled: bool = True
    spotlight_follow_speaker: bool = True
    spotlight_x: float = 0.5
    spotlight_y: float = 0.35
    spotlight_radius: float = Field(default=0.55, ge=0.1, le=1.5)
    spotlight_intensity: float = Field(default=0.22, ge=0.0, le=1.0)
    spotlight_color: str = "#fff7e6"
    follow_emotion: bool = False
    particles: Literal["none", "dust", "bokeh", "stars"] = "none"
    particle_density: float = Field(default=0.4, ge=0.0, le=1.0)


class SubtitleHudConfig(BaseModel):
    """Canvas 统一渲染字幕样式配置。"""

    enabled: bool = True
    mode: Literal["target", "bilingual", "source"] = "target"
    x: float = 0.5
    y: float = 0.89
    max_width: float = Field(default=0.78, ge=0.2, le=0.98)
    font_family: str = "Noto Sans CJK SC, Microsoft YaHei, PingFang SC, sans-serif"
    font_size: int = Field(default=38, ge=16, le=96)
    secondary_font_size: int = Field(default=24, ge=12, le=64)
    color: str = "#F5F5F5"
    secondary_color: str = "#C4C4C4"
    outline_color: str = "#000000"
    outline_width: float = Field(default=4.0, ge=0.0, le=12.0)
    bg_color: str = "#0B0D12"
    bg_opacity: float = Field(default=0.68, ge=0.0, le=1.0)
    border_radius: float = Field(default=8.0, ge=0.0, le=32.0)
    padding_x: int = 24
    padding_y: int = 12
    align: Literal["left", "center", "right"] = "center"
    show_speaker_prefix: bool = False


class NameplateHudConfig(BaseModel):
    """当前说话人角色名牌 HUD 配置。"""

    enabled: bool = True
    style: Literal["minimal", "broadcast_bar", "pill_tag"] = "broadcast_bar"
    placement: Literal["auto_actor", "bottom_left", "top_left"] = "auto_actor"
    x: float = 0.08
    y: float = 0.82
    font_size: int = Field(default=24, ge=12, le=56)


class VisualizerHudConfig(BaseModel):
    """确定性 16 频段音频频谱 HUD 配置。"""

    enabled: bool = False
    style: Literal["bars", "wave"] = "bars"
    x: float = 0.5
    y: float = 0.96
    width: float = Field(default=0.36, ge=0.05, le=1.0)
    height: float = Field(default=0.05, ge=0.01, le=0.3)
    color_mode: Literal["speaker", "custom"] = "speaker"
    custom_color: str = "#E4E4E4"
    opacity: float = Field(default=0.8, ge=0.1, le=1.0)


class BadgeHudConfig(BaseModel):
    """台标与 AI 合成语音合规标识 HUD 配置。"""

    show_ai_compliance: bool = True
    ai_badge_position: Literal["top_right", "top_left", "bottom_right"] = "top_right"
    logo_url: Optional[str] = None
    logo_x: float = 0.07
    logo_y: float = 0.08
    logo_scale: float = Field(default=0.12, ge=0.02, le=0.5)


class HudLayer(StageLayerBase):
    """统一 Canvas 顶层 HUD（字幕 / 名牌 / 频谱 / 台标与合规标识）。"""

    type: Literal["hud"] = "hud"
    subtitle: SubtitleHudConfig = Field(default_factory=SubtitleHudConfig)
    nameplate: NameplateHudConfig = Field(default_factory=NameplateHudConfig)
    visualizer: VisualizerHudConfig = Field(default_factory=VisualizerHudConfig)
    badge: BadgeHudConfig = Field(default_factory=BadgeHudConfig)


StageLayer = Annotated[
    Union[BackdropLayer, MediaScreenLayer, ActorLayer, PropLayer, LightingLayer, HudLayer],
    Field(discriminator="type"),
]


class StageCameraPreset(BaseModel):
    """舞台预设机位（支持全景、角色特写、大屏特写）。"""

    id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    x: float = 0.5
    y: float = 0.5
    zoom: float = Field(default=1.0, ge=0.5, le=3.0)


class StageCue(BaseModel):
    """舞台时间轴事件节点（切机位 / 大屏切图 / 图层补丁 / 灯光氛围）。"""

    id: str = Field(min_length=1)
    time: float = Field(ge=0.0)
    kind: Literal["camera", "media_switch", "layer_patch", "lighting_mood"]
    camera_id: Optional[str] = None
    camera_override: Optional[StageCameraPreset] = None
    transition_sec: float = Field(default=0.45, ge=0.0, le=3.0)
    layer_id: Optional[str] = None
    media_item_id: Optional[str] = None
    patch: Dict[str, Any] = Field(
        default_factory=dict, json_schema_extra={"default": {}},
    )
    mood: Optional[Literal["neutral", "warm", "cool", "dramatic", "dim"]] = None


class StageConfig(BaseModel):
    """2.5D 可自定义虚拟舞台场景图与编排总契约。"""

    version: Literal["1.0"] = "1.0"
    template_id: Optional[str] = None
    aspect_ratio: Literal["16:9", "9:16", "1:1"] = "16:9"
    width: int = Field(default=1920, ge=640, le=3840)
    height: int = Field(default=1080, ge=640, le=3840)
    layers: List[StageLayer] = Field(
        default_factory=list, json_schema_extra={"default": []},
    )
    cameras: List[StageCameraPreset] = Field(
        default_factory=list, json_schema_extra={"default": []},
    )
    active_camera_id: str = "wide"
    auto_focus_speaker: bool = False
    auto_focus_zoom: float = Field(default=1.18, ge=1.0, le=2.0)
    default_transition_sec: float = Field(default=0.45, ge=0.0, le=2.0)
    cues: List[StageCue] = Field(
        default_factory=list, json_schema_extra={"default": []},
    )

    @model_validator(mode="after")
    def _validate_unique_stage_ids(self) -> "StageConfig":
        seen_layers: set[str] = set()
        for layer in self.layers:
            if layer.id in seen_layers:
                raise ValueError(f"Duplicate stage layer id: {layer.id}")
            seen_layers.add(layer.id)
        seen_cameras: set[str] = set()
        for cam in self.cameras:
            if cam.id in seen_cameras:
                raise ValueError(f"Duplicate stage camera id: {cam.id}")
            seen_cameras.add(cam.id)
        seen_cues: set[str] = set()
        for cue in self.cues:
            if cue.id in seen_cues:
                raise ValueError(f"Duplicate stage cue id: {cue.id}")
            seen_cues.add(cue.id)
        return self


class CharacterConfig(BaseModel):
    """说话人音色权重、情绪参考库与虚拟形象配置。"""

    display_name: str = Field(description="前端展示名称")
    speaking_style: str = ""
    color: str = Field(default="#3b82f6", description="时间轴轨道色块 Hex 颜色")
    gpt_weights: Optional[str] = Field(default=None, description="GPT-SoVITS GPT 模型路径，留空走零样本兜底")
    sovits_weights: Optional[str] = Field(default=None, description="GPT-SoVITS SoVITS 模型路径，留空走零样本兜底")
    gpt_v5_weights: Optional[str] = Field(default=None, description="GPT-SoVITS V5 GPT 权重路径")
    sovits_v5_weights: Optional[str] = Field(default=None, description="GPT-SoVITS V5 SoVITS 权重路径")
    emotion_refs: Dict[EmotionType, EmotionRef] = Field(
        default_factory=dict,
        json_schema_extra={"default": {}},
        description="按情绪标签映射的参考音频字典",
    )
    avatar: Optional[AvatarConfig] = Field(default=None, description="虚拟演播室形象配置")


class AlignedWord(BaseModel):
    word: str
    start: float | None = None
    end: float | None = None
    speaker: str | None = None


class EvidenceProvenance(BaseModel):
    stage: str
    model: str | None = None
    model_version: str | None = None
    source_id: str | None = None
    parameters: Dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class EvidenceReview(BaseModel):
    needs_review: bool = True
    reasons: List[str] = Field(default_factory=list)
    score: float | None = Field(default=None, allow_inf_nan=False)
    score_kind: str | None = None
    provenance: EvidenceProvenance | None = None


class EvidenceRange(BaseModel):
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _ordered_range(self) -> "EvidenceRange":
        if self.end <= self.start:
            raise ValueError("Evidence end must be greater than start")
        return self


class SpeakerCandidate(BaseModel):
    speaker: str
    overlap_seconds: float = Field(ge=0, allow_inf_nan=False)
    score: float | None = Field(default=None, allow_inf_nan=False)
    score_kind: str | None = None


class SourceToken(BaseModel):
    id: str
    text: str
    start: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    end: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    speaker_candidates: List[SpeakerCandidate] = Field(default_factory=list)
    review: EvidenceReview = Field(default_factory=EvidenceReview)

    @model_validator(mode="after")
    def _token_range(self) -> "SourceToken":
        if (self.start is None) != (self.end is None):
            raise ValueError("Source token timing must be complete or unknown")
        if self.start is not None and self.end <= self.start:
            raise ValueError("Source token end must be greater than start")
        return self


class SourceUtterance(BaseModel):
    id: str
    text: str
    generated_start: float | None = Field(default=None, allow_inf_nan=False)
    generated_end: float | None = Field(default=None, allow_inf_nan=False)
    start: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    end: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    source_token_ids: List[str] = Field(default_factory=list)
    review: EvidenceReview = Field(default_factory=EvidenceReview)

    @model_validator(mode="after")
    def _utterance_range(self) -> "SourceUtterance":
        if (self.start is None) != (self.end is None):
            raise ValueError("Source utterance timing must be complete or unknown")
        if self.start is not None and self.end <= self.start:
            raise ValueError("Source utterance end must be greater than start")
        return self


class DiarizationSpan(EvidenceRange):
    id: str
    speaker: str
    review: EvidenceReview = Field(default_factory=EvidenceReview)


class SourceTurn(EvidenceRange):
    id: str
    speaker: str | None = None
    source_token_ids: List[str] = Field(default_factory=list)
    diarization_span_ids: List[str] = Field(default_factory=list)
    review: EvidenceReview = Field(default_factory=EvidenceReview)


class TranslationUnit(BaseModel):
    id: str
    source_turn_ids: List[str] = Field(default_factory=list)
    source_token_ids: List[str] = Field(default_factory=list)
    segment_ids: List[int] = Field(default_factory=list)
    source_text: str = ""
    review: EvidenceReview = Field(default_factory=EvidenceReview)


class PerformanceUnit(BaseModel):
    id: str
    translation_unit_ids: List[str] = Field(default_factory=list)
    source_turn_ids: List[str] = Field(default_factory=list)
    segment_ids: List[int] = Field(default_factory=list)
    review: EvidenceReview = Field(default_factory=EvidenceReview)


class EvidenceLabel(BaseModel):
    label: str
    score: float | None = Field(default=None, allow_inf_nan=False)
    score_kind: str | None = None


class ProsodyMeasurement(BaseModel):
    name: str
    status: Literal["ok", "not_available"] | None = None
    reason: str | None = None
    provenance: EvidenceProvenance | None = None
    value: float | None = Field(default=None, allow_inf_nan=False)
    unit: str | None = None
    score: float | None = Field(default=None, allow_inf_nan=False)
    score_kind: str | None = None


class SourceAnnotation(EvidenceRange):
    id: str
    status: Literal["ok", "partial", "not_run", "not_configured", "blocked", "error"] | None = None
    model: Dict[str, str] | None = None
    source_token_ids: List[str] = Field(default_factory=list)
    source_turn_ids: List[str] = Field(default_factory=list)
    emotions: List[EvidenceLabel] = Field(default_factory=list)
    delivery: List[EvidenceLabel] = Field(default_factory=list)
    events: List[EvidenceLabel] = Field(default_factory=list)
    prosody: List[ProsodyMeasurement] = Field(default_factory=list)
    review: EvidenceReview = Field(default_factory=EvidenceReview)


class SourceEvidence(BaseModel):
    """Versioned source evidence, independent of translated or synthesized performance."""
    version: Literal["1.0"] = "1.0"
    source_id: str
    raw_generation: str | None = None
    speaker_scope: str | None = None
    provenance: List[EvidenceProvenance] = Field(default_factory=list)
    source_utterances: List[SourceUtterance] = Field(default_factory=list)
    source_tokens: List[SourceToken] = Field(default_factory=list)
    diarization_spans: List[DiarizationSpan] = Field(default_factory=list)
    exclusive_spans: List[DiarizationSpan] = Field(
        default_factory=list, description="Derived exclusive convenience track; never replaces original activity spans",
    )
    source_turns: List[SourceTurn] = Field(default_factory=list)
    translation_units: List[TranslationUnit] = Field(default_factory=list)
    performance_units: List[PerformanceUnit] = Field(default_factory=list)
    annotations: List[SourceAnnotation] = Field(default_factory=list)
    review_reasons: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_links(self) -> "SourceEvidence":
        collections = (self.source_utterances, self.source_tokens, self.diarization_spans, self.exclusive_spans,
                       self.source_turns, self.translation_units, self.performance_units, self.annotations)
        for collection in collections:
            ids = [item.id for item in collection]
            if len(ids) != len(set(ids)):
                raise ValueError("Duplicate source evidence ids")
        token_ids = {item.id for item in self.source_tokens}
        span_ids = {item.id for item in self.diarization_spans}
        turn_ids = {item.id for item in self.source_turns}
        unit_ids = {item.id for item in self.translation_units}
        def require(links: List[str], available: set[str]) -> None:
            if not set(links) <= available:
                raise ValueError("Dangling source evidence link")
        for utterance in self.source_utterances:
            require(utterance.source_token_ids, token_ids)
        for turn in self.source_turns:
            require(turn.source_token_ids, token_ids)
            require(turn.diarization_span_ids, span_ids)
        for unit in self.translation_units:
            require(unit.source_token_ids, token_ids)
            require(unit.source_turn_ids, turn_ids)
        for performance in self.performance_units:
            require(performance.translation_unit_ids, unit_ids)
            require(performance.source_turn_ids, turn_ids)
        for annotation in self.annotations:
            require(annotation.source_token_ids, token_ids)
            require(annotation.source_turn_ids, turn_ids)
        return self


class BoundaryEvidence(BaseModel):
    candidate_id: str
    source_text_sha256: str
    char_offset: int = Field(ge=0)
    word_index: int = Field(ge=0)
    left_end: float = Field(ge=0, allow_inf_nan=False)
    right_start: float = Field(ge=0, allow_inf_nan=False)
    reasons: List[str] = Field(default_factory=list)
    tokenizer: str | None = None
    tokenizer_version: str | None = None

    @model_validator(mode="after")
    def _boundary_order(self) -> "BoundaryEvidence":
        if self.right_start < self.left_end:
            raise ValueError("Boundary crosses overlapping aligned words")
        return self


class SpeechCue(BaseModel):
    """Audio-derived anchor and optional text evidence for one dubbing line."""

    speech_start: float = Field(ge=0, allow_inf_nan=False)
    speech_end: float = Field(gt=0, allow_inf_nan=False)
    latest_end: float = Field(gt=0, allow_inf_nan=False)
    rms_dbfs: float | None = Field(default=None, allow_inf_nan=False)
    reference_ja: str | None = None
    reference_zh: str | None = None
    corrected_source_text: str | None = None

    @model_validator(mode="after")
    def _check_bounds(self) -> "SpeechCue":
        if not self.speech_start < self.speech_end <= self.latest_end:
            raise ValueError("Speech cue must have ordered speech and dubbing bounds")
        return self


class OverlapTurn(EvidenceRange):
    speaker: str


class Segment(BaseModel):
    """时间轴单句台词片段。"""

    id: int = Field(ge=0, description="片段唯一整数 ID")
    start: float = Field(ge=0.0, description="起始时间（秒）")
    end: float = Field(gt=0.0, description="结束时间（秒）")
    source_audio_start: float | None = Field(default=None, ge=0.0, description="原声试听起始时间（秒）")
    source_audio_end: float | None = Field(default=None, gt=0.0, description="原声试听结束时间（秒）")
    speech_cue: SpeechCue | None = None
    overlap_status: Literal["unchecked", "clear", "detected"] = "unchecked"
    overlap_turns: List[OverlapTurn] = Field(default_factory=list)
    training_excluded: bool = False
    training_exclusion_reasons: List[str] = Field(default_factory=list)
    speaker: str = Field(description="关联 characters 的说话人 Key")
    orig_text: str = Field(default="", description="原片识别文本")
    words: List[AlignedWord] = Field(default_factory=list, json_schema_extra={"default": []})
    source_token_ids: List[str] = Field(default_factory=list)
    source_turn_ids: List[str] = Field(default_factory=list)
    translation_unit_ids: List[str] = Field(default_factory=list)
    performance_unit_ids: List[str] = Field(default_factory=list)
    boundary_provenance: List[BoundaryEvidence] = Field(default_factory=list)
    boundary_review_reasons: List[str] = Field(default_factory=list)
    alignment_granularity: Literal["unknown", "segment", "word"] = "unknown"
    timing_source: Literal["unknown", "moss_joint_generated", "forced_alignment", "manual", "diarizen_full"] = "unknown"
    segment_timing_needs_review: bool = True
    alignment_needs_review: bool = True
    speaker_needs_review: bool = True
    speaker_reviewed_by_user: bool | None = None
    speaker_fallback_reason: str | None = Field(
        default=None, description="说话人证据缺失或聚类回退原因；UNKNOWN 仅为待确认占位，不代表同一人",
    )
    target_text: str = Field(default="", description="目标配音文本")
    target_lang: str = Field(default="zh", description="目标语种代码")
    emotion: EmotionType = Field(default="neutral", description="情绪标签")
    action: Optional[str] = Field(default=None, description="虚拟舞台触发动作标签")

    @field_validator("action", mode="after")
    @classmethod
    def _normalise_stage_action(cls, value: Optional[str]) -> Optional[str]:
        """Map Chinese/free-form labels onto the canonical action whitelist."""
        if not value or not str(value).strip():
            return None
        from backend.services.avatar_actions import normalise_action

        text = str(value).strip()
        return normalise_action(text, None) or text

    keep_original: bool = Field(default=False, description="为 True 时保留原声不走 TTS 替换")
    speed_factor: float = Field(default=1.0, ge=0.5, le=2.0, description="温和变速系数（反思闭环后建议 <= 1.15）")
    tts_wav: Optional[str] = Field(default=None, description="合成后单句音频 URL")
    tts_source_rms_dbfs: float | None = Field(default=None, allow_inf_nan=False)
    applied_speed_factor: Optional[float] = Field(default=None, ge=0.5, le=2.0, description="已写入 WAV 的倍率，旧音频为空")
    actual_duration: Optional[float] = Field(default=None, ge=0.0, description="实际合成音频时长（秒）")
    status: SegmentStatus = Field(default="pending", description="片段当前合成状态")

    @model_validator(mode="after")
    def _validate_time_range(self) -> "Segment":
        if self.end <= self.start:
            raise ValueError(f"Segment {self.id}: end ({self.end}) must be greater than start ({self.start})")
        if self.overlap_status == "detected" or self.overlap_turns:
            self.overlap_status = "detected"
            self.training_excluded = True
        if self.speaker == "UNKNOWN":
            self.speaker_needs_review = True
            self.speaker_reviewed_by_user = None
            self.speaker_fallback_reason = self.speaker_fallback_reason or "speaker_assignment_missing"
        elif self.speaker_reviewed_by_user:
            self.speaker_needs_review = False
            self.speaker_fallback_reason = None
        elif not self.speaker_needs_review:
            # Explicitly confirmed ownership supersedes the previous fallback cause.
            self.speaker_fallback_reason = None
        return self

    @property
    def dub_start(self) -> float:
        return self.speech_cue.speech_start if self.speech_cue else self.start

    @property
    def dub_end(self) -> float:
        return self.speech_cue.latest_end if self.speech_cue else self.end

    def invalidate_speech_cue(self) -> None:
        self.speech_cue = None
        self.source_audio_start = self.source_audio_end = None
        self.overlap_status = "unchecked"
        self.overlap_turns = []
        self.training_excluded = True
        self.training_exclusion_reasons = ["timing_changed"]

    def invalidate_audio(self) -> None:
        self.tts_wav = None
        self.applied_speed_factor = None
        self.tts_source_rms_dbfs = None
        self.actual_duration = round(self.end - self.start, 3) if self.keep_original else None
        self.status = "ready" if self.keep_original else "pending"


class ModelParameters(BaseModel):
    """Optional project overrides. Empty values inherit the runtime defaults."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    banquet_hop_seconds: float | None = Field(default=None, ge=0.25, le=4)
    asr_vad_threshold: float | None = Field(default=None, gt=0, lt=1)
    asr_recheck_vad_threshold: float | None = Field(default=None, gt=0, lt=1)
    diarizen_ahc_threshold: float | None = Field(default=None, gt=0, le=1)
    diarizen_fa: float | None = Field(default=None, gt=0, le=1)
    diarizen_fb: float | None = Field(default=None, gt=0, le=15)
    tts_temperature: float | None = Field(default=None, gt=0, le=2)
    tts_top_k: int | None = Field(default=None, ge=1, le=100, strict=True)
    tts_top_p: float | None = Field(default=None, gt=0, le=1)
    tts_repetition_penalty: float | None = Field(default=None, ge=1, le=2)

    @model_validator(mode="after")
    def validate_vad_order(self) -> "ModelParameters":
        if (self.asr_recheck_vad_threshold or 0.85) < (self.asr_vad_threshold or 0.65):
            raise ValueError("复查 VAD 阈值须大于或等于初切 VAD 阈值")
        return self


class ProjectScript(BaseModel):
    """全链路唯一真相源：script.json 顶层契约模型。"""

    project_id: str = Field(min_length=1, description="项目唯一标识")
    mode: ProjectMode = Field(default="video_dubbing", description="工作模式")
    parse_backend: Literal["moss", "whisperx_diarizen"] = "moss"
    model_parameters: ModelParameters | None = None
    media: MediaInfo
    source_lang: str | None = None
    glossary: Dict[str, str] = Field(default_factory=dict, json_schema_extra={"default": {}})
    glossary_zh: Dict[str, str] = Field(
        default_factory=dict, json_schema_extra={"default": {}},
        description="术语的中文朗读读法，仅在 GPT-SoVITS 中文配音时替换拉丁原文；CosyVoice3 保留原文",
    )
    show_bible: Optional[Dict[str, Any]] = Field(
        default=None, description="导演分析生成的全片设定表（供后续改写与自动质检复用）",
    )
    characters: Dict[str, CharacterConfig] = Field(
        default_factory=dict, json_schema_extra={"default": {}},
    )
    evidence: SourceEvidence | None = None
    segments: List[Segment] = Field(default_factory=list, json_schema_extra={"default": []})
    stage: Optional[StageConfig] = Field(
        default=None,
        description="2.5D 可自定义虚拟舞台场景与编排配置",
    )

    @property
    def uses_full_diarizen(self) -> bool:
        return self.evidence is not None and any(
            item.stage == "diarization" and item.parameters.get("activity_kind") == "official_frame_activity"
            for item in self.evidence.provenance
        )

    @model_validator(mode="after")
    def _validate_unique_segment_ids(self) -> "ProjectScript":
        seen: set[int] = set()
        for seg in self.segments:
            if seg.id in seen:
                raise ValueError(f"Duplicate segment id: {seg.id}")
            seen.add(seg.id)
        return self


    @model_validator(mode="after")
    def _evidence_segment_links(self) -> "ProjectScript":
        if self.evidence is None:
            return self
        available = {
            "source_token_ids": {item.id for item in self.evidence.source_tokens},
            "source_turn_ids": {item.id for item in self.evidence.source_turns},
            "translation_unit_ids": {item.id for item in self.evidence.translation_units},
            "performance_unit_ids": {item.id for item in self.evidence.performance_units},
        }
        segment_ids = {segment.id for segment in self.segments}
        for segment in self.segments:
            for name, ids in available.items():
                if not set(getattr(segment, name)) <= ids:
                    raise ValueError(f"Segment {segment.id}: dangling {name}")
        for unit in [*self.evidence.translation_units, *self.evidence.performance_units]:
            if not set(unit.segment_ids) <= segment_ids:
                unit.segment_ids = [sid for sid in unit.segment_ids if sid in segment_ids]
        return self


# ---------------------------------------------------------------------------
# REST API 与 Agent 工具请求/响应模型
# ---------------------------------------------------------------------------


class ReadinessInfo(BaseModel):
    """后端外部依赖与环境就绪状态。"""

    ffmpeg: bool
    tts_service: bool
    tts_auto_manage: bool
    tts_url: str
    llm_configured: bool
    hf_token_configured: bool
    banquet_configured: bool
    env_parse_python: str


class HealthResponse(BaseModel):
    """健康检查响应。"""

    status: str
    busy: bool
    workspace_dir: str
    assets_dir: str
    readiness: ReadinessInfo


class GpuDevice(BaseModel):
    """单张 NVIDIA GPU 显存状态（MiB）。"""

    name: str
    used_mib: int
    total_mib: int


class GpuStatusResponse(BaseModel):
    """GPU 显存状态列表响应。"""

    devices: List[GpuDevice] = Field(default_factory=list, json_schema_extra={"default": []})


class ProjectListResponse(BaseModel):
    """项目列表响应。"""

    projects: List[str] = Field(default_factory=list, json_schema_extra={"default": []})


class ReferenceUploadResponse(BaseModel):
    """参考音上传响应。"""

    wav: str


class UploadResponse(BaseModel):
    """项目媒体上传响应。"""

    project_id: str
    media_url: str
    duration: float


class ParseStatusResponse(BaseModel):
    """离线解析进度与日志响应。"""

    active: bool
    project_id: Optional[str] = None
    stage: str
    logs: List[str] = Field(default_factory=list, json_schema_extra={"default": []})
    log_count: int = 0
    error: Optional[str] = None
    updated_at: float


class ParseRequest(BaseModel):
    """触发上游 parse_worker.py 解析请求参数。"""

    source_lang: Optional[Literal["zh", "en", "ja", "ko", "yue"]] = Field(
        default=None, description="User-declared source audio language; never inferred from target language",
    )
    target_lang: str = Field(default="zh", description="目标翻译语种")
    parse_backend: Literal["moss", "whisperx_diarizen"] | None = None
    compute_type: Optional[Literal["float16", "int8_float16", "int8", "float32"]] = Field(
        default=None, description="Whisper 转写计算精度（仅 whisperx_diarizen 生效）",
    )
    device: Optional[Literal["auto", "cuda", "cpu"]] = Field(
        default=None, description="推理计算设备（auto / cuda / cpu）",
    )
    skip_llm: bool = Field(default=False, description="仅执行音轨分离与识别切分，跳过阶段翻译")
    whisper_model: Optional[str] = Field(default=None, description="可选覆盖本地 Faster-Whisper 模型目录或名称")
    diarizen_ahc_threshold: Optional[float] = Field(default=None, gt=0, le=1, description="DiariZen AHC 聚类距离阈值（越小越细）")
    diarizen_fa: Optional[float] = Field(default=None, gt=0, le=1, description="DiariZen VBx 说话人先验开关 Fa")
    diarizen_fb: Optional[float] = Field(default=None, gt=0, le=15, description="DiariZen VBx 聚类约束权重 Fb（越小越细）")
    reuse_stems: bool = Field(default=False, description="复用项目已有对白/伴奏四轨，跳过 Banquet 重复分离")
    natural_polish: bool = Field(default=True, description="是否启用全片剧本分析与口语润色")
    web_search: bool = Field(default=False, description="是否启用联网校对专有名词与译名")


class SegmentPatch(BaseModel):
    """单句或批量更新字段补丁（仅提供需修改的字段）。"""

    id: int = Field(ge=0)
    start: Optional[float] = Field(default=None, ge=0.0)
    end: Optional[float] = Field(default=None, gt=0.0)
    speaker: Optional[str] = None
    orig_text: Optional[str] = None
    segment_timing_needs_review: Optional[bool] = None
    alignment_needs_review: Optional[bool] = None
    speaker_needs_review: Optional[bool] = None
    speaker_reviewed_by_user: bool | None = None
    target_text: Optional[str] = None
    target_lang: Optional[str] = None
    emotion: Optional[EmotionType] = None
    action: Optional[str] = None
    keep_original: Optional[bool] = None
    speed_factor: Optional[float] = Field(default=None, ge=0.5, le=2.0)


class SynthesizeRequest(BaseModel):
    """批量或单句语音合成请求。"""

    segment_ids: Optional[List[int]] = Field(
        default=None,
        description="待合成片段 ID 列表；为空时合成全部 status != ready 且非 keep_original 的片段",
    )
    auto_agent_qa: bool = Field(
        default=False,
        description="合成后是否自动执行 Director/Agent 质检与局部调优闭环",
    )


class TranslationRequest(BaseModel):
    """Translate saved source dialogue without running media parsing again."""

    target_lang: Optional[str] = Field(
        default=None, min_length=1, max_length=32, pattern=r"^[A-Za-z][A-Za-z0-9_-]*$",
        description="Override target language for successfully translated segments only; omit to keep each segment language",
    )
    natural_polish: bool = Field(default=False, description="是否启用全片剧本分析与口语润色")
    web_search: bool = Field(default=False, description="是否启用联网校对专有名词与译名")
    segment_ids: Optional[List[int]] = Field(
        default=None, min_length=1,
        description="只重译这些片段（仍用全片对白作上下文）；省略则重译全部片段",
    )


class TranslationResponse(BaseModel):
    script: ProjectScript
    translated_ids: list[int]
    skipped_count: int
    errors: List[str] = Field(default_factory=list, json_schema_extra={"default": []})


class ReferencePreview(EmotionRef):
    segment_ids: list[int]


class SegmentDurationCheck(BaseModel):
    """单句时长质检报告（用于双向时长约束反思闭环）。"""

    segment_id: int
    slot_duration: float
    actual_duration: float
    fill_ratio: float
    duration_state: Literal["too_short", "normal", "too_long"]
    overflow_ratio: float
    overflow_seconds: float
    needs_reflection: bool


class SynthesizeResponse(BaseModel):
    """语音合成接口返回结果。"""

    project_id: str
    synthesized_ids: List[int] = Field(default_factory=list, json_schema_extra={"default": []})
    overflow_segments: List[SegmentDurationCheck] = Field(
        default_factory=list, json_schema_extra={"default": []},
    )
    errors: List[str] = Field(default_factory=list, json_schema_extra={"default": []})
    qa_summary: Optional[str] = Field(default=None, description="合成后 Agent 自动质检与调优摘要")
    script: ProjectScript


class ClearDubbingRequest(BaseModel):
    """清除已生成配音音频及可选解绑角色微调权重的请求。"""

    segment_ids: Optional[List[int]] = Field(
        default=None,
        description="待清除配音的片段 ID 列表；为空时按 speaker 或全片范围清除",
    )
    speaker: Optional[str] = Field(
        default=None,
        description="仅清除指定角色名下片段（与 segment_ids 均为空时清除全片）",
    )
    clear_finetune_weights: bool = Field(
        default=False,
        description="同时清空目标角色绑定的 GPT-SoVITS v2/v5 微调权重路径",
    )
    delete_files: bool = Field(
        default=True,
        description="同时删除 workspace/{project_id}/tts/ 下对应的配音 WAV 文件",
    )


class ClearDubbingResponse(BaseModel):
    """清除配音状态返回结果。"""

    project_id: str
    cleared_segment_ids: List[int] = Field(default_factory=list, json_schema_extra={"default": []})
    cleared_speakers: List[str] = Field(default_factory=list, json_schema_extra={"default": []})
    deleted_files: int = 0
    script: ProjectScript


class AgentAutoQaRequest(BaseModel):
    """触发全片 Agent 自动诊断与调优闭环请求。"""

    max_rounds: int = Field(default=2, ge=1, le=4, description="最多自动诊断调优轮数")
    auto_synthesize: bool = Field(default=True, description="调优修改后是否自动触发局部重合成")


class ReRefineRequest(BaseModel):
    """按最新声学切分算法重切已有项目（不重新解析媒体）。"""

    dry_run: bool = Field(default=False, description="仅预览重切结果，不写盘")


class ReRefineResponse(BaseModel):
    project_id: str
    before_count: int
    after_count: int
    changed_ids: List[int] = Field(default_factory=list)
    new_ids: List[int] = Field(default_factory=list)
    invalidated_ids: List[int] = Field(default_factory=list)
    chained_timestamps: bool = False
    notes: List[str] = Field(default_factory=list)
    script: ProjectScript


class ReanalyzeAcousticsResponse(BaseModel):
    project_id: str
    analyzed_segments: int
    ser_active: bool
    script: ProjectScript


class SpeakerVerifyRequest(BaseModel):
    """声纹校验：用已捆绑 ERes2NetV2 复核 MOSS 说话人标签与参考音纯度。"""

    segment_ids: Optional[List[int]] = None
    mark_review: bool = Field(default=True, description="对低置信片段写入 speaker_needs_review")


class SpeakerVerifySegment(BaseModel):
    segment_id: int
    speaker: str
    best_speaker: str
    own_similarity: float
    best_similarity: float
    margin: float
    suspicious: bool


class SpeakerVerifyReference(BaseModel):
    speaker: str
    emotion: str
    own_similarity: float
    best_speaker: str
    best_similarity: float
    suspicious: bool


class SpeakerVerifyResponse(BaseModel):
    project_id: str
    status: str
    model: str = "eres2netv2"
    segments: List[SpeakerVerifySegment] = Field(default_factory=list)
    references: List[SpeakerVerifyReference] = Field(default_factory=list)
    merge_candidates: List[List[str]] = Field(default_factory=list)
    marked_review_ids: List[int] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    script: Optional[ProjectScript] = None


class ActivityEntry(BaseModel):
    """项目统一活动时间线的一条日志。"""

    seq: int
    ts: float
    stage: str = Field(description="parse/translate/synthesize/finetune/qa/segment/export/system")
    level: str = Field(default="info", pattern="^(info|success|warn|error)$")
    message: str


class ActivityLogResponse(BaseModel):
    """后端权威的项目运行日志：前端关闭后重开可恢复「跑到哪了」。"""

    project_id: str
    running_stage: Optional[str] = Field(default=None, description="当前正在执行的阶段，空闲为 null")
    last_seq: int = Field(description="最新日志序号，前端用 since_seq 增量拉取")
    entries: List[ActivityEntry] = Field(default_factory=list)
    updated_at: float


class ProjectMetricsResponse(BaseModel):
    """项目质量看板：切分、时长贴合、音频健康、参考覆盖与问题统计。"""

    project_id: str
    generated_at: float
    segment_count: int
    duration: float
    segmentation: Dict[str, Any] = Field(default_factory=dict)
    duration_fit: Dict[str, Any] = Field(default_factory=dict)
    audio_health: Dict[str, Any] = Field(default_factory=dict)
    source_gaps: Dict[str, Any] = Field(default_factory=dict)
    references: Dict[str, Any] = Field(default_factory=dict)
    issues: Dict[str, Any] = Field(default_factory=dict)


class AgentChatRequest(BaseModel):
    """自然语言剪辑 Agent 对话请求。"""

    message: str = Field(min_length=1, description="用户自然语言编辑指令")
    auto_synthesize: bool = Field(default=True, description="修改后是否允许 Agent 自动触发合成与时长反思闭环")


class ToolCallLog(BaseModel):
    """供前端 AgentChat 展示的工具调用审计日志。"""

    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict, json_schema_extra={"default": {}})
    result_summary: str = ""


class AgentChatResponse(BaseModel):
    """Agent 对话接口返回结果。"""

    project_id: str
    reply: str
    tool_logs: List[ToolCallLog] = Field(default_factory=list, json_schema_extra={"default": []})
    synthesized_ids: List[int] = Field(default_factory=list, json_schema_extra={"default": []})
    script: ProjectScript


class ExportDirOption(BaseModel):
    """前端导出弹窗可选本机目录。"""

    label: str
    path: str


class ExportDirsResponse(BaseModel):
    """工作区与本机推荐导出目录列表。"""

    workspace_dir: str
    suggested_dirs: List[ExportDirOption] = Field(
        default_factory=list, json_schema_extra={"default": []},
    )


class RenderRequest(BaseModel):
    """成片导出混音请求。"""

    burn_watermark: bool = Field(
        default=False,
        description="为 True 时通过重编码烧录“AI 合成语音”硬水印；False 时使用 -c:v copy 快速无损导出",
    )
    burn_subtitles: SubtitleBurnMode = Field(
        default="none",
        description="是否将 ASS 字幕烧录进成片画面：none / source / target / bilingual",
    )
    export_ass_sidecar: Optional[SubtitleLayout] = Field(
        default=None,
        description="可选：同步导出同名外挂 ASS 字幕（source / target / bilingual）",
    )
    auto_ducking: Optional[bool] = Field(
        default=None,
        description="是否启用 BGM 自动闪避；为空时沿用 script.media.auto_ducking",
    )
    auto_fit_overflow: bool = Field(
        default=True,
        description="导出时对轻微侵入下一句或片尾的片段自动温和变速贴合（最高 1.35x）",
    )
    output_filename: Optional[str] = Field(
        default=None,
        description="可选自定义输出文件名（如 my_dub.mp4）",
    )
    output_dir: Optional[str] = Field(
        default=None,
        description="可选本机额外保存目录绝对路径（支持 ~ 展开）",
    )
    range_start: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="可选导出起始时间（秒）；为空时从 0.0 开始",
    )
    range_end: Optional[float] = Field(
        default=None,
        gt=0.0,
        description="可选导出结束时间（秒）；为空时导出至媒体结尾",
    )

    @model_validator(mode="after")
    def _validate_range(self) -> "RenderRequest":
        if (
            self.range_start is not None
            and self.range_end is not None
            and self.range_end <= self.range_start
        ):
            raise ValueError("导出区间结束时间必须大于开始时间")
        return self


class RenderResponse(BaseModel):
    """成片导出返回结果。"""

    project_id: str
    output_video: str
    duration: float
    burn_watermark: bool
    burn_subtitles: SubtitleBurnMode = "none"
    auto_ducking: bool = True
    saved_path: str = ""
    subtitle_url: Optional[str] = None
    subtitle_saved_path: Optional[str] = None


class ScriptSnapshotMeta(BaseModel):
    """剧本历史快照元数据。"""

    snapshot_id: str
    created_at: str
    label: str = "手动保存"
    segment_count: int = Field(ge=0)


class ScriptSnapshotListResponse(BaseModel):
    """项目历史快照列表响应。"""

    project_id: str
    snapshots: List[ScriptSnapshotMeta] = Field(
        default_factory=list, json_schema_extra={"default": []},
    )


class VoicePreset(BaseModel):
    """跨项目全局音色预设契约。"""

    preset_id: str
    name: str = Field(min_length=1)
    speaking_style: str = ""
    gpt_weights: Optional[str] = None
    sovits_weights: Optional[str] = None
    emotion_refs: Dict[EmotionType, EmotionRef] = Field(
        default_factory=dict, json_schema_extra={"default": {}},
    )
    created_at: str


class VoicePresetCreateRequest(BaseModel):
    """创建跨项目音色预设请求。"""

    name: str = Field(min_length=1, max_length=80)
    speaking_style: str = ""
    gpt_weights: Optional[str] = None
    sovits_weights: Optional[str] = None
    emotion_refs: Dict[EmotionType, EmotionRef] = Field(
        default_factory=dict, json_schema_extra={"default": {}},
    )


class VoicePresetListResponse(BaseModel):
    """全局音色预设列表响应。"""

    presets: List[VoicePreset] = Field(
        default_factory=list, json_schema_extra={"default": []},
    )


class VoicePresetDeleteResponse(BaseModel):
    """删除音色预设响应。"""

    deleted_id: str


class StageLive2DAsset(BaseModel):
    """已扫描或用户上传的 Live2D 模型资产元数据。"""

    id: str
    label: str
    url: str
    format: Literal["cubism4", "cubism2"] = "cubism4"
    size_mb: float = 0.0
    expressions: List[str] = Field(default_factory=list, json_schema_extra={"default": []})
    motion_groups: List[str] = Field(default_factory=list, json_schema_extra={"default": []})
    parameter_count: int = 0


class StageSpritePackAsset(BaseModel):
    """2D 立绘 / PNGTuber 资源包资产元数据。"""

    id: str
    label: str
    preview_url: str
    sprite_pack: SpritePackConfig
    size_mb: float = 0.0
    created_at: str = ""


class StageMediaAsset(BaseModel):
    """舞台背景、道具、台标或演播大屏媒体资产元数据。"""

    id: str
    label: str
    url: str
    kind: Literal["image", "video", "builtin_svg"] = "image"
    category: Literal["backdrop", "prop", "screen", "logo"] = "prop"
    scope: Literal["global", "project", "builtin"] = "global"
    size_mb: float = 0.0
    builtin: bool = False
    created_at: str = ""


class StageAssetsResponse(BaseModel):
    """舞台资产库总览响应。"""

    live2d: List[StageLive2DAsset] = Field(default_factory=list, json_schema_extra={"default": []})
    sprites: List[StageSpritePackAsset] = Field(default_factory=list, json_schema_extra={"default": []})
    media: List[StageMediaAsset] = Field(default_factory=list, json_schema_extra={"default": []})
    builtin_props: List[StageMediaAsset] = Field(default_factory=list, json_schema_extra={"default": []})


class StageAssetDeleteResponse(BaseModel):
    """删除舞台资产响应。"""

    deleted_kind: str
    deleted_id: str


class StagePreset(BaseModel):
    """内置或用户保存的跨项目虚拟舞台模板。"""

    preset_id: str
    name: str = Field(min_length=1)
    description: str = ""
    builtin: bool = False
    created_at: str = ""
    stage: StageConfig


class StagePresetCreateRequest(BaseModel):
    """将当前项目舞台另存为全局模板请求。"""

    name: str = Field(min_length=1, max_length=80)
    description: str = ""
    stage: StageConfig
    detach_speakers: bool = True


class StagePresetListResponse(BaseModel):
    """舞台模板列表响应（内置模板 + 用户自定义模板）。"""

    presets: List[StagePreset] = Field(default_factory=list, json_schema_extra={"default": []})


class StagePresetDeleteResponse(BaseModel):
    """删除用户自定义舞台模板响应。"""

    deleted_id: str


class StageAutoDirectRequest(BaseModel):
    """一键 AI 舞台导演自动排演请求。"""

    replace_cues: bool = True
    update_actions: bool = True
    min_camera_hold_sec: float = Field(default=3.0, ge=1.0, le=15.0)
    style_hint: str = ""


class StageAutoDirectResponse(BaseModel):
    """一键 AI 舞台导演自动排演返回结果。"""

    project_id: str
    used_llm: bool = True
    updated_actions: int = 0
    camera_cues: int = 0
    media_cues: int = 0
    lighting_cues: int = 0
    summary: str
    script: ProjectScript
