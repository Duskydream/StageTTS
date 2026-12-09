![StageTTS 主架构图：script.json 连接声学解析与双模生产](assets/main_architecture.png)

# StageTTS — 本地可控的多角色视频配音与虚拟演播平台

> **《人工智能专业导论》课程落地项目 · 单卡 8GB 消费级显存全流程音视频生产工作台**  
> StageTTS 将「**音轨四轨分离 → 双引擎语音识别与说话人聚类 → 声学精细切分 → 源声证据留存 → 双层导演制口语译制 → 三引擎 TTS 配音与角色微调 → 自主质检 Agent 闭环 → 电影级混音字幕导出与 Live2D 虚拟演播室**」打通为一条全本地可控的生产级流水线，全链路以 [`workspace/{project_id}/script.json`](ARCHITECTURE.md) 作为唯一真相源（Single Source of Truth）。

> **在线预览演示文稿**：[https://duskydream.github.io/StageTTS/](https://duskydream.github.io/StageTTS/)

---

## 目录索引（可兼作项目介绍视频分镜大纲）

- [0. 项目定位：解决什么问题？](#0-项目定位解决什么问题)
- [1. 系统端到端全流程总览](#1-系统端到端全流程总览)
- [2. 分阶段技术深度拆解（Stage 0 – Stage 7）](#2-分阶段技术深度拆解stage-0--stage-7)
  - [Stage 0 · 媒体接入、多视频合集与工程管理](#stage-0--媒体接入多视频合集与工程管理)
  - [Stage 1 · 电影级四轨音频分离（Banquet）](#stage-1--电影级四轨音频分离banquet)
  - [Stage 2 · 双解析引擎（MOSS / DiariZen Large v2）与声学精修](#stage-2--双解析引擎moss--diarizen-large-v2与声学精修)
  - [Stage 3 · 源声证据留存（Evidence）与声学情绪/韵律分析](#stage-3--源声证据留存evidence与声学情绪韵律分析)
  - [Stage 4 · 双层 LLM 导演制口语译制与文本规范化](#stage-4--双层-llm-导演制口语译制与文本规范化)
  - [Stage 5 · 三引擎配音合成、Few-shot 角色微调与时长闭环](#stage-5--三引擎配音合成few-shot-角色微调与时长闭环)
  - [Stage 6 · 自主质检 Agent 闭环、声纹校验与质量看板](#stage-6--自主质检-agent-闭环声纹校验与质量看板)
  - [Stage 7 · 模式 A 多轨混音导出 & 模式 B 虚拟演播室渲染](#stage-7--模式-a-多轨混音导出--模式-b-虚拟演播室渲染)
- [3. 专业交互工作台全览（Frontend Workbench）](#3-专业交互工作台全览frontend-workbench)
- [4. 核心工程架构：8GB 显存串行接力、环境隔离与数据契约](#4-核心工程架构8gb-显存串行接力环境隔离与数据契约)
- [5. 客观金标评测与 AutoML 稳健选参实测](#5-客观金标评测与-automl-稳健选参实测)
- [6. 快速开始（Quick Start）](#6-快速开始quick-start)
- [7. 文档导航、仓库完整结构与核心 API 速查](#7-文档导航仓库完整结构与核心-api-速查)
- [8. 自动化测试清单](#8-自动化测试清单)
- [9. AI 伦理与合规声明](#9-ai-伦理与合规声明)

---

## 0. 项目定位：解决什么问题？

传统「一键 AI 视频配音」工具通常把音轨处理、翻译和语音合成塞进一个黑盒，导致创作者频频陷入「抽卡式返工」。**StageTTS** 的设计目标是：**在单卡 8GB 显存（如 RTX 5060 Laptop / RTX 4060 8GB）即可稳定运行的前提下，把全链路精细控制权交还给创作者**：

| 传统一键配音痛点 | StageTTS 的针对性解决方案 |
| :--- | :--- |
| **1. 音轨混杂粘连**：直接对混音轨提取人声或替换配音，破坏原片 BGM、歌声与环境音效 | **Banquet 四轨分离**为独立 `dialogue / singing / music / effects`，保留纯净氛围并用 FFmpeg 人声自动闪避精确回混 |
| **2. 多角色与叠话错分**：跨镜头的角色编号漂移、短句被切得支离破碎、句中断裂停顿失调 | **双解析引擎协同定位**：支持 **MOSS 联合识别 + 三级声学合并/静音谷拆分** 与 **DiariZen Large v2 (WavLM + VBx) + Faster-Whisper** |
| **3. 音画时长严重错位**：书面直译字数爆炸，强行全句高倍速压缩导致「电子机器人机械音」 | **导演制口语时长预算 + 句尾静音安全宽限（≤ 0.45s） + `0.88–1.15x` 温和调速 + 双向 LLM 改写闭环** |
| **4. 音色串角 / 乱码翻车**：无质检裸调模型，出现角色串音、参考音含杂音或切换引擎参数冲突 | **三级参考音自动筛选与响度归一** + **ERes2NetV2 声纹校验** + **引擎级能力门控**（防 V5 多参考电流音故障） |
| **5. 黑盒不可精修与高显存门槛**：无法单句改词/切换情绪/保留原声笑叹；大模型常驻爆显存 | **Premiere 式 NLE 时间轴 + ComfyUI 节点流 + 自主 Agent 原子工具 + 8GB 显存全局互斥锁子进程接力** |

### 一套引擎，原生双模
- **模式 A · `video_dubbing`（电影级多角色视频重配）**：面向外语课程、纪录片/访谈、科普视频、动漫与影视切片。保留原画、伴奏与可选原声片段（`keep_original`），输出带高精度自动字幕的多轨混音成片。
- **模式 B · `virtual_stage`（实时声画联动虚拟演播室）**：在同一个 `script.json` 工程上无缝切换。内置 PixiJS 舞台引擎，支持 **Live2D / 2D 精灵立绘包 / 自定义背景**、Web Audio `AnalyserNode` 实时音频 RMS 驱动嘴型、按台词时间轴触发情绪与舞台动作 Cue，并支持导出独立舞台成片。

---

## 1. 系统端到端全流程总览

```text
  视频 / 音频 / 多视频合集输入 (+ 可选外挂参考字幕)
    │
    ▼  [Stage 0] 媒体探测与工程初始化 (`backend/main.py`, `multi_video_import.py`)
    │            FFmpeg 抽取 48k/16k 源音频、探测编码/帧率/时长、初始化 `workspace/{id}/`
    ▼  [Stage 1] Banquet 四轨分离 (`workers/banquet_worker.py`, 可选 `--reuse-stems` 跳过重分)
    │            分离为 dialogue / singing / music / effects，长音频约每 5 分钟静音谷分块无损拼接
    ▼  [Stage 2] 双解析引擎二选一（节点流 & API 支持实时切换）
    │            ├─ 路线 A：MOSS-Transcribe-Diarize 联合识别 (`workers/parse_worker.py`, `moss_worker.py`)
    │            │           └─ `moss_segmentation.py`：边界吸附 → 三级合并 → >14s 静音谷拆分 → 尾静音裁剪
    │            └─ 路线 B：DiariZen Large v2 + Faster-Whisper (`workers/parse_final_worker.py`, `diarizen_full_worker.py`)
    │                        └─ WavLM-Large 叠话/活动检测 → VBx 全局说话人聚类（可选 AutoML/预设）→ 逐段转写
    ▼  [Stage 3] 源声证据保留 & 声学情绪分析 (`evidence.py`, `emotion_worker.py`, `prosody_worker.py`)
    │            保留原始 ASR / diarization / 翻译溯源至 `script.evidence`，可选 emotion2vec+ 与 pYIN F0
    ▼  [Stage 4] 双层 LLM 导演制口语译制 (`translation.py`, `final_translation.py`, `text_normalization.py`)
    │            Pass 0 导演全局 `show_bible` → Pass 0.5 联网专名核验 → Pass 1 口语预算翻译 → Pass 2 导演润色与规范化
    ▼
  ═════════════  workspace/{project_id}/script.json (Pydantic v2 ↔ TypeScript 1:1 唯一真相源)  ═════════════
    ▼
    ▼  [Stage 5] 三引擎 TTS 配音 + 角色微调 + 时长闭环 (`tts_client.py`, `synthesis.py`, `gsv_finetune.py`)
    │            ├─ 引擎 1：GPT-SoVITS v2/v2Pro/v2ProPlus (9880) — 支持 5 维情绪路由、音色预设与 Few-shot 微调
    │            ├─ 引擎 2：CosyVoice 3 (9881) — 低显存 fp16 零样本 / instruct2 情绪指令 / 说话人缓存
    │            ├─ 引擎 3：GPT-SoVITS V5 v5dev (9882) — 独立配置 `tts_v5.yaml` + 引擎级多参考隔离保护
    │            └─ 闭环控制：按角色分组合成（权重仅切 1 次）→ 压缩内部长静音 → 尾音安全宽限 + 改写 + `0.88–1.15x` 调速
    ▼  [Stage 6] 自主质检 Agent 闭环 & ERes2NetV2 声纹校验 (`backend/agent/`, `speaker_verification.py`, `project_metrics.py`)
    │            全片体检 → 拆/合/改词确定性工具 → 局部重配 → 声纹串角复核 → `GET /metrics` 看板与历史快照回滚
    ▼  [Stage 7] 双模成片渲染导出 (`media_mixer.py`, `subtitles.py`, `stage_exporter.py`)
                 ├─ [模式 A] FFmpeg `amix` 多轨混音 + 自动闪避 + 响度匹配 + 溢出贴合 + 自适应 ASS 字幕 → `output.mp4`
                 └─ [模式 B] Live2D / 2D 立绘虚拟演播室实时演出 & 舞台视频导出
```

---

## 2. 分阶段技术深度拆解（Stage 0 – Stage 7）

### Stage 0 · 媒体接入、多视频合集与工程管理

- **单视频与多视频合集导入**：支持单文件上传（`POST /api/projects/upload`）及多视频按序拼接合集导入（`POST /api/projects/upload-videos`，[`backend/services/multi_video_import.py`](backend/services/multi_video_import.py)），自动统一编码并合并时间轴。
- **可选参考字幕挂接**：通过 `POST /api/projects/{project_id}/subtitle-reference/{language}` 上传已有 SRT/ASS/VTT 外挂字幕作为校对或翻译辅助参考。
- **项目安全管理与路径迁移**：`PUT /api/projects/{project_id}/rename`（[`backend/services/project_rename.py`](backend/services/project_rename.py)）支持重命名项目目录并同步重写 `script.json` 内部全部相对与媒体引用路径；所有文件系统访问统一经过 `resolve_media_path` 沙箱越界校验。

---

### Stage 1 · 电影级四轨音频分离（Banquet）

- **四轨高精度分离**：[`workers/banquet_worker.py`](workers/banquet_worker.py) 基于 Bandsplit Query-based Source Separation（Banquet / Bandit-v2），将源音频精准分离为 **对白（`dialogue`）**、**歌声（`singing`）**、**伴奏（`music`）** 与 **环境音效（`effects`）** 四个独立音轨。
- **长片静音谷分块无缝拼接**：针对超长视频在显存受限设备易 OOM 的问题，在约 5 分钟（300s）窗口边界自动检索最低能量静音谷作为切分点，分块推理后无缝拼接回完整时间轴，彻底消除分块接缝爆音。
- **节点级音轨复用（`--reuse-stems`）**：在节点流或 `POST /api/projects/{project_id}/parse` 中开启「复用已分离音轨」后，若工程目录下已存在完整四轨 WAV，将直接跳过 Stage 1 耗时分离，直接切换或重跑后续 ASR/聚类路线，节省大量调试时间。

---

### Stage 2 · 双解析引擎（MOSS / DiariZen Large v2）与声学精修

StageTTS 不绑定单一解析器，而是提供**两条互补的独立解析路线**，支持在工作流「识别/解析节点」或 API 参数 `parse_backend` 中自由切换：

#### 路线 A：MOSS-Transcribe-Diarize 联合识别 + 四步声学精修
- **固定已审核模型契约**：[`workers/parse_worker.py`](workers/parse_worker.py) + [`workers/moss_worker.py`](workers/moss_worker.py) 运行在独立的 Python 3.12 CUDA 环境（`env_parse`），锁定 HuggingFace 模型 [`OpenMOSS-Team/MOSS-Transcribe-Diarize`](docs/moss_setup.md) 已审核不可变 revision `10304d926740cf5a5cee05a268086e3265197910`（BF16 + SDPA，60s 音频实测峰值显存仅 **1.965 GiB**，应用层支持最长 90 分钟 / 5400s 预算）。
- **直击原生输出痛点的四步声学精修（[`workers/moss_segmentation.py`](workers/moss_segmentation.py)）**：原始端到端模型常产生「句中硬断（无标点换行）」、「紧邻碎短句」、「超长独白（>14s）」、「时间戳前后紧贴粘连」等问题。StageTTS 在 `refine_moss_segments` 中执行严格的确定性后处理：
  1. **声学能量边界吸附（Acoustic Boundary Snapping）**：基于对话轨 10ms RMS 包络线，将漂移到静默区或气口中央的起止时间戳贴合至真实发声边缘。
  2. **三级智能合并（Three-Tier Smart Merge，支持 `-0.15s` 微重叠容错与中西文空格规范拼接 `_join_text`）**：
     - **句中断裂合并（Mid-Sentence Continuation）**：针对前句末尾缺少终端标点（`。！？；.!?;…`）且同说话人间隔 `gap <= 0.75s`、合并后总长 `<= 14.0s` 的断裂句自动缝合（在 VoxConverse 实测中将句中断裂从 **195 处降至 10 处，降幅 -94.9%**）。
     - **紧邻短句合并（Short Tight Merge）**：合并间隔 `gap <= 0.35s`、至少一方短于 `2.8s` 且合并总长 `<= 11.0s` 的同角色邻近短句。
     - **极短碎片合并（Fragmented Merge）**：吸收 `< 2.5s` / `< 1.25s` 极短孤立碎片（`gap <= 0.65s, total <= 13.0s`，即使缺失声学包络文件同样生效）。
  3. **超长独白静音谷点递归拆分**：对仍超过 `14.0s` 的超长段，在内部寻找真实停顿（`>= 0.4s` 静音谷）联合标点强弱评分做最多 `MAX_SPLIT_DEPTH = 4` 层递归切分，绝不在无停顿音节中间硬切。
  4. **链式时间戳排查与尾部静音回收**：检测相邻片段 `end == next.start` 的链式贴合（容差 `0.02s`）并裁去多余尾部静音（`> 0.35s` 保留 `0.12s`），防止空洞时间膨胀导致译文翻译过长或错误触发减速。
- **一键重新切分（Re-Refine）**：旧项目通过 `POST /api/projects/{project_id}/re-refine`（[`backend/services/re_refine.py`](backend/services/re_refine.py)）即可按最新切分规则重切，并自动执行多对一中文译文拼接与 `evidence` 溯源重映射。

#### 路线 B：完整 DiariZen Large v2 + Faster-Whisper 音频优先流水线
- **架构与模型**：[`workers/parse_final_worker.py`](workers/parse_final_worker.py) + [`workers/diarizen_full_worker.py`](workers/diarizen_full_worker.py) 在独立环境（`env_final_parse` / `.venv-diarizen`）中以**纯声学精度优先**运行，详见 [`docs/diarizen_setup.md`](docs/diarizen_setup.md)：
  - 先使用固定 revision 的 **DiariZen Large v2**（WavLM-Large + Conformer + EEND 本地叠话活动检测 + WeSpeaker ResNet34-LM 声纹 + PLDA + VBx 全局聚类）得到高精度毫秒级说话人活动区间与全片统一角色 ID；
  - 对非叠话原声裁切保留至多 2.0s 防截尾余量（不超过至下一句的静音中点）；
  - 再由 **Faster-Whisper**（默认 `large-v3`，工作流节点支持切换模型大小、精度 `float16/int8/float32` 与设备 `auto/cuda/cpu`）在固定活动区间内高保真转写。
- **工程级聚类预设与后期重聚类**：工作流节点与后端支持 `default`（官方 AHC 0.60 / Fa 0.07 / Fb 0.80）、`anime_multi`（多角色动漫密集对话预设）、`fine`（细粒度拆分）与 `custom` 自定义阈值参数；解析完成后还可通过 `POST /api/projects/{project_id}/recluster`（[`backend/services/speaker_recluster.py`](backend/services/speaker_recluster.py)）直接复用声纹特征快速重聚类而无需重跑全片分离。
- **AutoML 弱标签参数选择（详见 [`docs/automl_math.md`](docs/automl_math.md)）**：研究如何仅利用原音轨派生的固定多视图 WeSpeaker 声纹锚点可靠性 $r_a$ 与软同人分数 $p_{ab}$，通过**最差留一录音均值（Worst Leave-One-Out Mean）**目标 $J(\theta) = \max_j \frac{1}{n-1}\sum_{i\neq j}(L_i(\theta) - L_i(\theta_0))$ 联合优选 $(\text{step}, \text{median}, \text{AHC}, F_a, F_b)$，有效抑制单条录音过拟合与坏参数陷阱。

---

### Stage 3 · 源声证据留存（Evidence）与声学情绪/韵律分析

- **可审计源声证据（`script.evidence`）**：[`backend/services/evidence.py`](backend/services/evidence.py) 将最原始的 ASR 文本、可重叠 diarization 活动区间、源 turn 及翻译单元/表演单元链接单独留存于 `evidence`，与前端可读写的 `segments` 解耦；面对未确认或低置信角色诚实保留 `UNKNOWN`，不向历史旧工程倒造假证据；前后端在删段、合段、拆段时会自动联动裁剪失效引用，避免编辑保存冲突。
- **可选声学情绪与韵律分析（M3）**：在独立分析环境（`env_analysis`）运行 [`workers/emotion_worker.py`](workers/emotion_worker.py)（基于显式授权本地 `emotion2vec+ base`）与 [`workers/prosody_worker.py`](workers/prosody_worker.py)（`librosa` pYIN 基频 F0、语速与停顿轮廓），写入片段声学档案并在前端 Inspector 展示；支持通过 `POST /api/projects/{project_id}/reanalyze-acoustics` 离线复测。

---

### Stage 4 · 双层 LLM 导演制口语译制与文本规范化

针对单层大模型直译「翻译腔重、称呼前后不一致、字数超标、读音多音字错误」的问题，[`backend/services/translation.py`](backend/services/translation.py) 与 [`backend/services/final_translation.py`](backend/services/final_translation.py) 设计了**总导演（Director LLM）+ 主翻译（Translator LLM）双层协同流水线**（设置页支持为两者分别配置独立模型、API 地址与 Key 并提供一键连通性测试 `POST /api/settings/llm/test`）：

1. **Pass 0 · 总导演全片统筹（`show_bible` 生成）**：通读全片原始台词与角色信息，自动生成全片设定集 `show_bible`——包含题材基调、核心世界观与场景氛围、人物性格与说话口癖（`speaking_style`）、角色间称呼规范，以及精确到每一句的 **`director_note`**（表演与语气指引）。
2. **Pass 0.5 · 可选免费联网专名核验**：启用「联网校对」后，通过 [`backend/services/web_search.py`](backend/services/web_search.py) 自动检索 Wikipedia 与 DuckDuckGo，校准人名、地名、招式名与专有术语，防止音译错位。
3. **Pass 1 · 翻译层上下文忠实初译**：按 25 句分批并附带上下文滑动窗口与本句口语时长字符预算，忠实还原语义、情感与人称称呼，并内建 **`CHINESE_PRONUNCIATION_GUIDE`** 提示易错生僻字与多音字的 TTS 同音规范。
4. **Pass 2 · 导演层口语润色、Pre-TTS QA 与确定性清洗**：结合时长预算做口语化紧缩，随后经 [`backend/services/text_normalization.py`](backend/services/text_normalization.py) 自动清理双选斜杠（如 `耳环／耳钉`）、编辑括号旁白注释以及短句尾拖沓省略号，确保送入 TTS 的文本干净自然；同时支持前端时间轴随时触发**单句重译**。

---

### Stage 5 · 三引擎配音合成、Few-shot 角色微调与时长闭环

#### 5.1 三大 TTS 引擎热切换与专属优化
StageTTS 支持在全局设置与工作流「语音合成节点」随时切换 3 套本地配音引擎（端口隔离，互不抢占）：

| 引擎标识 | 推理服务与默认端口 | 核心特性与工程优化 |
| :--- | :--- | :--- |
| **`gpt_sovits`** | `api_v2.py` (`127.0.0.1:9880`) | 支持 **`v2 / v2Pro / v2ProPlus`**，配合 `backend/tts_v2.yaml` 实现 8GB 轻量推理；支持 **5 维情绪参考路由**（`neutral / happy / angry / sad / whisper`）、全局音色预设库（`/api/voice-presets`）与 **Few-shot 角色微调训练** |
| **`cosyvoice3`** | [`workers/cosyvoice3_server.py`](workers/cosyvoice3_server.py) (`127.0.0.1:9881`) | 低显存 FP16 零样本与跨语种合成；支持 **`instruct2` 情绪控制指令** 与进程内说话人声纹特征缓存，适合海量配角即插即用 |
| **`gpt_sovits_v5`** | `api_v2.py` (`127.0.0.1:9882`) | 对接 `v5dev` 底模与 [`backend/tts_v5.yaml`](backend/tts_v5.yaml)，支持绑定角色专属 V5 微调权重；**内建引擎级 `_supports_aux_ref_audio` 门控**，自动屏蔽向 V3/V4/V5 流匹配模型下发 `aux_ref_audio_paths`（防止上游 `TTS.py` 覆盖 `prompt_cache["raw_audio"]` 导致 CFMV5 梅尔失配与电流乱码，同时保留 v1/v2/v2Pro 多参考增强） |

#### 5.2 三级参考音路由、声纹纯度与响度归一
- **参考音动态优先级（[`backend/services/tts_client.py`](backend/services/tts_client.py)）**：人工绑定的当前情绪参考 `characters[speaker].emotion_refs[emotion]` → 同角色 `neutral` 或其它可用情绪参考 → 自动从项目 `dialogue/vocals` 对白轨筛选无叠话、高纯度的同角色片段（`3.0–10.0s` 优先，兜底 `>= 0.5s`）。
- **参考音清洗与预览**：支持后端一键试听自动/手动参考音（`POST /api/projects/{id}/characters/{speaker}/reference-preview`），[`backend/services/speech_loudness.py`](backend/services/speech_loudness.py) 对参考音及成品 WAV 执行响度对齐。

#### 5.3 Few-shot 角色音色微调闭环
- 在 `CharacterPanel` 或训练设置页一键发起单角色微调（`POST /api/projects/{project_id}/characters/{speaker}/finetune`，[`backend/services/gsv_finetune.py`](backend/services/gsv_finetune.py) & [`workers/gsv_train_launcher.py`](workers/gsv_train_launcher.py)）。
- 自动剔除叠话/低质量片段并裁切干净语料；训练完毕自动绑定该角色的 `gpt_weights` / `sovits_weights`，并通过 [`backend/services/cache_cleanup.py`](backend/services/cache_cleanup.py) 自动回收高占用的中间切片音频、训练日志与历史权重检查点，节省磁盘空间。

#### 5.4 时长闭环与自然度保障（不牺牲自然度换对齐）
1. **按说话人分组批量合成**：合成整集或选区时先按 `speaker` 分组，每个角色最多切换 **1 次** GPT/SoVITS 权重（并在作用域退出后自动恢复基准权重），杜绝逐句切换导致的显存颠簸与巨额加载耗时。
2. **语速分离铁律**：发送给 TTS 推理引擎的语速参数恒定为 `1.0`；用户微调语速与系统时长兜底调速全部通过后端 FFmpeg `atempo` 统一作用于成品 WAV，保证**工作台试听音效与最终导出成片 100% 一致**。
3. **内部长静音确定性压缩**：`SYNTH_INTERNAL_SILENCE_MAX_SECONDS = 1.2s` → 压缩保留 `0.35s`，消除 TTS 偶发句内拖音停顿。
4. **句尾静音安全宽限（Tail Slack）**：[`backend/services/synthesis.py`](backend/services/synthesis.py) 通过 `compute_tail_slack_map` 为有后续空白槽的片段计算至多 **`0.45s`**（极短句保底 `0.25s`，严格留足 `0.12s` 防撞保护带，绝不侵入下一句或片尾），大幅减少没必要的强行加速。
5. **双向文本反思改写 + 温和调速**：若实际有效发音仍超出容差（`> 1.15x` 或严重短于原声真实发声窗 `active_seconds`），自动触发最多 **`2` 轮** LLM 简练/扩写改词并局部重配；最终兜底速度严格限制在 **`[0.88x, 1.15x]`** 温和区间。
6. **一键清除配音 & 重置微调权重**：支持项目全片 / 指定角色 / 指定片段三级清除配音（`POST /api/projects/{project_id}/clear-dubbing`），同步安全删除 `tts/*.wav`、重置合成状态并可选解绑微调权重，保留台词译文与参考音配置随时重配。

---

### Stage 6 · 自主质检 Agent 闭环、声纹校验与质量看板

StageTTS **严禁 LLM 裸写 Shell 或直接拼接 FFmpeg 命令**，全部修改均通过后端确定性原子工具（[`backend/agent/tools.py`](backend/agent/tools.py)、[`backend/agent/orchestrator.py`](backend/agent/orchestrator.py)）落盘留痕：

- **4 大核心原子操作**：
  1. `inspect_project_quality`：只读扫描全片译文密度超标、超长/极短片段、残余双选斜杠、时间碰撞、未合成或异常 WAV；
  2. `split_segment` / `merge_segments`：在真实静音谷点拆超长段、安全合拼短碎片；
  3. `batch_update_segments`：批量改词/调角色/改情绪并强制生成历史快照（支持随时回滚）；
  4. `synthesize_segments`：只针对修改受影响片段按说话人分组局部重合成。
- **双重入口**：支持在节点流打开「**自动 Agent 质检**」或调用 `POST /api/projects/{id}/agent/auto-qa` 在配音末尾自动修障；亦可在右侧「助手」面板通过自然语言对话（`POST /api/projects/{id}/agent/chat`）下达如 *"把所有语气过于生硬的超长句拆短并重配第 12 句"* 的批处理指令。
- **捆绑 ERes2NetV2 声纹校验（`POST /api/projects/{id}/verify-speakers`）**：[`backend/services/speaker_verification.py`](backend/services/speaker_verification.py) 提取已合成配音与角色参考音的声纹余弦相似度及跨角色 Margin，精准揪出**串角、音色失真、参考纯度污染与过度拆分**，将低置信片段自动标为待校对。
- **`GET /api/projects/{id}/metrics` 实时质量看板**：统一量化汇报超长段（`>14.0s`）、短片段（`<2.5s`）、极短片段（`<1.25s`）、句中断裂（`mid_sentence_break_count`）、链式时间戳占比、时长偏差分布等客观指标。

---

### Stage 7 · 模式 A 多轨混音导出 & 模式 B 虚拟演播室渲染

#### 模式 A · 电影级多轨混音与自适应字幕导出（`video_dubbing`）
- **FFmpeg 高精度混音（[`backend/services/media_mixer.py`](backend/services/media_mixer.py)）**：采用 `amix(normalize=0)` 与精确通道增益，将配音轨（含 `keep_original` 原声片段与 Banquet 对白底噪/歌声）同伴奏/音效轨融合；支持**人声触发自动闪避 BGM（Auto-Ducking）**、一键**配音响度匹配（`POST /api/projects/{id}/match-dubbing-loudness`）**，以及导出阶段**溢出微调贴合（`auto_fit_overflow`）**。
- **自适应分辨率 ASS 字幕（[`backend/services/subtitles.py`](backend/services/subtitles.py)）**：依据源视频分辨率动态计算字号、边距与阴影描边，支持硬字幕烧录、纯外挂 ASS 导出（`export_ass_sidecar`）、双语对照以及**时间轴指定选区导出**。

#### 模式 B · Live2D / 2D 虚拟演播室实时演出与成片导出（`virtual_stage`）
- **全功能 PixiJS 舞台引擎（[`frontend/src/stage/`](frontend/src/stage/)）**：支持 Live2D 模型（`.model3.json`）、自定义 2D 精灵立绘包与多媒体舞台背景上传管理（`/api/stage/assets/*`），以及舞台场景模板预设保存（`/api/stage/presets`）。
- **AI 舞台自动导演（`POST /api/projects/{id}/stage/auto-direct`）**：[`backend/services/stage_director.py`](backend/services/stage_director.py) 依据台词情绪与表演上下文为片段自动编排舞台动作/镜头景别与站位 Cue。
- **实时声画驱动与独立视频导出**：前端基于 Web Audio API `AnalyserNode` 实时抽取合成音频 RMS 包络精确控制角色嘴型开合（Mouth Open），随剧本节点同步触发头身摇摆、表情与舞台字幕 HUD，并可通过 [`backend/services/stage_exporter.py`](backend/services/stage_exporter.py) 直接导出舞台演播成片。

---

## 3. 专业交互工作台全览（Frontend Workbench）

基于 **React 19 + TypeScript + Tailwind CSS v4 + Zustand** 构建的深色专业音视频工作台，提供三大核心主视图切换与一条不断线的实时反馈链路：

1. **节点流视图（`WorkflowCanvas` / ComfyUI 风格 DAG）**：
   - 将分离、解析、译制、配音、质检、导出串联为可视化有向无环图，每个节点清晰标注预计显存占用（如 `1.8G` / `2.0G` / `4.2G`）；
   - **支持自定义起点运行**（仅从“翻译”或“合成”开跑），并支持在节点卡片直接控制：解析引擎选择（MOSS / DiariZen）、DiariZen 聚类预设、Whisper 模型/精度、是否复用分离音轨（`reuse_stems`）、TTS 三引擎切换、自动 Agent 质检开关、以及一键**清除配音 / 重置微调权重**。
2. **剪辑精修视图（Premiere 风格三轨 NLE）**：
   - **上方预览 + 右侧多标签工作区（`Inspector / 助手 / 角色 / 质量看板 / 源码证据 / 日志`）**：实时查看双语台词、5 维情绪切换、语速滑块、有效时长条、原声参考预览、声学情绪/F0、一键重译/重配。
   - **角色精细管理（`CharacterPanel`）**：查看角色音色/参考音状态、试听自动或情绪参考音、发起或清空微调权重、一键清除本角色配音，以及**删除冗余角色**（自动将该角色台词安全归并至 `UNKNOWN` 并支持撤销栈还原）。
   - **三轨交互波形时间轴（`TimelinePR`）**：`wavesurfer.js` 渲染各角色分色波形 + 原声伴奏轨、全局缩略总览导航条、`DubbingRange` 选区条（支持「配音选区」「导出选区」「前 30s / 从播放头 +20s」精准局部试听调试）、框选与多选批量工具栏（批量确认、改角色、删除、清除配音）、以及无限步前端 Undo/Redo 历史栈 + 后端磁盘快照恢复。
3. **虚拟舞台视图（`VirtualStage` + `StageEditorPanel`）**：
   - 画布内集成 `StageGizmoOverlay` 拖拽缩放定位控件、图层顺序管理、属性调节、素材库（Assets）与模板库（Presets）标签页，底部联动 `StageCueTrack` 舞台动作指令轨。
4. **全阶段断线无损恢复日志（SSE Activity Timeline）**：
   - 后端通过环形缓冲维护每个项目的全阶段运行事件（`GET /activity` + SSE `/activity/stream` 增量 `since_seq` 续传）。关闭网页、刷新或切换项目后再进入，前端自动恢复实时运行进度与历史日志。

---

## 4. 核心工程架构：8GB 显存串行接力、环境隔离与数据契约

### 4.1 单卡 8GB 显存全局互斥锁接力（`backend/services/task_runner.py`）
在一张 8GB VRAM 显卡上同时跑下四轨分离、大模型 ASR/Diarization 与 3 套 TTS 引擎，StageTTS 采用严格的三段式 **GPU 互斥锁 + 子进程物理隔离接力**：
- **Phase 01 · GPU 感知解析子进程**：发起解析前，主后端自动发送终止信号释放已驻留的 GPT-SoVITS / CosyVoice / V5 推理进程；通过 `subprocess.run` 启动独立 `env_parse` 或 `env_final_parse`，写出 `script.json` 后子进程立即退出，由操作系统 100% 物理回收全部 CUDA 显存。
- **Phase 02 · 纯 CPU 交互精修**：FastAPI 主后端与 React 工作台**零显存占用**，完成双层 LLM 译制、声纹分析与时间轴精修。
- **Phase 03 · 按需拉起合成与导出**：`TTS_AUTO_MANAGE=1` 模式下按说话人分组动态拉起目标 TTS 服务，合成结束支持静默卸载或切换下一服务。

### 4.2 多环境物理隔离矩阵（严禁混装 PyTorch / CUDA）

| 环境目录 / 标识 | 承担模块 | 核心依赖隔离理由 |
| :--- | :--- | :--- |
| **`env_backend`** | `backend/` 主控 FastAPI 服务 | 纯 CPU 运行（Pydantic v2、FastAPI、OpenAI SDK、FFmpeg 调度），不触碰 GPU 驱动 |
| **`env_parse`** | Banquet 四轨 + MOSS-Transcribe-Diarize | Python 3.12 + PyTorch `2.8.0+cu128` + Transformers `5.6.0` |
| **`env_final_parse`** / `.venv-diarizen` | 完整 DiariZen Large v2 + Faster-Whisper | Python 3.10 + DiariZen 定制 `pyannote` 分支 + Faster-Whisper，禁止与原版 pyannote/MOSS 混装 |
| **`env_tts` / `env_cosyvoice` / `env_gsv5`** | 三大 TTS 推理与角色微调服务 | 各配音框架自身特定版本的 `torch / torchaudio / transformers`，通过 HTTP API（9880 / 9881 / 9882）与后端解耦 |
| **`env_analysis`** | `emotion2vec+` 声学情绪 & F0 | FunASR `1.4.28` + librosa，按需独立子进程运行 |
| **`frontend/`** | React 19 + Vite + PixiJS 演播工作台 | Node.js / `pnpm` 独立前端构建与静态资产托管 |

### 4.3 `workspace/{project_id}/script.json` 1:1 类型契约
后端 [`backend/schemas.py`](backend/schemas.py)（Pydantic v2）与前端 [`frontend/src/types/`](frontend/src/types/) 保持字段级严格一致：
- **`media`**：源视频、对白轨 `vocals_wav`、伴奏 `bgm_wav`、`cinematic_stems`（四轨路径）、混音音量与自动闪避配置；
- **`characters`**：说话人 ID → 名称、说话风格 `speaking_style`、微调权重（`gpt_weights` / `sovits_weights` / V5 权重）、5 维情绪参考 `emotion_refs`、Live2D/立绘设定；
- **`show_bible`**：全片题材基调、人物关系网、称呼规范与导演指导方针；
- **`segments`**：ID、起止时间、`speaker`、`orig_text`、`target_text`、情绪/动作标签、`director_note`、`keep_original`、`speed_factor`、`tts_wav`、`actual_duration`、`applied_speed_factor`；
- **`evidence`**（可选）：原始 ASR、可重叠 diarization 区间、源 turn 及翻译/表演单元溯源链接（向后兼容旧版工程）。

---

## 5. 客观金标评测与 AutoML 稳健选参实测

本项目所有核心流水线均在公开权威多说话人评测集 **VoxConverse v0.3 `dev`**（官方 RTTM `24bf60be`，单卡 NVIDIA GeForce RTX 5060 Laptop 8GB 独立顺序实测）与 **Earnings-21** 上完成了可复现的量化评测，完整原始数据见 [`experiments/results/gold_voxconverse_20261207/report.md`](experiments/results/gold_voxconverse_20261207/report.md) 与 [`docs/automl_math.md`](docs/automl_math.md)。

### 5.1 DiariZen Large v2 扩展全分片评测（VoxConverse `dev` Shard-0 全部 44 条录音，15,267.1s ≈ 4.2 小时）

| 评测体系与指标 | 实测数值 | 说明 |
| :--- | :---: | :--- |
| **Strict DER（0.0s 容差，含叠话）** | **4.06%** | Miss `1.45%` / False Alarm `1.71%` / Speaker Confusion `0.90%` |
| **Dubbing DER（0.25s 容差，去叠话）** | **1.70%** | Miss `0.46%` / False Alarm `0.79%` / Speaker Confusion `0.45%` |
| **Mean JER / 说话人数 MAE** | **11.17% / 0.45** | 44 条多说话人真实音频全量稳定覆盖（44/44） |
| **总耗时 / 实时率（RTF）** | **1391.6s / 0.091** | **约 11.0 倍实时速度**，峰值显存仅 **642.2 MiB** |

### 5.2 分层同台对比：DiariZen Large v2 vs MOSS Raw vs MOSS + StageTTS 声学精修（N=12，2–10 人，2,131.9s ≈ 35.5 分钟）

| 评测系统 | Strict DER@0s ↓ | Dub DER@0.25s ↓ | Spk MAE ↓ | Boundary F1@0.25s ↑ | Med 句长 | Short `<2.5s` ↓ | 句中断裂 MidBreak ↓ | RTF ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DiariZen Large v2 (Official VBx)`** | **3.24%** | **1.01%** | 0.42 | **85.3%** (`87.4% @0.5s`) | 3.43s | 43.6% | **0** | **0.087** |
| `MOSS-Transcribe-Diarize (Raw)` | 10.76% | 4.25% | **0.17** (10/12 精确) | 29.6% (`34.3% @0.5s`) | 3.00s | 40.7% | 195 | 0.466 |
| **`MOSS + StageTTS 声学精修`** | 10.91% | 4.53% | **0.17** | **44.3%** (**+14.7pp**) | **5.22s** | **18.3%** (**-22.4pp**) | **10** (**-94.9%**) | 0.466 |

> **双解析引擎互补结论**：
> - **DiariZen Large v2** 在纯声学区间精度（Strict DER 3.24% / Dubbing DER 1.01%）、叠话检测与边界 F1（85.3%）上拥有压倒性优势，且在 8GB 显卡上达到 **11.0x 实时速度**；
> - **MOSS-Transcribe-Diarize** 的端到端说话人人数估计极准（Spk MAE 0.17），经过 **StageTTS `moss_segmentation.py` 四步声学精修** 后，配音核心的句中断裂（MidBreak）从 **195 处暴降至 10 处（-94.9%）**、`<2.5s` 过短碎片下降 **22.4 个百分点**、Boundary F1@0.25s 净提升 **+14.7pp**，大幅缓解了配音吞字与碎切问题。

### 5.3 AutoML 最差留一（Worst-LOO）弱标签稳健选参

在包含 25 组常规候选与 3 组人为构造极端坏参（验证 DER 高达 `64.15%` / `76.95%`）的候选池上对比各种弱监督排序目标（详见 [`docs/automl_math.md`](docs/automl_math.md)）：
- **普通弱平均**在 Earnings-21 上误选过拟合参数，冻结验证 DER 退化至 `6.4133%`；
- **最差留一录音均值（Worst-LOO）**凭借对「单条录音局部收益集中」的惩罚项，在 **VoxConverse（2.1961%）** 与 **Earnings-21（4.6053%）** 均准确恢复并锁定官方最优参数，稳健抵抗弱证据失衡与坏起点陷阱。

---

## 6. 快速开始（Quick Start）

### 6.1 前置要求
- **OS**：Windows 10/11 或 Linux
- **GPU**：推荐 NVIDIA RTX 消费级显卡（**≥ 8GB VRAM**，支持 CUDA 12.x）；支持纯 CPU 调试/翻译/剪辑模式
- **基础工具**：Python 3.10+（后端）、Node.js 18+ & `pnpm`（前端）、`ffmpeg` & `ffprobe`（Windows 可运行 [`scripts/setup_ffmpeg_windows.ps1`](scripts/setup_ffmpeg_windows.ps1)）

### 6.2 配置环境与模型权重
1. 复制环境变量模板并按本机实际路径配置：
   ```powershell
   # Windows PowerShell
   Copy-Item backend\.env.example backend\.env
   ```
   ```bash
   # Linux / macOS
   cp backend/.env.example backend/.env
   ```
   在 `backend/.env` 中按需填写：
   - 大模型 API：`LLM_API_KEY / LLM_BASE_URL / LLM_MODEL`（亦可在前端设置页热配置并单独指定 `Director` 模型）；
   - 解析环境：路线 A 参考 [`docs/moss_setup.md`](docs/moss_setup.md) 配置 `ENV_PARSE_PYTHON / MOSS_MODEL_PATH / BANQUET_ROOT / BANQUET_CHECKPOINT`；路线 B 参考 [`docs/diarizen_setup.md`](docs/diarizen_setup.md) 运行 `scripts/setup_diarizen.py` 并配置 `ENV_FINAL_PARSE_PYTHON / ENV_DIARIZATION_PYTHON / DIARIZEN_MODEL_PATH`；
   - 配音引擎：配置 `GPT_SOVITS_ROOT / GPT_SOVITS_CONFIG=backend/tts_v2.yaml`、可选 `COSYVOICE3_ROOT / COSYVOICE3_MODEL_DIR` 与可选 `GPT_SOVITS_V5_ROOT / GPT_SOVITS_V5_CONFIG=backend/tts_v5.yaml`（参考 [`docs/gpt_sovits_v5.md`](docs/gpt_sovits_v5.md)）。

2. 安装主后端依赖并执行环境体检：
   ```bash
   pip install -r backend/requirements.txt
   python scripts/doctor.py           # 基础自检
   python scripts/doctor.py --strict  # 严格校验所有可选模型与隔离环境路径
   ```

### 6.3 启动前后端服务
支持使用仓库自带一键启动脚本（[`scripts/start.ps1`](scripts/start.ps1) / [`scripts/start.sh`](scripts/start.sh)），或分窗口手动启动：

- **启动后端**（默认 `http://127.0.0.1:8000`）：
  ```bash
  uvicorn backend.main:app --host 127.0.0.1 --port 8000
  ```
- **启动前端**（默认 `http://127.0.0.1:5173`）：
  ```bash
  cd frontend && pnpm install && pnpm dev
  ```

---

## 7. 文档导航、仓库完整结构与核心 API 速查

### 7.1 深度技术文档索引

| 文档 | 内容摘要 |
| :--- | :--- |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | 9 大开发铁律、双模设计原则与前后端/模型边界契约 |
| [`FRONTEND_DESIGN.md`](FRONTEND_DESIGN.md) | 深色非线性剪辑工作台设计规范与视觉色板 |
| [`docs/moss_setup.md`](docs/moss_setup.md) | MOSS-Transcribe-Diarize 不可变 revision 安装、Hash 校验与 Banquet 兼容指南 |
| [`docs/diarizen_setup.md`](docs/diarizen_setup.md) | DiariZen Large v2 + Faster-Whisper 独立环境安装与防截尾裁切规范 |
| [`docs/gpt_sovits_v5.md`](docs/gpt_sovits_v5.md) | GPT-SoVITS V5 (`v5dev`) 独立配置与权重绑定指南 |
| [`docs/automl_math.md`](docs/automl_math.md) | AutoML 多视图弱标签构造、最差留一推导与消融实验完整记录 |
| [`docs/model_setup.md`](docs/model_setup.md) | `emotion2vec+` 声学情绪识别独立环境与授权/协议说明 |
| [`experiments/results/gold_voxconverse_20261207/report.md`](experiments/results/gold_voxconverse_20261207/report.md) | 官方 VoxConverse v0.3 dev 全分片与双引擎对照金标评测报告 |

### 7.2 仓库目录结构

```text
StageTTS/
├── README.md                                 # 本项目全景说明（兼作介绍视频索引）
├── ARCHITECTURE.md                           # 架构铁律与接口契约
├── FRONTEND_DESIGN.md                        # 前端视觉与交互规范
├── docs/                                     # 各解析/TTS/情绪环境安装指南与 AutoML 数学文档
│   ├── automl_math.md                        # 最差留一稳健选参推导与对比实验
│   ├── diarizen_setup.md                     # DiariZen Large v2 + Faster-Whisper 配置
│   ├── gpt_sovits_v5.md                      # GPT-SoVITS V5 (v5dev) 推理指南
│   ├── moss_setup.md                         # MOSS 固定 revision 与 Banquet 安装指南
│   └── model_setup.md                        # emotion2vec+ 声学情绪分析说明
├── backend/                                  # 主后端（纯 CPU env_backend）
│   ├── main.py                               # FastAPI 入口与 50+ REST/SSE 路由
│   ├── config.py                             # 环境路径、显存互斥、时长阈值总控
│   ├── schemas.py                            # script.json 与前后端 Pydantic v2 契约
│   ├── tts_v2.yaml / tts_v5.yaml             # 8GB GPT-SoVITS v2 与 V5 轻量推理配置
│   ├── agent/                                # 自主质检编排器（orchestrator / final_orchestrator）与确定性原子工具
│   └── services/                             # 翻译/导演、三引擎 TTS 路由、角色微调、时长闭环、重切、声纹校验、混音/字幕、舞台导演与导出
├── workers/                                  # 独立 GPU/ML 子进程池（退出即 OS 物理回收显存）
│   ├── banquet_worker.py                     # Banquet 四轨音频分离
│   ├── parse_worker.py / moss_worker.py      # MOSS 联合解析与上下文分块调度
│   ├── moss_segmentation.py                  # 四步声学精修（边界吸附 / 三级合并 / 静音谷拆分 / 尾静音裁剪）
│   ├── parse_final_worker.py / diarizen_full_worker.py  # DiariZen Large v2 + Faster-Whisper 解析流水线
│   ├── diarization_rank.py / speaker_pipeline.py        # AutoML 最差留一排序与特征提取
│   ├── emotion_worker.py / prosody_worker.py # 独立 emotion2vec+ 与 pYIN F0 韵律分析
│   ├── cosyvoice3_server.py                  # CosyVoice 3 低显存推理服务端
│   └── gsv_train_launcher.py                 # GPT-SoVITS Few-shot 角色微调启动器
├── frontend/src/
│   ├── components/                           # TimelinePR、DubbingRange、WorkflowCanvas(DAG)、Inspector、CharacterPanel、BatchSelectionBar、StageEditorPanel 等
│   ├── stage/                                # PixiJS Live2D / 2D 舞台引擎与舞台 Gizmo 控件
│   ├── store/                                # useProjectStore（含 Undo/Redo 历史栈与 evidence 同步）& useWorkflowStore
│   ├── services/api.ts                       # 后端强类型 API 封装
│   └── types/                                # 前后端 1:1 对齐 TypeScript 定义
├── scripts/                                  # doctor.py 环境自检、setup_diarizen.py、Windows/Linux 一键启停脚本
├── tests/                                    # 后端 pytest 单测/集成测试与前端工作流契约测试
└── experiments/                              # VoxConverse 金标评测流水线与完整评测结果归档
```

### 7.3 核心 REST / SSE 接口速查

- **工程与媒体**：`POST /api/projects/upload`、`POST /api/projects/upload-videos`、`PUT /api/projects/{id}/rename`、`GET/PUT /api/projects/{id}/script`、`GET /api/projects/{id}/history` & `/restore`、`POST /api/projects/{id}/subtitle-reference/{language}`
- **解析、声学与聚类**：`POST /api/projects/{id}/parse`（支持 `parse_backend`、`reuse_stems`、`diarizen` 预设、Whisper 参数）、`POST /api/projects/{id}/re-refine`、`POST /api/projects/{id}/recluster`、`POST /api/projects/{id}/reanalyze-acoustics`、`POST /api/projects/{id}/analyze-performance`
- **译制与设置**：`POST /api/projects/{id}/translate`、`GET/PUT /api/settings/llm`、`POST /api/settings/llm/test`、`GET/PUT /api/settings/tts`、`GET/PUT /api/settings/training`、`GET/POST/DELETE /api/voice-presets`
- **配音、清除与微调**：`POST /api/projects/{id}/synthesize`、`POST /api/projects/{id}/clear-dubbing`、`POST /api/projects/{id}/characters/{speaker}/reference-preview`、`POST /api/projects/{id}/characters/{speaker}/emotion-refs`、`POST /api/projects/{id}/characters/{speaker}/finetune`
- **质检与评测**：`POST /api/projects/{id}/agent/auto-qa`、`POST /api/projects/{id}/agent/chat`、`POST /api/projects/{id}/verify-speakers`、`GET /api/projects/{id}/metrics`
- **混音、演播室与实时流**：`POST /api/projects/{id}/match-dubbing-loudness`、`POST /api/projects/{id}/render`、`GET /api/projects/{id}/subtitles`、`/api/stage/assets/*`、`/api/stage/presets`、`POST /api/projects/{id}/stage/auto-direct`、`GET /api/projects/{id}/activity` & `/activity/stream`、`GET /api/gpu`、`POST /api/system/cleanup-cache`

---

## 8. 自动化测试清单

代码变更均需通过后端 `pytest` 单元/接口测试与前端静态检查、契约测试及构建验证：

```powershell
# 后端核心测试套件
pytest tests/

# 前端类型检查、代码规范、Store 历史与工作流契约校验、生产构建
cd frontend
npx tsc --noEmit
npx biome check src
node tests/verify_project_store_history.mjs
pnpm build
```

---

## 9. AI 伦理与合规声明

- **音色授权边界**：仅限使用获得明确合法授权的音色、个人自录声线或开源合规音色库，严禁未经授权克隆商业声优、影视角色或公众人物声音。
- **显著 AI 标识**：所有导出成片（支持硬编码/字幕提示）与虚拟演播室舞台界面均须保留「AI 合成语音」显式标识，禁止用于欺诈、冒充身份或恶意误导传播。
