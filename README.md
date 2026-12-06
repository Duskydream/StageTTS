# StageTTS — 多角色视频配音与虚拟演播平台

> 《人工智能专业导论》课程落地应用项目。  
> StageTTS 将“音轨分离、说话人联合识别、声学切分、双层导演制口语翻译、多角色语音合成、自主 Agent 质检、混音字幕导出与虚拟演播室”串联为一条本地可控的生产级流水线，全链路以 `workspace/{project_id}/script.json` 作为唯一真相源（Single Source of Truth）。

---

## 0. 快速开始（Quick Start）

1. **配置环境变量**：复制示例配置并按本机环境修改路径与模型 API：
   ```bash
   cp backend/.env.example backend/.env
   ```
2. **安装后端依赖 & 运行环境自检**：
   ```bash
   pip install -r backend/requirements.txt
   python scripts/doctor.py
   ```
3. **启动后端**（默认 `http://127.0.0.1:8000`）：
   ```bash
   uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```
4. **安装并启动前端**（默认 `http://127.0.0.1:5173`）：
   ```bash
   cd frontend && pnpm install && pnpm dev
   ```

---

## 1. 系统整体架构

```text
视频 / 音频输入
  ↓
[Stage 0] FFmpeg 抽取源音频与媒体探测
  ↓
[Stage 1] Banquet 四轨分离（dialogue / singing / music / effects）
  ↓
[Stage 2] MOSS-Transcribe-Diarize 联合 ASR + 匿名说话人 + 句段时间
          └─ workers/moss_segmentation.py：静音谷点拆分超长句、合并过短碎片、节制停顿岛对齐
  ↓
[Stage 3] 源声证据保留（script.evidence）与可选声学情绪/韵律分析（emotion2vec+ / F0）
  ↓
[Stage 4] 双层 LLM 导演制口语译制（Director LLM + Translator LLM）
          ├─ Pass 0   总导演全片剧本分析（show_bible / 人物关系 / 逐句导演批注）
          ├─ Pass 0.5 可选免费联网专名核验（Wikipedia + DuckDuckGo）
          ├─ Pass 1   翻译层忠实初译（全片上下文 + 口语时长预算 + 同音字规范）
          ├─ Pass 2   导演层口语润色、Pre-TTS QA 紧缩与文本规范化
  ↓
workspace/{project_id}/script.json（Pydantic v2 ↔ TypeScript 1:1 契约）
  ↓
[Stage 5] 多引擎配音合成 + 时长闭环
          ├─ GPT-SoVITS（9880，支持 v2 / v2Pro / v2ProPlus 角色微调训练与音色预设）
          ├─ CosyVoice 3（9881，低显存 fp16 零样本 / 跨语种合成）
          ├─ GPT-SoVITS V5（9882，可选 v5dev 推理）
          └─ 时长质检与句尾静音宽限（双向改写 + 0.45s 尾音宽限 + 0.88–1.15x 温和调速）
  ↓
[Stage 6] 自主质检 Agent 闭环（inspect_project_quality → 拆合句 / 改词 → 重合成）
  ↓
[Stage 7] FFmpeg 多轨混音（自动闪避 + 溢出贴合）与可选 ASS 硬字幕烧录导出 output.mp4
```

### 两种独立的解析方式

- **MOSS** 使用上文的联合识别与切分后处理。旧项目沿用已保存的解析方式。未配置独立 Final 环境时，新项目继续使用 MOSS。
- **完整 DiariZen + Faster-Whisper** 在对白轨上检测活动和叠话、做全片说话人分组，再按活动片段转写。配置独立的 `ENV_FINAL_PARSE_PYTHON` 后，新视频项目默认使用这条路线。也可以在 `POST /api/projects/{project_id}/parse` 中通过 `parse_backend` 显式选择 `whisperx_diarizen` 或 `moss`。配置见 [DiariZen 设置](docs/diarizen_setup.md)。

两种方式共用 Banquet 四轨分离和配音入口。Banquet 在约 5 分钟处寻找静音或低能量点，分块分离并拼回完整时间轴。

### 核心工程边界
- **8GB 显存串行接力**：`task_runner.py` 调度全局 GPU 互斥锁，解析前自动释放已驻留的 TTS 服务，合成/微调阶段按需拉起对应推理进程。
- **MOSS 主解析契约**：`MOSS-Transcribe-Diarize` 固定至已审核 revision `10304d926740cf5a5cee05a268086e3265197910`，运行于独立 `env_parse` 子进程，输出句段时间与窗口内匿名说话人；提供句段级时间。Final 路线同样保存句段级时间及其来源。
- **数据诚实性**：解析失败或跳过的说话人保留 `UNKNOWN` 及来源证据，待人工或精修面板确认；旧版无 `evidence` 的 `script.json` 保持向后兼容，不倒造源声证据。

---

## 2. 当前实现进度

| 模块 | 状态 | 核心能力与技术细节 |
| :--- | :---: | :--- |
| **四轨分离与 MOSS 解析** | 已完成 | `Banquet` 电影级四轨分离 + `MOSS` 联合识别；`moss_segmentation.py` 在静音谷点对超长段（>11.5s）智能拆分并合并过短同角色碎片（<1.25s），避免吞字或碎切。 |
| **声学停顿与文本规范化** | 已完成 | `pause_alignment.py` 仅对长段真实长停顿做节制切分；`text_normalization.py` 自动清洗双选斜杠（如 `耳环／耳钉`）、编辑括号注释及短句多余拖尾省略号。 |
| **双层 LLM 导演制翻译** | 已完成 | 支持独立配置 **主翻译模型（Translator）** 与 **导演模型（Director）**（设置页热更新）；含 `show_bible` 全局设定、逐句 `director_note`、联网专名核验、口语字数预算校准，以及 `CHINESE_PRONUNCIATION_GUIDE` 中文 TTS 生僻/多音字同音字规范。 |
| **TTS 引擎与角色微调** | 已完成 | **GPT-SoVITS**（支持多模型版本微调训练、`tts_v2.yaml` 8GB 轻量推理与音色预设库）与 **CosyVoice 3**（低显存 fp16 零样本）可切换，也可选 [GPT-SoVITS V5](docs/gpt_sovits_v5.md)；导出微调模型时通过 `cache_cleanup.py` 自动清理中间切片、日志与历史检查点。 |
| **时长质检与句尾安全宽限** | 已完成 | `synthesis.py` 对偏离时间槽的配音触发双向改写与 `0.88–1.15x` 温和调速；结合 `compute_tail_slack_map`（最多 `0.45s` 句尾静音安全宽限，严格不侵入下一句与全片边界），减少无意义的强行加速。 |
| **自主质检 Agent 闭环** | 已完成 | `agent/tools.py` 与 `agent/orchestrator.py` 提供 `inspect_project_quality`、`split_segment`、`merge_segments`、`batch_update_segments` 等原子工具及 `POST /api/projects/{project_id}/agent/auto-qa` 接口，可在工作流末尾自动发现并修复超密/超短/斜杠/碰撞/WAV 异常。 |
| **专业剪辑与虚拟演播工作台** | 已完成 | ComfyUI 风格 DAG 流程（支持「自动 Agent 质检」开关）、Premiere 风格 3 轨 NLE 时间轴（多选批量操作、**「配音/导出选区」**、**单句重译**、**项目重命名与路径迁移**）、角色面板参考音管理、**完整虚拟舞台编辑器与舞台视频导出**（`StageEngine`、Live2D/2D 立绘/字幕 HUD/Gizmo/模板与 `stage_exporter.py`）、以及自适应分辨率 FFmpeg ASS 字幕烧录。 |
| **自动化验证与横向评测** | 已完成 | 覆盖媒体管线、双模型设置、翻译校准、MOSS/DiariZen 切分、舞台引擎与 Agent 质检的后端单测及前端工作流契约测试；`experiments/eval_pipeline.py` 与 `experiments/voxconverse.py` 提供客观质量/Diarization 评测，`experiments/harness/` 支持接 Omni 模型 API 做同台对比 baseline。 |
| **质量升级与评测** | 已完成 | 旧项目一键「重新切分」（尾部静音裁剪、链式时间戳检测、递归长段拆分）；合成成品内部长静音确定性压缩；时长质检对齐有效语音窗；捆绑 ERes2NetV2 声纹校验（串角/参考纯度/过度拆分）；参考音响度归一；CosyVoice3 instruct2 情绪指令与说话人缓存；`GET /metrics` 质量看板。 |
| **运行日志可恢复** | 已完成 | 后端按项目维护统一活动时间线（解析/翻译/合成/微调/质检/重切/导出全阶段），`GET /activity` + SSE `/activity/stream` 增量续传；关闭前端、刷新或退出项目后重新打开自动恢复「跑到哪了」，剪辑视图右侧新增「日志」页签。 |

---

## 3. 核心机制说明

### 3.1 `script.json` 数据契约
`script.json` 统一承载媒体轨路径、角色设定、逐句剧本、合成状态与源声证据：
- `media`：记录源视频、提取对白 `vocals_wav`、伴奏 `bgm_wav`、Banquet 四轨 `cinematic_stems`、混音音量与自动闪避配置。
- `characters`：映射说话人 ID 到显示名称、说话风格 `speaking_style`、微调权重（`gpt_weights` / `sovits_weights`）、情绪参考音 `emotion_refs` 与 Live2D 形象。
- `show_bible`：保存全片题材基调、角色关系与称呼规范、场景氛围及导演逐句提示。
- `segments`：保存起止时间、`speaker`、`orig_text`、`target_text`、情绪/动作标签、`keep_original`、`speed_factor`、`tts_wav`、`actual_duration` 与 `applied_speed_factor`。
- `evidence`（可选）：独立保存原始 ASR、可重叠 diarization 区间、源 turn 及翻译/表演单位溯源链接。

### 3.2 参考音路由与语速控制
- **参考音优先级**：人工绑定 `characters[speaker].emotion_refs[emotion]` → 同角色 `neutral` / 其它可用情绪 → 从 `media.vocals_wav` 自动筛选无重叠、已确认同角色片段（MOSS 未校对片段由独立子进程复核后缓存）。
- **语速分离原则**：调用 TTS 推理时 `speed_factor` 固定传 `1.0`；用户调节的 `speed_factor` 与系统时长兜底调速均通过后端 FFmpeg `atempo` 统一作用于成品 WAV，保证试听与导出结果一致。

---

## 4. 仓库结构

```text
StageTTS/
├── ARCHITECTURE.md                     # 架构铁律与接口契约
├── FRONTEND_DESIGN.md                  # 前端视觉与交互规范
├── README.md                           # 项目说明
├── backend/
│   ├── main.py                         # FastAPI 入口与 REST/SSE 路由
│   ├── config.py                       # 环境路径、显存调度与时长阈值配置
│   ├── schemas.py                      # script.json 与 API Pydantic 模型
│   ├── tts_v2.yaml                     # 8GB 显卡轻量 GPT-SoVITS 配置
│   ├── agent/                          # 导演/翻译/质检 Prompt、编排器与原子工具
│   └── services/                       # 翻译、TTS 路由、微调、缓存清理、混音、字幕、舞台素材/导演/导出、GPU 调度
├── workers/
│   ├── parse_worker.py                 # Banquet + MOSS 主解析流水线
│   ├── parse_final_worker.py           # 完整 DiariZen + Faster-Whisper 音频优先解析流水线
│   ├── diarizen_worker.py              # 离线 DiariZen 说话人聚类
│   ├── moss_segmentation.py            # 静音谷点拆分与碎片合并策略
│   ├── banquet_worker.py               # 四轨分离 worker
│   ├── emotion_worker.py               # 独立声学情绪与 F0 分析 worker
│   └── cosyvoice3_server.py            # CosyVoice 3 低显存推理服务
├── frontend/
│   └── src/
│       ├── components/                 # TimelinePR、DubbingRange、WorkflowCanvas、Inspector、StageEditor 等
│       ├── stage/                      # Pixi Live2D/2D 舞台渲染引擎、节点与前端导出
│       ├── store/                      # useProjectStore、useWorkflowStore 状态管理
│       ├── services/api.ts             # 后端 API 封装
│       └── types/                      # 前后端对齐 TypeScript 类型
├── scripts/                            # 环境自检 (doctor.py) 与模型/聚类准备脚本
├── tests/                              # 后端 pytest 与前端工作流契约测试
└── experiments/                        # Diarization、VoxConverse 与 Omni 对比 Harness 评测脚本
```

---

## 5. AI 伦理与合规声明

- 仅限使用获得明确授权的音色或开源无版权许可音色，严禁未经授权克隆商业声优、影视角色或公众人物声音。
- 导出成片与虚拟演播界面须保留“AI 合成语音”显式标识，禁止用于欺诈、冒充或误导传播。
