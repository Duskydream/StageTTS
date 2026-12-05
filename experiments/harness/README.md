# StageTTS 微型评测 Harness（StageTTS vs Omni 模型 Baseline）

用于用统一协议、公平工程条件（合理滑窗 + 重叠区说话人连续性对齐 + JSON 校验重试）与联合指标横向对比 **StageTTS 切分聚类管线** 和 **各类 Omni 模型 API（Gemini / OpenAI-compatible Audio / Qwen-Omni）**。

## 目录结构

- `schema.py`：统一数据结构 `CanonicalSegment` / `CanonicalTranscript` / `BenchmarkManifest`，及 `script.json`、NIST `RTTM`、`gold_json` 双向转换。
- `windowing.py`：长音频滑窗切片（单声道 16kHz WAV）与跨窗拼接（通过重叠区 IoU 匈牙利匹配统一全局说话人 ID）。
- `runners.py`：`StageTTSArtifactRunner`、`OpenAICompatibleOmniRunner`、`GeminiOmniRunner` 统一适配器（含前窗上下文续传、结构化解析重试、耗时与费用统计）。
- `metrics.py`：不依赖外部 `pyannote.metrics` 的纯 Python/NumPy/SciPy 指标计算：
  - 结构指标：`segment_count`、`tiny_ratio`（`<1.2s`）、`overlong_ratio`（`>10s`）、`silence_intrusion_ratio`
  - 边界精度：`Boundary Precision/Recall/F1`（`@0.25s` / `@0.50s`）及起止时间 `MAE`
  - 聚类/归属：`DER`（含 `Missed / False Alarm / Speaker Confusion` 拆解）、`speaker_purity`、`speaker_coverage`、`speaker_count_error`
  - 联合文本人称准确率：`CER` 与 **说话人绑定字错率 `cpCER`**
- `runner_cli.py`：一键跑批并输出每条预测 `.json` / `.rttm` 以及 `report.json` + `report.md` 对比看板。

## 快速使用

1. 复制 `experiments/harness/example_manifest.json` 并填入本地样本路径、API Key 环境变量与（可选）`gold_json` / `gold_rttm` 人工标注：
   - 推荐同时配 `raw_audio`（原混音）与 `dialogue_audio`（分离后干声），这样能在报告里拆分看出“人声分离增益” vs “切分聚类方法本身的差距”。
   - 注意：`raw_audio` / `dialogue_audio` 需传入 `soundfile` 可直接读取的音频格式（如 `.wav` / `.flac`；若原片是 `.mp4`，请先用 ffmpeg 抽成 `raw.wav`）。
2. 运行基准评测：

```bash
python -m experiments.harness.runner_cli ^
  --manifest experiments/harness/my_manifest.json ^
  --output-dir experiments/results/omni_compare
```

加上 `--skip-existing` 可断点续跑并复用已缓存的预测结果。
