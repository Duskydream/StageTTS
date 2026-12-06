# DiariZen Large v2 说话人分离

Final 解析使用 Banquet 对白轨 → 完整 DiariZen WavLM＋Conformer／WeSpeaker／PLDA／VBx → 原声裁切与防截尾 → Faster-Whisper 整段转写 → 人工审校／翻译／GPT-SoVITS。正式解析和分步切分共享这条路径。已有项目和 API 继续用 `whisperx_diarizen` 作为兼容标识。

研究语料的 Emilia-Pipe 入口继续用 Silero VAD 生成片段，再交给片段聚类 worker。

## 固定模型与独立环境

| 资源 | 固定 revision |
| --- | --- |
| [DiariZen 源码](https://github.com/BUTSpeechFIT/DiariZen) | `844f5555b0a98acd0931511fc641a8c5b8ba92c7`，包含作者的 pyannote 框架分支 |
| [DiariZen Large v2](https://huggingface.co/BUT-FIT/diarizen-wavlm-large-s80-md-v2) | `027b3e221b9d81dce2be794084f1dbd3ba2da403` |
| [内部 WeSpeaker 模型](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM) | `837717ddb9ff5507820346191109dc79c958d614` |

用 Python 3.10 创建独立环境，不要把 DiariZen 的 pyannote 框架分支安装到 WhisperX、后端或 TTS 环境。

```sh
python scripts/setup_diarizen.py --root .cache/diarizen --environment .venv-diarizen
```

脚本下载固定源码和权重，生成本地 SHA-256 清单与 `speaker_settings.json`。CPU 默认 torch / torchaudio 2.5.1；CUDA 机器可显式选择匹配的 wheel，例如 `--torch-version 2.8.0 --torch-index https://download.pytorch.org/whl/cu128`。这不代表该机器上的完整配音质量已经验证。

在 `backend/.env` 中填写本机绝对路径。

```dotenv
ENV_FINAL_PARSE_PYTHON=/absolute/path/env_final_parse/bin/python
ENV_DIARIZATION_PYTHON=/absolute/path/.venv-diarizen/bin/python
DIARIZEN_MODEL_PATH=/absolute/path/.cache/diarizen/diarizen-large-v2
DIARIZEN_EMBEDDING_PATH=/absolute/path/.cache/diarizen/wespeaker-resnet34.bin
WHISPER_MODEL_PATH=/absolute/path/faster-whisper-large-v3
```

Windows 解释器路径使用 `Scripts/python.exe`。修改后重启后端。解析的 `--device auto` 选择 CUDA 或 CPU；独立 worker 使用同一设备配置。缺少本地文件、框架不匹配或推理失败会终止新解析，原有剧本与音轨保留。`--skip-diarization` 保留旧 WhisperX 纯转写用途，角色设为 UNKNOWN。

Final 解析环境需能导入 `faster_whisper` 和 `soundfile`。转写使用本地模型文件，默认用已缓存的 `large-v3`，也可通过 `WHISPER_MODEL_PATH` 或 CLI `--asr-model` 指定。完整 DiariZen 读取本地 `config.toml` 中的默认推理配置。此版本公开模型为 AHC 0.60、Fa 0.07、Fb 0.80。项目显式聚类值优先。

## 身份与时间证据

- `speaker_analysis.json` 记录未裁剪活动、限制在原音轨内的活动、角色映射、模型参数与资产摘要。
- DiariZen 决定活动边界和全片角色。Faster-Whisper 在固定片段内转写，禁用转写 VAD 和词级时间。整段边界和叠话仍需人工审校。
- 原声试听和训练裁切从活动起点取音频。非叠话片段末端最多保留 2 秒且不超过与下一活动之间的静音中点。末条最多保留 250 毫秒。裁切余量不修改原始活动时间。
- 新 Final 项目的角色试听归档直接使用全片角色编号。改变完整推理参数后，重新运行切分以同步时间和角色。训练使用已确认的干净裁切，叠话和低响度片段保持禁训。

## 最差留一录音均值配置

可以用 `STAGETTS_DIARIZEN_PROFILE` 加载离线冻结的 JSON。完整 worker 验证模型、PLDA 和 WeSpeaker 的摘要，再应用推理步长、中值滤波和聚类值。项目显式聚类值仍优先。运行详情记录在 `speaker_analysis.json`。

```sh
export STAGETTS_DIARIZEN_PROFILE=/absolute/path/diarizen-profile.json
```

现有 [VoxConverse dev](../experiments/joint_shadow_recovery/profile-validation-20261206/voxconverse-dev/diarizen-profile.json) 和 [Earnings-21](../experiments/joint_shadow_recovery/profile-validation-20261206/earnings21/diarizen-profile.json) 配置均选回官方参数。配置文件供复放，单片解析直接应用冻结值。

## Emilia 研究训练入口

训练工具链在 Emilia 配置之外增加以下配置。

```json
{
  "diarization_python": "/absolute/path/.venv-diarizen/bin/python",
  "diarizen_model_path": "/absolute/path/models/diarizen-large-v2",
  "diarizen_embedding_path": "/absolute/path/models/wespeaker-resnet34.bin",
  "diarization_device": "cpu",
  "diarizen_batch_size": 1
}
```

Emilia 保留其 UVR、Silero VAD、Whisper 与 DNSMOS；包装器只替换旧的说话人模型及令牌门槛，训练切段只使用无重叠的说话人区间。旧版基线工人移到 `experiments/`，供离线对照使用。

## 旧片段聚类的离线自动选参

用现有剧本和生成它的原声对白音轨运行。命令使用本地 DiariZen 环境和已就绪的模型，写入新报告目录。

```sh
.venv-diarizen/bin/python experiments/select_speaker_clustering.py \
  --dialogue /path/to/project/script.json \
  --audio /path/to/project/dialogue.wav \
  --model-path .cache/diarizen/diarizen-large-v2 \
  --embedding-path .cache/diarizen/wespeaker-resnet34.bin \
  --device cuda --speakers 14-18 --output-dir workspace/project-speaker-sweep
```

`--device cpu` 可在 CPU 上运行。`--speakers` 可填人数或范围，也可以省略。也可把保存的 DiariZen 请求 JSON 传给 `--dialogue`，直接沿用其中的音频、模型路径和片段。

算法提取一次声纹，固定 `Fa/Fb`，从当前基线向两侧扫描 AHC 距离阈值，最终人数取自 VBx。可用 `--community-track` 加载 `experiments/diarization_worker.py` 生成的同源 Community-1 结果。程序使用普通活动轨，对照经过叠话、串人和覆盖筛选的固定弱标签对，按说话人和说话人组合等权计分。人数只是软先验。证据不足、比较覆盖下降或未发现明确改善时，推荐保留基线。

`report.md` 汇总人数、弱标签错拆与错并、覆盖和试听分歧时间戳。`report.json` 同时保留逐段分配与选参依据。弱标签分数衡量模型间一致性，真实 DER 需要人工参考轨。选参命令仅用于离线比较，剧本、角色绑定和默认解析入口保持原样。

## 旧 WhisperX 基线与对照实验

### 聚类前的叠话检查

在独立环境安装 pyannote.audio 4.x，并将已下载的 Community-1 本地模型目录填入 `PYANNOTE_OVERLAP_MODEL`。将解释器设为 `PYANNOTE_OVERLAP_PYTHON`，并把 `PYANNOTE_OVERLAP_VERSION` 设为安装的精确版本。工作进程使用普通 diarization 输出，保留同一时刻多位说话人的活动区间。

已切好的片段若与叠话相交，剧本会记录 `overlap_turns` 中各位说话人的原片起止时间、`overlap_status=detected` 和 `training_excluded=true`。保留原声供核验，所有片段仍参与 DiariZen 聚类，叠话的聚类标签须审校。叠话未核验时，台词标为禁止训练。研究语料导出只发布通过重叠检查的原始音频，DialogueSidon 分离结果仅供独立分析。

聚类完成后按有效语音 RMS 筛查训练音频。低于 −45 dBFS 或无可用响度的台词标为禁止训练；保留聚类标签和试听。研究语料及 GPT-SoVITS 训练清单同样执行此阈值。

识别和分段以音频为依据。解析后按音频台词时间匹配可选的日文和中文字幕。手动上传的 SRT/VTT 优先于对应语言的内嵌文本字幕。未匹配到原声台词的字幕不进入翻译或配音。LLM 保存校对后的原文和最终译文，WhisperX 听写保存在原有字段。

WhisperX 3.4.5 首轮固定用 `vad_onset = 0.65`、`vad_offset = 0.65`，连续语音窗口约 8 秒，250 毫秒以上停顿保留为首轮片段边界。SaT 评分超过 0.25 的内部句界在前后各 1 秒内复查。复查使用同一份 WhisperX VAD 帧分数和 `0.85 / 0.85` 阈值，检测到至少 200 毫秒的停顿时切在停顿正中。SaT 不可用时会记录日志并保留首轮结果。

原声试听从 WhisperX VAD 检测到的语音起点开始，去掉段首留白。段尾先取相邻语音之间的停顿中点，再将保留的静音限制在最多 2 秒。最后一条有可用余量时保留最多 250 毫秒的源音频。每条 `speech_cue` 保存实际起音、有效语音 RMS dBFS 和配音最晚结束时间。配音可以借用最多 1 秒的后续停顿，翻译、合成检查和导出使用同一窗口。

这是语音片段细切，不保证每一段恰好对应完整语法句。无停顿的长句可能在 VAD 低分点分开；连读、抢话、ASR 漏字和错误的日语词级对齐仍需要审校。

### 本地 SaT

```sh
uv venv .venv-sat
uv pip install --python .venv-sat/bin/python 'wtpsplit[onnx-cpu]==2.2.2' 'transformers<5'
.venv-sat/bin/hf download segment-any-text/sat-3l-sm model_optimized.onnx config.json --revision 137da05 --local-dir .cache/sat/model
.venv-sat/bin/hf download FacebookAI/xlm-roberta-base tokenizer.json tokenizer_config.json config.json --revision e73636d --local-dir .cache/sat/tokenizer
```

Windows 使用 `.venv-sat/Scripts/` 下的解释器和 `hf`。可通过 `SAT_PYTHON` 和 `SAT_ASSET_DIR` 指定其他安装目录。模型下载后在本地离线处理原文。
