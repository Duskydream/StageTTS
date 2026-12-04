# StageTTS VoxConverse v0.3 复现

## 数据与冻结规则

使用 [VoxConverse 官方 RTTM](https://github.com/joonson/voxconverse/tree/24bf60be297701cd7e4ef18550c6d390c1b87365) 的 dev 216 条及 test 232 条。Oxford 的[数据页](https://www.robots.ox.ac.uk/~vgg/data/voxconverse/)目前停止提供音频。若需镜像，使用 [diarizers 社区数据](https://huggingface.co/datasets/diarizers-community/voxconverse) 或其 [0x3 副本](https://huggingface.co/datasets/0x3/voxconverse)。其[打包流程](https://github.com/huggingface/diarizers/tree/main/datasets) 使用 Oxford 发布的 WAV。解包脚本直接写出 Parquet 内的 WAV 字节并核对官方录音 ID。原站离线期间无法做 WAV 原档逐字节复核。评分忽略镜像里的标注字段。

默认 VBx 从当前 checkout 的生产 worker 取值。AutoML 与 `select_speaker_clustering.py` 共用选参规则。Fa、Fb 固定，搜索仅改变 AHC 初始阈值。缺少 Community-1 普通活动轨时，AutoML 使用现有声纹生成固定的自标签对，并补扫录音中实际能改变 AHC 初始分组的阈值。分段来自同一份离线 Silero VAD，所有同输入方法共享相同分段和 WeSpeaker 向量。固定 AHC 使用 VBx 的同一初始聚类，包括单位归一化、centroid linkage、欧氏距离及同一个固定阈值。谱聚类使用 [NeMo v2.4.0 的单尺度 NME-SC](https://github.com/NVIDIA/NeMo/blob/v2.4.0/nemo/collections/asr/parts/utils/offline_clustering.py)。所有方法的聚类输入均无人工 RTTM 或人数。

`infer` 在输出目录写下 `frozen.json`、向量缓存及逐录音预测。其参数没有参考 RTTM 路径。相同配置的中断恢复只处理尚无预测文件的录音。用新的输出目录启动有配置变更的独立实验。在查看 test 评分之前冻结规则，评分之后的变更只能在新的独立实验中披露。

## 命令

在当前 checkout 根目录运行。路径变量指向已准备的本地资产。

```bash
DATA=/path/to/voxconverse
RUN=/path/to/new/voxconverse-run
DZ_PY=/path/to/diarizen-python
DIARIZEN=/path/to/diarizen-large-v2
WESPEAKER=/path/to/wespeaker-resnet34.bin
SILERO=/path/to/silero-vad/src/silero_vad
mkdir -p "$DATA" "$RUN/vendor"

curl -fL https://codeload.github.com/joonson/voxconverse/zip/24bf60be297701cd7e4ef18550c6d390c1b87365 -o "$DATA/refs.zip"
unzip "$DATA/refs.zip" -d "$DATA"
REF="$DATA/voxconverse-24bf60be297701cd7e4ef18550c6d390c1b87365"
curl -fL https://raw.githubusercontent.com/NVIDIA/NeMo/v2.4.0/nemo/collections/asr/parts/utils/offline_clustering.py -o "$RUN/vendor/offline_clustering.py"

# 如果已经持有官方 WAV，直接放在 "$DATA/audio/dev" 和 "$DATA/audio/test"。
# 如使用 Parquet 镜像，先取得完整分片。下载中断后可续传 .part 文件。
MIRROR=https://huggingface.co/datasets/0x3/voxconverse/resolve/main/data
mkdir -p "$DATA/parquet"
for SPLIT in dev test; do
  N=5
  if [ "$SPLIT" = test ]; then N=11; fi
  for ((i=0; i<N; i++)); do
    NAME=$(printf '%s-%05d-of-%05d.parquet' "$SPLIT" "$i" "$N")
    TARGET="$DATA/parquet/$NAME"
    if [ ! -f "$TARGET" ]; then
      curl -fL --retry 2 -C - "$MIRROR/$NAME?download=true" -o "$TARGET.part" &&
        mv "$TARGET.part" "$TARGET" || exit 1
    fi
  done
done

# 在装有 pyarrow 的 Python 3.12+ 环境执行。
for SPLIT in dev test; do
  python experiments/extract_voxconverse.py "$DATA/parquet/$SPLIT"-*.parquet \
    --references "$REF/$SPLIT" --output "$DATA/audio/$SPLIT" \
    | tee "$RUN/$SPLIT-shards.tsv"
done

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
run_vox() {
  local split=$1 output=$2
  shift 2
  "$DZ_PY" experiments/voxconverse.py infer --split "$split" \
    --audio "$DATA/audio/$split" --output "$output" --device cuda \
    --model "$DIARIZEN" --embedding "$WESPEAKER" \
    --vad-model "$SILERO/data/silero_vad.jit" --silero-utils "$SILERO/utils_vad.py" \
    --spectral-source "$RUN/vendor/offline_clustering.py" "$@" &&
  "$DZ_PY" experiments/voxconverse.py score --references "$REF/$split" --output "$output"
}

run_vox dev "$RUN/smoke" --limit 3
run_vox dev "$RUN/dev"
run_vox test "$RUN/test"
```

有本地 Community-1 资产时，先用独立的 pyannote.audio 4.x 环境运行下列命令。填入实际安装的 package 版本和本地模型目录。再为对应 `run_vox` 调用传入 `--community-tracks "$RUN/teacher/$SPLIT"`。只有同一音频的普通活动轨用于弱标签和端到端评分。端到端 Community-1 同时是教师，其一致性无法独立验证 AutoML。没有教师时从同一份 WeSpeaker 向量构造声学核心。核心内片段两两余弦相似度至少为 0.60，核心至少包含 3 段。只在跨核心的最高相似度不超过 0.40 时生成负例。正例按核心等权，负例按核心组合等权，至少覆盖两组正例和一组负例。弱标签覆盖、有效配对覆盖和增益门槛仍生效。自标签直接依赖 WeSpeaker，收益由官方 RTTM 独立检验。

```bash
for SPLIT in dev test; do
  "$COMMUNITY_PY" experiments/voxconverse_community.py --audio "$DATA/audio/$SPLIT" \
    --output "$RUN/teacher/$SPLIT" --model "$COMMUNITY_MODEL" \
    --package-version "$COMMUNITY_PACKAGE_VERSION" --device cuda
done
```

## 复用已冻结的声纹缓存

有既往无教师运行的 `frozen.json`、`prediction/` 和 `embeddings/` 时，可跳过 VAD 和声纹提取。命令核对模型和音频摘要，并复算逐录音默认 VBx，验证与冻结基线一致。预测结束后再调用 `score`。

```bash
"$DZ_PY" experiments/voxconverse.py retune --previous-run "$RUN/dev" \
  --output "$RUN/dev-self-labels" --model "$DIARIZEN" --embedding "$WESPEAKER"
"$DZ_PY" experiments/voxconverse.py score --references "$REF/dev" --output "$RUN/dev-self-labels"
```

伪标签选阈值的思路来自 [Dissen、Harpaz 和 Keshet 2026](https://ieeexplore.ieee.org/abstract/document/11493729)。公开的 [2022 前作第 3.2 节](https://arxiv.org/pdf/2204.04166) 描述了先取高纯度聚类子集再调停止阈值。此处沿用 StageTTS 的 WeSpeaker、PLDA 和 VBx，声学核心规则是本实验的实现。单片命令可显式加 `--self-labels`，保留原来的 Community-1 评分路径。

## 输出与口径

- `recordings.csv` 给出逐录音 DER、JER、漏检／误报／混淆秒数、预测人数、推荐阈值和回退理由。 `recordings.json` 还记录候选弱标签评分、输入哈希及方法失败。
- `summary.json` 给出总表、受影响的录音 ID、同一批录音上的聚类比较和独立端到端表。主结果为全音频 UEM、0 秒 collar、计入参考叠话。另算排除参考叠话的结果。全语料 DER 按参考说话人秒汇总，JER 按参考说话人汇总。
- AutoML 差值定义为 AutoML DER 减固定 VBx DER。配对 bootstrap 按录音有放回抽样，每次重算全语料比率。用同一参考分母比较两组。
- 耗时分别记录 VAD、WeSpeaker、各聚类、选参额外耗时和 Community-1 推理时间。选参额外耗时与默认 VBx、共享前处理、教师生成时间分列。模型启动和音频下载、向量缓存落盘、RTTM 写出和评分属于实验用时。
- `rttm/` 与 `uem/` 保存实际参与计分的轨道和区间。机上模型文件、源码、音频和镜像分片可通过相应记录的 SHA-256 核对。
- 官方参考 RTTM 尾端超出 WAV 时长时，评分器按已设定的全音频 UEM 裁定计分区间。`reference_tail_outside_uem_seconds` 记录每条受影响录音的超出秒数，原始参考标注和冻结预测均保留。
