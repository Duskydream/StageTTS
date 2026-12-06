# StageTTS AutoML 实验记录

[方法、试验历史与主要结果](../../docs/automl_math.md) 从早期切分校准讲到完整 DiariZen 的联合参数搜索。此目录是公开的数值归档。VoxConverse 的全量 dev/test 与每套各 3 条的冻结验证子集应按 `study`、`dataset`、`split` 分别汇总。

| 文件 | 内容 |
| --- | --- |
| [diarization_scores.csv](diarization_scores.csv) | 11,028 条逐录音评分记录，含／去叠话分别列出。覆盖双 VAD 网格、四组对照、固定切分教师对照、官方完整 DiariZen、GP、影子与分段试验、两轮最终冻结验证 |
| [weak_ranking.csv](weak_ranking.csv) | 106 组候选的 636 条录音／分区评分记录。包含全部参数、同异人覆盖、每录音损失差、留一均值与四种排序目标 |
| [decisions.json](decisions.json) | 冻结参数与摘要、各条排序的验证结果、动态门槛、Pareto、跨档复核、分歧证据和极端参数的对照 |
| [source_hashes.json](source_hashes.json) | 71 份原始归档 JSON 的相对路径和 SHA-256，方便与实验工作树上的原件核对 |

`diarization_scores.csv` 中 `der_fraction` 为比例值，汇总 DER 应先加总漏检、误报、混淆与参考说话人秒，再相除，乘 100 获得百分比。`weak_ranking.csv` 的训练和审核行共享同一逐录音差值；重算留一时按 `study, dataset, trial, recording` 去重。留一目标是所有留一均值的最大值。`configuration` 在最终池中是该分区封存的 trial 编号，冻结决策里分别记录搜索编号和验证编号。

冻结验证使用此前已用过的录音，适合对照不同选参策略。归档字段限于参数、数据集录音标识、分数、诊断和摘要。
