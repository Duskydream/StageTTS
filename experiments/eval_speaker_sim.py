"""实验四：动态情绪参考路由 vs 静态单参考音的声纹相似度评测。

基于 GPT-SoVITS 捆绑的 ERes2NetV2 说话人模型，计算合成成品与角色参考音的余弦相似度。
实现复用 experiments/eval_pipeline.py 的 speaker_sim 指标（零新增模型依赖）。

用法：
  python experiments/eval_speaker_sim.py --script-path workspace/proj/script.json --output-json experiments/results_speaker_sim.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.eval_pipeline import _speaker_similarity  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="基于 ERes2NetV2 计算合成音频与参考音频的声纹余弦相似度")
    parser.add_argument("--script-path", type=Path, required=True, help="待评测项目 script.json")
    parser.add_argument("--output-json", type=Path, default=Path("experiments/results_speaker_sim.json"))
    parser.add_argument("--limit", type=int, default=None, help="最多评测句数")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_id = args.script_path.parent.name
    result = _speaker_similarity(project_id, limit=args.limit)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eval_speaker_sim] {result.get('status')} -> {args.output_json}")


if __name__ == "__main__":
    main()
