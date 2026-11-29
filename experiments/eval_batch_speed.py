"""实验二：按角色分组批量合成 vs 逐句切换权重的耗时对比。

对同一项目的待合成片段，分别以「分组批处理」（现行铁律）与「逐句时间序」调用
synthesize_segments_grouped，记录总耗时与平均单句耗时；显存峰值建议配合
nvidia-smi 采样（本脚本记录可选的 GPU 读数）。

用法：
  python experiments/eval_batch_speed.py --script-path workspace/proj/script.json --segment-ids 0 1 2 3
注意：会真实调用 TTS 服务并覆盖试听 WAV，请在副本项目上运行。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="评测按说话人分组批处理与逐句顺序合成的耗时")
    parser.add_argument("--script-path", type=Path, required=True)
    parser.add_argument("--segment-ids", nargs="*", type=int, default=None)
    parser.add_argument("--output-json", type=Path, default=Path("experiments/results_batch_speed.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from backend.agent.tools import load_project_script
    from backend.services.task_runner import read_gpu_memory
    from backend.services.tts_client import synthesize_segments_grouped

    project_id = args.script_path.parent.name
    script = load_project_script(project_id)
    ids = args.segment_ids or [seg.id for seg in script.segments if not seg.keep_original][:12]
    results = {}
    for mode in ("grouped", "sequential"):
        trial = script.model_copy(deep=True)
        for seg in trial.segments:
            if seg.id in ids:
                seg.status = "pending"
        start = time.perf_counter()
        if mode == "grouped":
            synthesized, errors = synthesize_segments_grouped(trial, ids)
        else:
            synthesized, errors = [], []
            for seg_id in ids:  # time order forces per-line weight switches
                done, errs = synthesize_segments_grouped(trial, [seg_id])
                synthesized.extend(done)
                errors.extend(errs)
        elapsed = time.perf_counter() - start
        results[mode] = {
            "elapsed_seconds": round(elapsed, 2),
            "synthesized": len(synthesized),
            "per_line_seconds": round(elapsed / max(1, len(synthesized)), 2),
            "errors": errors[:5],
            "gpu": read_gpu_memory(),
        }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eval_batch_speed] {results['grouped']['elapsed_seconds']}s vs {results['sequential']['elapsed_seconds']}s -> {args.output_json}")


if __name__ == "__main__":
    main()
