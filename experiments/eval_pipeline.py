"""StageTTS 客观评测系统。

指标：
- segmentation：长段/碎片比例、槽位时长分布、链式时间戳比例；可选 gold 边界 F1。
- duration_fit：fill 分布、溢出/不足、变速统计。
- audio_health：首/尾/内部静音、活跃比、异常句数。
- speaker_sim：用捆绑 ERes2NetV2 计算「合成成品 ↔ 角色参考音」声纹余弦（音色保持度）。

用法：
  python -m experiments.eval_pipeline --projects workspace/argo_verify --output experiments/results/argo.json
  python -m experiments.eval_pipeline --projects workspace/argo_verify --speaker-sim --limit 20
  python -m experiments.eval_pipeline --projects workspace/a workspace/b --compare --output experiments/results/ab.json

gold 边界文件（可选）：JSON {"boundaries": [12.3, 45.6, ...]}（秒，人工校对的句界）。
无 gold 时不声称切分准确率，只报告结构指标。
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


def boundary_f1(predicted: list[float], gold: list[float], *, tolerance: float = 0.3) -> dict:
    """Match predicted boundaries to gold within tolerance (greedy nearest)."""
    if not gold:
        return {"status": "not_evaluated_no_gold"}
    remaining = sorted(gold)
    tp = 0
    for pred in sorted(predicted):
        best = None
        for i, g in enumerate(remaining):
            if abs(g - pred) <= tolerance and (best is None or abs(g - pred) < abs(remaining[best] - pred)):
                best = i
        if best is not None:
            tp += 1
            remaining.pop(best)
    precision = tp / len(predicted) if predicted else 0.0
    recall = tp / len(gold)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"status": "evaluated", "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4), "tolerance_seconds": tolerance, "gold_boundaries": len(gold)}


def evaluate_project(project_dir: Path, *, speaker_sim: bool = False, limit: int | None = None,
                     gold: dict | None = None) -> dict:
    from backend import config
    from backend.services.project_metrics import compute_project_metrics

    project_id = project_dir.name
    report: dict = {"project_id": project_id, "generated_at": time.time()}
    metrics = compute_project_metrics(project_id)
    report["segmentation"] = metrics.segmentation
    report["duration_fit"] = metrics.duration_fit
    report["audio_health"] = metrics.audio_health
    report["source_gaps"] = metrics.source_gaps
    report["references"] = metrics.references
    report["issues"] = metrics.issues
    if gold and gold.get("boundaries"):
        from backend.agent.tools import load_project_script

        script = load_project_script(project_id)
        predicted = [seg.start for seg in script.segments if seg.start > 0.5]
        report["boundary_accuracy"] = boundary_f1(predicted, [float(x) for x in gold["boundaries"]])
    else:
        report["boundary_accuracy"] = {"status": "not_evaluated_no_gold"}

    if speaker_sim:
        report["speaker_sim"] = _speaker_similarity(project_id, limit=limit)
    return report


def _speaker_similarity(project_id: str, *, limit: int | None = None) -> dict:
    """Cosine similarity between synthesized WAVs and the character's reference clips."""
    from backend import config
    from backend.agent.tools import load_project_script
    from backend.services.speaker_verification import _run_embeddings

    script = load_project_script(project_id)
    items: list[dict] = []
    pairs: list[tuple[int, str, str]] = []  # (segment_id, tts_key, ref_key)
    ready = [seg for seg in script.segments if seg.tts_wav and seg.status == "ready" and not seg.keep_original]
    if limit:
        ready = ready[:limit]
    ref_keys: dict[str, str] = {}
    for seg in ready:
        character = script.characters.get(seg.speaker)
        if not character:
            continue
        ref = (character.emotion_refs or {}).get(seg.emotion) or (character.emotion_refs or {}).get("neutral")
        if not ref or not ref.wav:
            continue
        try:
            tts_path = config.resolve_media_path(seg.tts_wav)
            ref_path = config.resolve_media_path(ref.wav)
        except ValueError:
            continue
        if not tts_path.is_file() or not ref_path.is_file():
            continue
        tts_key = f"tts:{seg.id}"
        if seg.speaker not in ref_keys:
            ref_keys[seg.speaker] = f"ref:{seg.speaker}"
            items.append({"id": ref_keys[seg.speaker], "wav": str(ref_path)})
        items.append({"id": tts_key, "wav": str(tts_path)})
        pairs.append((seg.id, tts_key, ref_keys[seg.speaker]))
    if not pairs:
        return {"status": "not_evaluated_no_pairs"}
    try:
        embeddings = _run_embeddings(items)
    except (ValueError, RuntimeError) as exc:
        return {"status": "not_run", "reason": str(exc)}
    sims = []
    per_segment = []
    for seg_id, tts_key, ref_key in pairs:
        a, b = embeddings.get(tts_key), embeddings.get(ref_key)
        if not a or not b:
            continue
        cos = sum(x * y for x, y in zip(a, b))
        sims.append(cos)
        per_segment.append({"segment_id": seg_id, "cosine": round(cos, 4)})
    if not sims:
        return {"status": "not_evaluated_no_embeddings"}
    ordered = sorted(sims)
    return {
        "status": "evaluated",
        "model": "eres2netv2",
        "pairs": len(sims),
        "cosine_mean": round(sum(sims) / len(sims), 4),
        "cosine_p10": round(ordered[int(0.1 * (len(ordered) - 1))], 4),
        "cosine_p50": round(ordered[len(ordered) // 2], 4),
        "low_similarity_count": sum(1 for v in sims if v < 0.5),
        "per_segment": per_segment,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projects", nargs="+", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--speaker-sim", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--gold", type=Path, default=None, help="gold 边界 JSON（单项目时生效）")
    parser.add_argument("--compare", action="store_true", help="输出多项目对比表")
    args = parser.parse_args()
    gold = json.loads(args.gold.read_text(encoding="utf-8")) if args.gold else None
    reports = [evaluate_project(p, speaker_sim=args.speaker_sim, limit=args.limit, gold=gold) for p in args.projects]
    result = {"version": "1.0", "reports": reports}
    if args.compare and len(reports) > 1:
        result["comparison"] = [
            {
                "project_id": r["project_id"],
                "overlong": r["segmentation"]["overlong_count"],
                "tiny": r["segmentation"]["tiny_count"],
                "overflow": r["duration_fit"]["overflow_count"],
                "underflow": r["duration_fit"]["underflow_count"],
                "slowed": r["duration_fit"]["slowed_count"],
                "audio_anomalies": r["audio_health"]["anomaly_count"],
                "true_early_finish": (r.get("source_gaps") or {}).get("true_early_finish_count"),
                "issues": r["issues"]["issue_count"],
                "speaker_sim_mean": (r.get("speaker_sim") or {}).get("cosine_mean"),
            }
            for r in reports
        ]
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(f"written {args.output}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
