"""StageTTS 客观评测系统。

指标：
- segmentation：长段/碎片比例、槽位时长分布、链式时间戳比例；可选 gold 边界 F1。
- duration_fit：fill 分布、溢出/不足、变速统计。
- audio_health：首/尾/内部静音、活跃比、异常句数。
- speaker_sim：用捆绑 ERes2NetV2 计算「合成成品 ↔ 角色参考音」声纹余弦（音色保持度），
  并给出串角裕量（成品更像本角色还是别的角色）。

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


def boundary_f1(predicted: list[float], gold: list[float], *, tolerance: float = 0.25) -> dict:
    """Match predicted boundaries to gold within tolerance (greedy nearest).

    默认容差与 experiments/harness 的边界 F1 主口径一致（0.25s）。
    """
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
    """Cosine similarity between synthesized WAVs and the character's reference clips.

    同时给出串角裕量 margin = cos(成品, 本角色参考) − max cos(成品, 其他角色参考)：
    正值越大说明音色越「只像自己」，负值说明成品更像别的角色。
    """
    from backend import config
    from backend.agent.tools import load_project_script
    from backend.services.speaker_verification import _SUSPICIOUS_MARGIN, _cos, _run_embeddings

    script = load_project_script(project_id)
    items: list[dict] = []
    pairs: list[tuple[int, str, str, list[str]]] = []
    ready = [seg for seg in script.segments if seg.tts_wav and seg.status == "ready" and not seg.keep_original]
    if limit:
        ready = ready[:limit]
    ref_keys: dict[tuple[str, str], str] = {}
    ref_speakers: dict[str, str] = {}

    def register_ref(speaker: str, emotion: str) -> str | None:
        character = script.characters.get(speaker)
        refs = (character.emotion_refs or {}) if character else {}
        ref, used = refs.get(emotion), emotion
        if not ref or not ref.wav:
            ref, used = refs.get("neutral"), "neutral"
        if not ref or not ref.wav:
            return None
        cache_key = (speaker, used)
        if cache_key in ref_keys:
            return ref_keys[cache_key]
        try:
            path = config.resolve_media_path(ref.wav)
        except ValueError:
            return None
        if not path.is_file():
            return None
        key = f"ref:{speaker}:{used}"
        items.append({"id": key, "wav": str(path)})
        ref_keys[cache_key] = key
        ref_speakers[key] = speaker
        return key

    names = [name for name in script.characters if name != "UNKNOWN"]
    for seg in ready:
        own_key = register_ref(seg.speaker, seg.emotion)
        if own_key is None:
            continue
        try:
            tts_path = config.resolve_media_path(seg.tts_wav)
        except ValueError:
            continue
        if not tts_path.is_file():
            continue
        tts_key = f"tts:{seg.id}"
        items.append({"id": tts_key, "wav": str(tts_path)})
        rivals: list[str] = []
        for name in names:
            if name == seg.speaker:
                continue
            key = register_ref(name, seg.emotion)
            if key:
                rivals.append(key)
        pairs.append((seg.id, tts_key, own_key, rivals))
    if not pairs:
        return {"status": "not_evaluated_no_pairs"}
    try:
        embeddings = _run_embeddings(items)
    except (ValueError, RuntimeError) as exc:
        return {"status": "not_run", "reason": str(exc)}
    sims: list[float] = []
    margins: list[float] = []
    per_segment = []
    cross_speaker = 0
    for seg_id, tts_key, own_key, rivals in pairs:
        vec, own_vec = embeddings.get(tts_key), embeddings.get(own_key)
        if not vec or not own_vec:
            continue
        own = _cos(vec, own_vec)
        sims.append(own)
        row = {"segment_id": seg_id, "cosine": round(own, 4)}
        best_other: float | None = None
        best_name: str | None = None
        for key in rivals:
            other_vec = embeddings.get(key)
            if not other_vec:
                continue
            cos = _cos(vec, other_vec)
            if best_other is None or cos > best_other:
                best_other, best_name = cos, ref_speakers[key]
        if best_other is not None:
            margin = own - best_other
            margins.append(margin)
            row["margin"] = round(margin, 4)
            row["best_other_speaker"] = best_name
            row["best_other_similarity"] = round(best_other, 4)
            if best_other - own >= _SUSPICIOUS_MARGIN:
                cross_speaker += 1
        per_segment.append(row)
    if not sims:
        return {"status": "not_evaluated_no_embeddings"}
    ordered = sorted(sims)
    report = {
        "status": "evaluated",
        "model": "eres2netv2",
        "pairs": len(sims),
        "cosine_mean": round(sum(sims) / len(sims), 4),
        "cosine_p10": round(ordered[int(0.1 * (len(ordered) - 1))], 4),
        "cosine_p50": round(ordered[len(ordered) // 2], 4),
        "low_similarity_count": sum(1 for v in sims if v < 0.5),
        "per_segment": per_segment,
    }
    if margins:
        ordered_m = sorted(margins)
        report["margin"] = {
            "pairs": len(margins),
            "mean": round(sum(margins) / len(margins), 4),
            "p10": round(ordered_m[int(0.1 * (len(ordered_m) - 1))], 4),
            "min": round(ordered_m[0], 4),
            "cross_speaker_count": cross_speaker,
            "low_margin_count": sum(1 for m in margins if m < _SUSPICIOUS_MARGIN),
            "suspicious_margin": _SUSPICIOUS_MARGIN,
        }
    else:
        report["margin"] = {"status": "not_evaluated_single_speaker"}
    return report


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
                "speaker_margin_mean": ((r.get("speaker_sim") or {}).get("margin") or {}).get("mean"),
                "cross_speaker": ((r.get("speaker_sim") or {}).get("margin") or {}).get("cross_speaker_count"),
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
