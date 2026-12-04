"""Sweep DiariZen AHC thresholds on one film's saved dialogue units, offline.

Run with the DiariZen Python interpreter. Supply a project script or a saved
DiariZen request as --dialogue. For a script, pass local --audio, --model-path
and --embedding-path. The optional --community-track is the existing
diarization_worker.py result for the same audio (ordinary Community-1 track).
Write results to a new --output-dir.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from workers.diarizen_worker import (
    _load_diarizen,
    cluster_dialogue_embeddings,
    clustering_parameters,
    embed_dialogue_units,
    run_request,
    validate_request,
)
from workers.speaker_pipeline import assign_interval, validate_spans

OFFSETS = (-0.06, -0.04, -0.02, 0.02, 0.04, 0.06)
MIN_ACTIVITY_COVERAGE = 0.80
NEARBY_SECONDS = 30
MIN_WEAK_COVERAGE = 0.25
MIN_PAIR_COVERAGE = 0.80
MIN_PAIRS = 20
MIN_GROUPS = 3
MIN_GAIN = 0.01
MAX_COMPONENT_REGRESSION = 0.02
MAX_COUNT_PENALTY = 0.02
PRIMARY = ("split", "merge_nearby")
SELF_LABEL_POLICY = {
    "core_min_cosine": 0.60,
    "negative_max_cosine": 0.40,
    "min_core_units": 3,
    "min_positive_groups": 2,
    "min_negative_groups": 1,
    "adaptive_threshold_quantiles": [0.0, 0.25, 0.50, 0.75, 1.0],
    "max_threshold": 1.0,
}


def speaker_range(value: str) -> tuple[int, int]:
    try:
        pieces = [int(part) for part in value.split("-")]
        low, high = (pieces * 2 if len(pieces) == 1 else pieces)
        if 0 < low <= high:
            return low, high
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("use a positive count or range, e.g. 16 or 14-18")


def dialogue_units(segments: list[dict]) -> list[dict]:
    units = []
    for row in segments:
        start = row.get("source_audio_start")
        end = row.get("source_audio_end")
        units.append({"id": row["id"], "start": row["start"] if start is None else start,
                      "end": row["end"] if end is None else end})
    return units


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ordinary_activity(path: Path, audio: Path, audio_hash: str, duration: float) -> list[dict]:
    result = json.loads(path.read_text(encoding="utf-8"))
    if (result.get("backend"), result.get("status"), result.get("protocol_version")) != (
        "community-1", "completed", "1.0"
    ):
        raise ValueError("weak labels require a completed Community-1 worker result")
    track_hash = result.get("source_audio_sha256")
    if track_hash:
        matches_audio = track_hash == audio_hash
    else:
        matches_audio = bool(result.get("audio_path")) and Path(result["audio_path"]).resolve() == audio
    if not matches_audio:
        raise ValueError("Community-1 result does not identify the same source audio")
    return validate_spans(result["diarization_spans"], duration + 1)


def weak_evidence(units: list[dict], spans: list[dict]) -> tuple[list[dict], dict]:
    """Freeze the pair universe before any candidate is scored."""
    labels = {}
    excluded = Counter()
    for unit in units:
        speaker, reason = assign_interval(unit["start"], unit["end"], spans, MIN_ACTIVITY_COVERAGE)
        if reason:
            excluded[reason] += 1
        else:
            labels[unit["id"]] = speaker
    return label_pairs(units, labels), {"labelled_units": len(labels), "excluded_units_by_reason": dict(excluded),
                                       "weak_label_coverage": len(labels) / len(units) if units else 0.0,
                                       "unit_labels": labels}


def label_pairs(units: list[dict], labels: dict, negative_groups: set | None = None) -> list[dict]:
    eligible = sorted((unit for unit in units if unit["id"] in labels), key=lambda row: (row["start"], row["id"]))
    pairs = []
    for left, right in combinations(eligible, 2):
        first, second = left["id"], right["id"]
        speakers = sorted({labels[first], labels[second]})
        if len(speakers) == 1:
            kind = "split"
        elif negative_groups is not None and tuple(speakers) not in negative_groups:
            continue
        elif right["start"] - left["end"] <= NEARBY_SECONDS:
            kind = "merge_nearby"
        else:
            kind = "merge_distant"
        pairs.append({"ids": [first, second], "kind": kind, "community_ids": speakers})
    return pairs


def self_label_evidence(embedded, baseline: float) -> tuple[list[dict], dict, list[float]]:
    """Build conservative acoustic cores without inspecting any VBx prediction."""
    import numpy as np
    from scipy.cluster.hierarchy import fcluster, linkage, maxdists
    from scipy.spatial.distance import squareform

    rows, valid, vectors = embedded
    thresholds = sweep_thresholds(baseline)
    labels = {}
    negatives = set()
    supported_core_count = 0
    if vectors is not None and len(valid) >= 2:
        values = np.asarray(vectors[:, 0, :])
        values = values / np.linalg.norm(values, axis=1, keepdims=True)
        affinity = np.clip(values @ values.T, -1, 1)
        distance = 1.0 - affinity
        np.fill_diagonal(distance, 0)
        core_tree = linkage(squareform(distance, checks=False), method="complete")
        groups = fcluster(core_tree, 1 - SELF_LABEL_POLICY["core_min_cosine"], criterion="distance")
        cores = {str(group): np.flatnonzero(groups == group) for group in np.unique(groups)}
        cores = {key: members for key, members in cores.items() if len(members) >= SELF_LABEL_POLICY["min_core_units"]}
        for a, b in combinations(sorted(cores), 2):
            if np.max(affinity[np.ix_(cores[a], cores[b])]) <= SELF_LABEL_POLICY["negative_max_cosine"]:
                negatives.add((a, b))
        supported = {key for pair in negatives for key in pair}
        supported_core_count = len(supported)
        for key in supported:
            labels.update((rows[valid[index]]["id"], key) for index in cores[key])

        # VBx uses centroid linkage and a distance cutoff. maxdists handles
        # inversions in that dendrogram, matching scipy's distance criterion.
        tree = linkage(values, method="centroid", metric="euclidean")
        cuts = np.unique(maxdists(tree))
        outside_grid = cuts[((cuts < min(thresholds)) | (cuts > max(thresholds)))
                            & (cuts > 0) & (cuts <= SELF_LABEL_POLICY["max_threshold"])]
        if outside_grid.size:
            positions = np.rint(np.asarray(SELF_LABEL_POLICY["adaptive_threshold_quantiles"])
                                * (outside_grid.size - 1)).astype(int)
            thresholds.extend(float(cut) for cut in np.unique(outside_grid[positions]))

    pairs = label_pairs(rows, labels, negatives)
    return pairs, {"evidence_source": "wespeaker_acoustic_cores", "labelled_units": len(labels),
                   "excluded_units_by_reason": {"outside_supported_acoustic_cores": len(rows) - len(labels)},
                   "weak_label_coverage": len(labels) / len(rows) if rows else 0.0, "unit_labels": labels,
                   "supported_core_count": supported_core_count, "negative_core_pairs": len(negatives)}, thresholds


def assigned(rows: list[dict]) -> dict[int, str]:
    # The production worker emits string labels. Reserve negative IDs for
    # unassigned slots should a different fork return the sentinel.
    return {row["id"]: row["speaker"] for row in rows
            if row["speaker"] != "UNKNOWN" and int(row["speaker"]) >= 0}


def sweep_thresholds(baseline: float) -> list[float]:
    neighbors = {round(baseline + offset, 8) for offset in OFFSETS}
    return [baseline, *sorted(value for value in neighbors if 0 < value <= 1 and value != baseline)]


def pair_outcome(pair: dict, labels: dict[int, str]) -> bool | None:
    left, right = pair["ids"]
    if left not in labels or right not in labels:
        return None
    same = labels[left] == labels[right]
    return same != (pair["kind"] == "split")


def pair_metrics(pairs: list[dict], labels: dict[int, str]) -> dict:
    groups = {kind: defaultdict(Counter) for kind in (*PRIMARY, "merge_distant")}
    for pair in pairs:
        group = groups[pair["kind"]][tuple(pair["community_ids"])]
        group["total"] += 1
        error = pair_outcome(pair, labels)
        if error is not None:
            group["compared"] += 1
            group["errors"] += error

    groups["merge_all"] = groups["merge_nearby"].copy()
    for key, distant in groups["merge_distant"].items():
        groups["merge_all"][key] = groups["merge_all"][key] + distant

    result = {}
    for kind, by_speaker in groups.items():
        comparable = [group for group in by_speaker.values() if group["compared"]]
        result[kind] = {
            "macro_error": mean(group["errors"] / group["compared"] for group in comparable) if comparable else None,
            "macro_coverage": mean(group["compared"] / group["total"] for group in by_speaker.values())
            if by_speaker else None,
            "pairs": sum(group["total"] for group in by_speaker.values()),
            "compared_pairs": sum(group["compared"] for group in comparable),
            "groups": len(by_speaker),
            "compared_groups": len(comparable),
        }
    return result


def penalty(count: int, hint: tuple[int, int] | None) -> float:
    if hint is None:
        return 0.0
    low, high = hint
    distance = max(low - count, count - high, 0)
    return MAX_COUNT_PENALTY * distance / (distance + 1)


def summarize(parameters: dict, rows: list[dict], pairs: list[dict], hint: tuple[int, int] | None) -> dict:
    labels = assigned(rows)
    count = len(set(labels.values()))
    return {"parameters": parameters, "speakers": count,
            "unassigned_fraction": 1 - len(labels) / len(rows) if rows else 0.0, "pair_metrics": pair_metrics(pairs, labels),
            "speaker_count_penalty": penalty(count, hint), "assignments": rows}


def choose(candidates: list[dict], pairs: list[dict], coverage: float, *, self_labels: bool = False) -> dict:
    baseline, *alternatives = candidates
    baseline_labels = assigned(baseline["assignments"])
    # All eligible alternatives contain these exact assignments' IDs; use
    # the same compared subset even if another run can additionally label a unit.
    baseline_pairs = [pair for pair in pairs if pair_outcome(pair, baseline_labels) is not None]
    baseline_metrics = baseline["pair_metrics"]
    primary = ("split", "merge_all") if self_labels else PRIMARY
    min_groups = (SELF_LABEL_POLICY["min_positive_groups"], SELF_LABEL_POLICY["min_negative_groups"]) if self_labels else (
        MIN_GROUPS, MIN_GROUPS)
    reasons = []
    if coverage < MIN_WEAK_COVERAGE:
        reasons.append("weak_label_coverage_below_minimum")
    for kind, minimum in zip(primary, min_groups, strict=True):
        metrics = baseline_metrics[kind]
        if metrics["compared_pairs"] < MIN_PAIRS or metrics["compared_groups"] < minimum:
            reasons.append(f"{kind}_has_too_few_compared_pairs_or_groups")
        if (metrics["macro_coverage"] or 0) < MIN_PAIR_COVERAGE:
            reasons.append(f"{kind}_has_low_effective_pair_coverage")

    def errors(metrics):
        return [metrics[kind]["macro_error"] for kind in primary]

    baseline_errors = errors(baseline_metrics)
    baseline_score = None if None in baseline_errors else mean(baseline_errors)
    baseline.update(comparison_score=None if baseline_score is None else baseline_score + baseline["speaker_count_penalty"],
                    weak_gain_vs_default=0.0 if baseline_score is not None else None)
    ranked = []
    accepted = []
    for index, candidate in enumerate(alternatives, 1):
        labels = assigned(candidate["assignments"])
        blockers = reasons.copy()
        if not labels.keys() >= baseline_labels.keys():
            blockers.append("lost_default_assignment_or_pair_coverage")
        candidate.update(comparison_score=None, weak_gain_vs_default=None, selection_blockers=blockers)
        if blockers:
            continue
        compared_errors = errors(pair_metrics(baseline_pairs, labels))
        gain = baseline_score - mean(compared_errors)
        score = mean(compared_errors) + candidate["speaker_count_penalty"]
        candidate.update(comparison_score=score, weak_gain_vs_default=gain)
        if gain < MIN_GAIN:
            blockers.append("weak_gain_below_minimum")
        if any(new - old > MAX_COMPONENT_REGRESSION for new, old in zip(compared_errors, baseline_errors)):
            blockers.append("split_or_merge_regression")
        if score >= baseline_score + baseline["speaker_count_penalty"]:
            blockers.append("no_gain_with_soft_speaker_prior")
        distance = abs(candidate["parameters"]["ahc_threshold"] - baseline["parameters"]["ahc_threshold"])
        rank = (score, distance, index)
        ranked.append(rank)
        if not blockers:
            accepted.append(rank)

    recommended = min(accepted)[-1] if accepted else 0
    return {"recommended_index": recommended, "best_scored_alternative_index": min(ranked)[-1] if ranked else None,
            "evidence_source": "wespeaker_acoustic_cores" if self_labels else "community-1",
            "primary_metrics": primary,
            "reasons": reasons or (["no_candidate_with_clear_weak_label_improvement"] if not recommended
                                   else ["clear_weak_label_improvement"])}


def partition(rows: list[dict]) -> frozenset:
    groups = defaultdict(set)
    for key, label in assigned(rows).items():
        groups[label].add(key)
    return frozenset(frozenset(group) for group in groups.values())


def listening_examples(default: list[dict], alternative: list[dict], pairs: list[dict]) -> list[dict]:
    left, right = assigned(default), assigned(alternative)
    common_ids = left.keys() & right.keys()
    common = sorted((row for row in default if row["id"] in common_ids),
                    key=lambda row: (row["start"], row["id"]))
    weak = {frozenset(pair["ids"]): pair for pair in pairs}
    buckets = defaultdict(list)
    for first, second in combinations(common, 2):
        a, b = first["id"], second["id"]
        before, after = left[a] == left[b], right[a] == right[b]
        if before == after:
            continue
        pair = weak.get(frozenset((a, b)))
        comparison = "no_weak_pair"
        if pair:
            comparison = "weak_agreement_improves" if pair_outcome(pair, left) else "weak_agreement_regresses"
        key = (comparison, pair["kind"] if pair else "unlabelled", "merged" if after else "split")
        gap = max(0, second["start"] - first["end"])
        buckets[key].append((gap, a, b, first, second))
    used = set()
    examples = []
    for key, options in sorted(buckets.items(), key=lambda item: (item[0][0] == "no_weak_pair", item[0])):
        count = 0
        for gap, a, b, first, second in sorted(options):
            if a in used or b in used:
                continue
            examples.append({"comparison": key[0], "pair_kind": key[1], "alternative_change": key[2],
                             "gap_seconds": gap, "units": [{k: row[k] for k in ("id", "start", "end")}
                                                          for row in (first, second)]})
            used.update((a, b))
            count += 1
            if len(examples) == 12:
                return examples
            if count == 3:
                break
    return examples


def compare_candidates(candidates: list[dict], evidence: dict) -> dict:
    pairs = evidence["pairs"]
    self_labels = evidence.get("evidence_source") == "wespeaker_acoustic_cores"
    decision = choose(candidates, pairs, evidence["weak_label_coverage"], self_labels=self_labels)
    if not self_labels and evidence["track_status"] != "available":
        decision["reasons"].insert(0, "community_1_ordinary_activity_missing_or_empty")
    baseline = candidates[0]
    default_partition = partition(baseline["assignments"])
    for candidate in candidates:
        candidate["same_partition_as_default"] = partition(candidate["assignments"]) == default_partition
    alternatives = sorted(
        (i for i, candidate in enumerate(candidates) if not candidate["same_partition_as_default"]),
        key=lambda i: abs(candidates[i]["parameters"]["ahc_threshold"] - baseline["parameters"]["ahc_threshold"]),
    )
    if not alternatives:
        decision["reasons"].append("all_vbx_partitions_match_default")
    compare = decision["recommended_index"] or decision["best_scored_alternative_index"]
    if compare not in alternatives:
        compare = alternatives[0] if alternatives else None
    examples = listening_examples(baseline["assignments"], candidates[compare]["assignments"], pairs) if compare else []
    return {"decision": decision, "listen_against_index": compare, "listen": examples}


def score_threshold(clustering, embedded, parameters, criterion, pairs, hint=None) -> dict:
    clustering.instantiate({"ahc_criterion": criterion, **parameters})
    rows = cluster_dialogue_embeddings(clustering, *embedded)
    return summarize(parameters, rows, pairs, hint)


def run_experiment(request: dict, hint: tuple[int, int] | None, community_track: Path | None,
                   *, self_labels: bool = False) -> dict:
    validate_request(request)
    preflight = run_request({**request, "preflight": True})
    if preflight["status"] != "completed":
        raise RuntimeError(preflight["reason"])

    import toml
    import torch
    import torchaudio

    audio = Path(request["audio_path"])
    audio_hash = file_sha256(audio)
    waveform, rate = torchaudio.load(str(audio))
    if waveform.ndim != 2 or not waveform.shape[1] or not torch.isfinite(waveform).all():
        raise ValueError("Invalid input audio")
    units = request["dialogue_units"]
    if not units:
        raise ValueError("No final dialogue units in input")
    duration = waveform.shape[-1] / rate
    spans = ordinary_activity(community_track, audio, audio_hash, duration) if community_track else []
    baseline = clustering_parameters(request)
    config = toml.load(str(Path(request["model_path"]) / "config.toml"))["clustering"]["args"]
    if config["ahc_criterion"] != "distance":
        raise ValueError("This sweep requires DiariZen AHC distance thresholds")
    embedding, clustering = _load_diarizen(request)
    print(f"Embedding {len(units)} final dialogue units once", file=sys.stderr, flush=True)
    embedded = embed_dialogue_units(embedding, waveform, rate, units)
    del waveform, embedding

    if self_labels and not spans:
        pairs, evidence, thresholds = self_label_evidence(embedded, baseline["ahc_threshold"])
    else:
        pairs, evidence = weak_evidence(embedded[0], spans)
        thresholds = sweep_thresholds(baseline["ahc_threshold"])
    evidence.update(track=str(community_track) if community_track else None,
                    track_sha256=file_sha256(community_track) if community_track else None,
                    track_status="available" if spans else "empty" if community_track else "missing",
                    pairs=pairs)
    candidates = []
    for index, threshold in enumerate(thresholds):
        params = {**baseline, "ahc_threshold": threshold}
        print(f"Running VBx at AHC {threshold:g}", file=sys.stderr, flush=True)
        if index:
            candidate = score_threshold(clustering, embedded, params, config["ahc_criterion"], pairs, hint)
        else:
            rows = cluster_dialogue_embeddings(clustering, *embedded)
            candidate = summarize(params, rows, pairs, hint)
        candidates.append(candidate)

    return {"protocol_version": "1.0", "audio": str(audio), "audio_sha256": audio_hash,
            "audio_duration_seconds": duration, "units": len(units), "embedded_units": len(embedded[1]),
            "device": request.get("device", "cpu"), "model_path": request["model_path"],
            "embedding_path": request["embedding_path"], "model_revision": preflight["model_revision"],
            "speaker_count_hint": hint, "weak_evidence": evidence, "candidates": candidates,
            **compare_candidates(candidates, evidence),
            "scoring": {"min_activity_coverage": MIN_ACTIVITY_COVERAGE, "nearby_seconds": NEARBY_SECONDS,
                        "min_weak_coverage": MIN_WEAK_COVERAGE, "min_pair_coverage": MIN_PAIR_COVERAGE,
                        "min_pairs_per_primary_metric": MIN_PAIRS, "min_groups_per_primary_metric": MIN_GROUPS,
                        "min_weak_gain": MIN_GAIN, "max_component_regression": MAX_COMPONENT_REGRESSION,
                        "max_count_penalty": MAX_COUNT_PENALTY,
                        "self_label_policy": SELF_LABEL_POLICY if self_labels else None}}


def markdown_report(report: dict) -> str:
    def percent(value):
        return "—" if value is None else f"{value:.1%}"

    def timestamp(seconds):
        minutes, remainder = divmod(seconds, 60)
        return f"{int(minutes):02d}:{remainder:06.3f}"

    evidence, decision = report["weak_evidence"], report["decision"]
    candidates = report["candidates"]
    recommended = candidates[decision["recommended_index"]]["parameters"]
    self_labels = decision["evidence_source"] == "wespeaker_acoustic_cores"
    evidence_label = "WeSpeaker 自生成的声学核心" if self_labels else "Community-1 普通活动轨"
    balance = ("自标签正例按声学核心等权，负例在声学分离的核心组合间等权。"
               if self_labels else "同人对按 Community-1 ID 等权，异人对按无序 ID 对等权。段间隔超过 30 秒的异人对只供诊断。")
    hint = report["speaker_count_hint"]
    hint_text = ("%d–%d" % tuple(hint)) if hint else "未提供"
    lines = [
        "# 单部电影说话人聚类选参",
        "",
        f"- 对白音轨 `{report['audio']}`",
        f"- 源片段 {report['units']} 段，其中 {report['embedded_units']} 段提取到声纹。",
        f"- 人数软先验 {hint_text}。",
        f"- 推荐参数 `{json.dumps(recommended)}`。",
        f"- 决策依据 `{', '.join(decision['reasons'])}`。",
        f"- Community-1 普通活动轨状态 `{evidence['track_status']}`。"
        f"本次使用 {evidence_label}，弱标签覆盖 {evidence['labelled_units']}/{report['units']} 段。",
        "",
        "错拆与错并衡量弱标签一致性。真实 DER 需要人工参考轨。",
        balance,
        "",
        "| 用途 | AHC | Fa | Fb | VBx 人数 | 分组同基线 | 错拆 | 错并（全部／近邻／远距） | 弱标签覆盖 | 有效对覆盖（拆／近邻并） | 未分配 |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for index, candidate in enumerate(candidates):
        purpose = "基线" if index == 0 else "候选"
        if index == decision["recommended_index"]:
            purpose += "・推荐"
        params = candidate["parameters"]
        metrics = candidate["pair_metrics"]
        split = percent(metrics["split"]["macro_error"])
        merges = " / ".join(percent(metrics[kind]["macro_error"]) for kind in ("merge_all", "merge_nearby", "merge_distant"))
        same = "是" if candidate["same_partition_as_default"] else "否"
        pair_coverage = " / ".join(percent(metrics[kind]["macro_coverage"]) for kind in PRIMARY)
        lines.append(f"| {purpose} | {params['ahc_threshold']:g} | {params['Fa']:g} | {params['Fb']:g} | "
                     f"{candidate['speakers']} | {same} | {split} | {merges} | {percent(evidence['weak_label_coverage'])} | "
                     f"{pair_coverage} | {percent(candidate['unassigned_fraction'])} |")
    compare = report["listen_against_index"]
    if report["listen"]:
        threshold = candidates[compare]["parameters"]["ahc_threshold"]
        lines.extend(["", f"## 与 AHC {threshold:g} 的分歧试听", ""])
        changes = {"split": "候选将两段拆开", "merged": "候选将两段合并"}
        evidence_names = {"weak_agreement_improves": "弱标签支持候选", "weak_agreement_regresses": "弱标签支持基线",
                          "no_weak_pair": "待人工判断"}
        for item in report["listen"]:
            clips = " / ".join(f"#{row['id']} {timestamp(row['start'])}–{timestamp(row['end'])}"
                               for row in item["units"])
            lines.append(f"- {clips}。{changes[item['alternative_change']]}，{evidence_names[item['comparison']]}。")
    elif "all_vbx_partitions_match_default" in decision["reasons"]:
        lines.extend(["", "各候选对片段的分组与基线完全一致，本轮没有阈值分歧时间戳。"])
    lines.extend(["", "伪标签选参思路参考 Dissen、Harpaz 与 Keshet（2026），本实验沿用 StageTTS 的模型和 VBx。",
                  "[论文](https://doi.org/10.1109/TASLPRO.2026.3686940)", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dialogue", type=Path, required=True)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--embedding-path", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--speakers", type=speaker_range)
    parser.add_argument("--community-track", type=Path)
    parser.add_argument("--self-labels", action="store_true", help="Use acoustic pseudo-labels if no Community-1 track is available")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.output_dir.exists():
        parser.error("--output-dir must be new")
    source = json.loads(args.dialogue.read_text(encoding="utf-8"))
    if "dialogue_units" in source:
        request = {**source, "preflight": False}
    elif "segments" in source:
        request = {"protocol_version": "1.0", "dialogue_units": dialogue_units(source["segments"])}
    else:
        parser.error("--dialogue requires a saved script with segments or a DiariZen request with dialogue_units")

    paths = {"audio_path": args.audio, "model_path": args.model_path or os.getenv("DIARIZEN_MODEL_PATH"),
             "embedding_path": args.embedding_path or os.getenv("DIARIZEN_EMBEDDING_PATH")}
    for key, override in paths.items():
        value = override or request.get(key)
        if not value:
            parser.error(f"{key} is required")
        request[key] = str(Path(value).resolve())
    if args.device:
        request["device"] = args.device
    try:
        report = run_experiment(request, args.speakers, args.community_track.resolve() if args.community_track else None,
                                self_labels=args.self_labels)
        report["dialogue_source"] = str(args.dialogue.resolve())
        report["dialogue_source_sha256"] = file_sha256(args.dialogue)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        (args.output_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        (args.output_dir / "report.md").write_text(markdown_report(report), encoding="utf-8")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"{type(exc).__name__}: {exc}\n")
    print(args.output_dir.resolve() / "report.md")


if __name__ == "__main__":
    main()
