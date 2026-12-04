"""VoxConverse v0.3 batch inference and paired scoring using the StageTTS experiment APIs."""
from __future__ import annotations

import argparse
import collections
import csv
import importlib.metadata
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

from eval_diarization import evaluate_der
from select_speaker_clustering import (
    MAX_COMPONENT_REGRESSION,
    MIN_ACTIVITY_COVERAGE,
    MIN_GAIN,
    MIN_GROUPS,
    MIN_PAIR_COVERAGE,
    MIN_PAIRS,
    MIN_WEAK_COVERAGE,
    NEARBY_SECONDS,
    SELF_LABEL_POLICY,
    assigned,
    choose,
    file_sha256,
    ordinary_activity,
    partition,
    score_threshold,
    self_label_evidence,
    summarize,
    sweep_thresholds,
    weak_evidence,
)

from workers.diarizen_worker import (
    CLUSTERING_ASSETS,
    _load_diarizen,
    cluster_dialogue_embeddings,
    clustering_parameters,
    embed_dialogue_units,
    run_request,
)
from workers.speaker_pipeline import validate_spans

CONFIG = Path(__file__).with_suffix(".json")
POLICIES = {"with_overlap": False, "without_overlap": True}
ERRORS = {"missed": "missed detection", "false_alarm": "false alarm", "confusion": "confusion"}
MAIN = ("fixed_vbx", "automl_vbx", "fixed_ahc", "nme_sc")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def index_files(root, suffix):
    paths = {}
    for path in sorted(root.rglob(f"*{suffix}")):
        if path.stem in paths:
            raise ValueError(f"Duplicate recording ID {path.stem}: {paths[path.stem]}, {path}")
        paths[path.stem] = path
    return paths


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def method_spans(rows):
    labels = assigned(rows)
    spans = []
    for row in rows:
        speaker = labels.get(row["id"])
        if speaker is None:
            continue
        if spans and spans[-1]["speaker"] == speaker and row["start"] == spans[-1]["end"]:
            spans[-1]["end"] = row["end"]
        else:
            spans.append({"start": row["start"], "end": row["end"], "speaker": speaker})
    return spans


def selection_policy():
    return {"min_activity_coverage": MIN_ACTIVITY_COVERAGE, "nearby_seconds": NEARBY_SECONDS,
            "min_weak_coverage": MIN_WEAK_COVERAGE, "min_pair_coverage": MIN_PAIR_COVERAGE,
            "min_pairs": MIN_PAIRS, "min_groups": MIN_GROUPS, "min_gain": MIN_GAIN,
            "max_component_regression": MAX_COMPONENT_REGRESSION, "self_labels": SELF_LABEL_POLICY}


def select_recording(clustering, embedded, fixed, parameters, community_spans=None):
    baseline = parameters["ahc_threshold"]
    if community_spans:
        pairs, evidence = weak_evidence(embedded[0], community_spans)
        thresholds = sweep_thresholds(baseline)
    else:
        pairs, evidence, thresholds = self_label_evidence(embedded, baseline)
    candidates = [summarize(parameters, fixed, pairs, None)]
    if embedded[1]:
        for threshold in thresholds[1:]:
            candidate = score_threshold(clustering, embedded, {**parameters, "ahc_threshold": threshold}, "distance", pairs)
            candidates.append(candidate)
    decision = choose(candidates, pairs, evidence["weak_label_coverage"], self_labels=not community_spans)
    selected = candidates[decision["recommended_index"]]
    chosen = selected["parameters"]["ahc_threshold"]
    changed = partition(fixed) != partition(selected["assignments"])
    decision.update(recommended_ahc_threshold=chosen, switched_threshold=chosen != baseline,
                    changed_partition=changed, weak_label_coverage=evidence["weak_label_coverage"],
                    supported_core_count=evidence.get("supported_core_count"),
                    candidates=[{key: value for key, value in c.items() if key != "assignments"} for c in candidates])
    if not embedded[1]:
        decision["reasons"].insert(0, "no_valid_wespeaker_embeddings")
    elif not any(partition(run["assignments"]) != partition(fixed) for run in candidates[1:]):
        decision["reasons"].append("all_vbx_partitions_match_default")
    return selected["assignments"], decision


def infer_record(audio, args, config, embedding, clustering, vad, timestamps, spectral):
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    from scipy.cluster.hierarchy import fcluster, linkage

    start = time.perf_counter()
    samples, rate = sf.read(audio, dtype="float32", always_2d=True)
    if samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError("Empty or nonfinite audio")
    duration = len(samples) / rate
    waveform = torch.from_numpy(samples.T.copy())
    vad_audio = waveform.mean(dim=0)
    if rate != 16000:
        vad_audio = torchaudio.functional.resample(vad_audio, rate, 16000)
    stamps = timestamps(vad_audio, vad, sampling_rate=16000, **config["vad"])
    units = [{"id": index, "start": stamp["start"] / 16000, "end": min(stamp["end"] / 16000, duration)}
             for index, stamp in enumerate(stamps)]
    vad_seconds = time.perf_counter() - start
    start = time.perf_counter()
    embedded = embed_dialogue_units(embedding, waveform, rate, units)
    rows, valid, vectors = embedded
    if args.device == "cuda":
        torch.cuda.synchronize()
    embed_seconds = time.perf_counter() - start
    digest = file_sha256(audio)
    if vectors is not None:
        cache_file = args.output / "embeddings" / (audio.stem + ".npz")
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_file, embeddings=vectors, valid=valid, audio_sha256=digest,
                            starts=[row["start"] for row in rows], ends=[row["end"] for row in rows])

    parameters = clustering_parameters({})
    start = time.perf_counter()
    clustering.instantiate({"ahc_criterion": "distance", **parameters})
    fixed = cluster_dialogue_embeddings(clustering, *embedded)
    times = {"vad": vad_seconds, "wespeaker": embed_seconds, "fixed_vbx": time.perf_counter() - start}
    start = time.perf_counter()
    teacher = args.community_tracks / f"{audio.stem}.json" if args.community_tracks else None
    community_spans = None
    teacher_note = "community_1_ordinary_activity_missing"
    if teacher and teacher.is_file():
        try:
            teacher_result = json.loads(teacher.read_text(encoding="utf-8"))
            if teacher_result.get("source_id") != audio.stem:
                raise ValueError("Community-1 result has a different recording ID")
            ordinary = ordinary_activity(teacher, audio, digest, duration)
            if any(span["end"] > duration + 0.05 for span in ordinary):
                raise ValueError("Community-1 activity exceeds audio duration by more than 50 ms")
            community_spans = [{**span, "end": min(span["end"], duration)}
                               for span in ordinary if span["start"] < duration]
            teacher_note = "community_1_ordinary_activity_available" if community_spans else "community_1_ordinary_activity_empty"
            times["community_1"] = teacher_result.get("elapsed_seconds")
        except (KeyError, OSError, ValueError) as exc:
            teacher_note = f"community_1_track_invalid: {exc}"
    selected, decision = select_recording(clustering, embedded, fixed, parameters, community_spans)
    decision["teacher_status"] = teacher_note
    times["selection_extra_excluding_teacher"] = time.perf_counter() - start

    methods = {"fixed_vbx": method_spans(fixed), "automl_vbx": method_spans(selected)}
    method_errors = {}
    for name in ("fixed_ahc", "nme_sc"):
        started = time.perf_counter()
        try:
            labels = [0] * len(valid)
            if len(valid) > 1:
                matrix = vectors[:, 0, :]
                if name == "fixed_ahc":
                    normalized = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
                    tree = linkage(normalized, method="centroid", metric="euclidean")
                    labels = fcluster(tree, parameters["ahc_threshold"], criterion="distance") - 1
                else:
                    features = torch.tensor(matrix, dtype=torch.float32)
                    if np.all(matrix == matrix[0]):
                        labels = [0] * len(valid)
                    else:
                        labels = spectral.SpeakerClustering(cuda=False).forward_unit_infer(
                            spectral.getCosAffinityMatrix(features), **config["nme_sc"]).tolist()
            labelled = [row.copy() for row in rows]
            for index, label in zip(valid, labels, strict=True):
                labelled[index]["speaker"] = str(int(label))
            methods[name] = method_spans(labelled)
        except (RuntimeError, ValueError, IndexError) as exc:
            method_errors[name] = f"{type(exc).__name__}: {exc}"
        times[name] = time.perf_counter() - started
    if community_spans is not None:
        methods["community_1"] = community_spans
    return {"id": audio.stem, "duration_seconds": duration, "audio_sha256": digest, "units": len(units),
            "embedded_units": len(valid), "methods": methods, "method_errors": method_errors,
            "seconds": times, "selection": decision}


def infer(args):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import toml
    import torch

    torch.set_num_threads(1)
    config = json.loads(CONFIG.read_text())
    model = args.model.resolve()
    request = {"protocol_version": "1.0", "model_path": str(model),
               "embedding_path": str(args.embedding.resolve()), "device": args.device, "preflight": True}
    preflight = run_request(request)
    if preflight["status"] != "completed":
        raise RuntimeError(preflight["reason"])
    parameters = clustering_parameters({})
    if toml.load(model / "config.toml")["clustering"]["args"]["ahc_criterion"] != "distance":
        raise ValueError("Benchmark requires VBx with AHC distance")
    frozen = {**config, "default_vbx": parameters,
              "base_thresholds": sweep_thresholds(parameters["ahc_threshold"]), "selection": selection_policy(),
              "model_revision": preflight["model_revision"], "device": args.device,
              "teacher": str(args.community_tracks) if args.community_tracks else None,
              "sha256": {p.name: file_sha256(p) for p in [
                  Path(__file__), Path(__file__).with_name("select_speaker_clustering.py"),
                  Path(__file__).with_name("eval_diarization.py"),
                  Path(__file__).resolve().parents[1] / "workers/diarizen_worker.py",
                  args.embedding, args.vad_model, args.silero_utils, args.spectral_source,
                  *(model / file for file in CLUSTERING_ASSETS)]},
              "packages": {name: importlib.metadata.version(name) for name in
                           ("torch", "torchaudio", "numpy", "scipy", "soundfile", "pyannote.metrics")}}
    audio_paths = index_files(args.audio, ".wav")
    if not audio_paths:
        raise ValueError(f"No WAV files in {args.audio}")
    audio_paths = list(audio_paths.values())[:args.limit]
    frozen.update(audio_root=str(args.audio.resolve()), split=args.split, limit=args.limit,
                  planned_recordings=[audio.stem for audio in audio_paths])
    lock = args.output / "frozen.json"
    if lock.exists() and json.loads(lock.read_text()) != frozen:
        raise ValueError("Output directory already contains a different frozen configuration")
    write_json(lock, frozen)
    initialized = time.perf_counter()
    embedding, clustering = _load_diarizen(request)
    vad = torch.jit.load(str(args.vad_model), map_location="cpu").eval()
    timestamps = load_source("silero_benchmark_utils", args.silero_utils).get_speech_timestamps
    spectral = load_source("nemo_benchmark_clustering", args.spectral_source)
    print(f"Loaded models in {time.perf_counter() - initialized:.3f} s", flush=True)
    with torch.inference_mode():
        for index, audio in enumerate(audio_paths, start=1):
            output = args.output / "prediction" / f"{audio.stem}.json"
            if output.exists():
                continue
            print(f"[{index}/{len(audio_paths)}] {audio.stem}", flush=True)
            try:
                result = infer_record(audio, args, config, embedding, clustering, vad, timestamps, spectral)
            except Exception as exc:
                result = {"id": audio.stem, "error": f"{type(exc).__name__}: {exc}"}
                print(result["error"], file=sys.stderr, flush=True)
            write_json(output, result)
    write_json(args.output / "inference_complete.json", {"recordings": len(audio_paths)})


def retune(args):
    """Apply the frozen selection rule to a previous run's verified embedding cache."""
    import numpy as np
    import toml

    previous, output = args.previous_run, args.output
    manifest = previous / "frozen.json"
    frozen = json.loads(manifest.read_text())
    parameters = clustering_parameters({})
    if frozen["default_vbx"] != parameters:
        raise ValueError("Previous run used different default VBx parameters")
    assets = [args.embedding, *(args.model / name for name in CLUSTERING_ASSETS)]
    if any(file_sha256(path) != frozen["sha256"].get(path.name) for path in assets):
        raise ValueError("Model assets differ from the embedding cache manifest")
    if toml.load(args.model / "config.toml")["clustering"]["args"]["ahc_criterion"] != "distance":
        raise ValueError("Benchmark requires VBx with AHC distance")
    if output.exists():
        raise ValueError("Retuning requires a new output directory")
    request = {"protocol_version": "1.0", "model_path": str(args.model.resolve()),
               "embedding_path": str(args.embedding.resolve()), "device": "cpu", "preflight": True}
    preflight = run_request(request)
    if preflight["status"] != "completed":
        raise RuntimeError(preflight["reason"])
    _, clustering = _load_diarizen(request)
    previous_hashes = frozen["sha256"]
    write_json(output / "frozen.json", {**frozen, "selection": selection_policy(),
               "base_thresholds": sweep_thresholds(parameters["ahc_threshold"]),
               "device": "cpu", "teacher": None, "input_frozen_sha256": file_sha256(manifest),
               "sha256": {**previous_hashes, **{path.name: file_sha256(path) for path in (
                   Path(__file__), Path(__file__).with_name("select_speaker_clustering.py"),
               )}}})

    def canonical_track(spans):
        mapping = {}
        return [(row["start"], row["end"], mapping.setdefault(row["speaker"], len(mapping))) for row in spans]

    for uri in frozen["planned_recordings"]:
        record = json.loads((previous / "prediction" / f"{uri}.json").read_text())
        cache = previous / "embeddings" / f"{uri}.npz"
        if not record["embedded_units"]:
            record["selection"]["reasons"] = ["no_valid_wespeaker_embeddings"]
            write_json(output / "prediction" / f"{uri}.json", record)
            continue
        with np.load(cache, allow_pickle=False) as data:
            if data["audio_sha256"].item() != record["audio_sha256"]:
                raise ValueError(f"Audio digest mismatch for {uri}")
            vectors, valid = data["embeddings"], data["valid"].tolist()
            starts, ends = data["starts"].tolist(), data["ends"].tolist()
        if (record["id"] != uri or len(set(valid)) != len(valid) or
                not all(0 <= index < len(starts) for index in valid) or
                not len(starts) == len(ends) == record["units"] or
                not len(valid) == len(vectors) == record["embedded_units"]):
            raise ValueError(f"Invalid cached embedding index for {uri}")
        rows = [{"id": n, "start": start, "end": end, "speaker": "UNKNOWN", "reason": None}
                for n, (start, end) in enumerate(zip(starts, ends, strict=True))]
        embedded = rows, valid, vectors
        clustering.instantiate({"ahc_criterion": "distance", **parameters})
        fixed = cluster_dialogue_embeddings(clustering, *embedded)
        if canonical_track(method_spans(fixed)) != canonical_track(record["methods"]["fixed_vbx"]):
            raise ValueError(f"Recomputed baseline does not match frozen VBx for {uri}")
        start = time.perf_counter()
        chosen, selection = select_recording(clustering, embedded, fixed, parameters)
        record["methods"]["automl_vbx"] = method_spans(chosen)
        record["selection"] = selection
        record["seconds"]["selection_extra_excluding_teacher"] = time.perf_counter() - start
        write_json(output / "prediction" / f"{uri}.json", record)
    write_json(output / "inference_complete.json", {"recordings": len(frozen["planned_recordings"])})


def read_track(path, uri):
    spans = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 10 or fields[:3] != ["SPEAKER", uri, "1"]:
            raise ValueError(f"Unexpected RTTM record or ID in {path.name}")
        start, length = map(float, fields[3:5])
        spans.append({"start": start, "end": start + length, "speaker": fields[7]})
    return validate_spans(spans)


def score_track(name, spans, uri, duration, gold, output, collar):
    path = output / "rttm" / name / f"{uri}.rttm"
    path.parent.mkdir(parents=True, exist_ok=True)
    spans = validate_spans(spans, duration)
    if any(s["end"] > duration + 1e-9 for s in spans):
        raise ValueError(f"{name} activity exceeds audio duration")
    path.write_text("".join(f"SPEAKER {uri} 1 {s['start']:.9f} {s['end'] - s['start']:.9f} "
                            f"<NA> <NA> {s['speaker']} <NA> <NA>\n" for s in spans))
    track = read_track(path, uri)
    if len(track) != len(spans):
        raise ValueError("RTTM round trip changed number of tracks")
    for original, restored in zip(spans, track, strict=True):
        if original["speaker"] != restored["speaker"] or any(
            abs(original[key] - restored[key]) > 2e-9 for key in ("start", "end")
        ):
            raise ValueError("RTTM round trip changed speaker or boundaries")
    result = {"status": "completed", "diarization_spans": track}
    uem = output / "uem" / f"{uri}.uem"
    uem.parent.mkdir(exist_ok=True)
    uem.write_text(f"{uri} 1 0.000000000 {duration:.9f}\n")
    metrics = {}
    for policy, skip in POLICIES.items():
        metric = evaluate_der(result, gold, uri=uri, collar=collar, skip_overlap=skip,
                              uem=uem, include_jer=True)
        if metric["status"] != "evaluated":
            raise ValueError(f"{name} {policy}: {metric['reason']}")
        metrics[policy] = metric
    return metrics


def totals(records, method, policy):
    scores = [record["scores"][method][policy] for record in records]
    ref = sum(score["details"]["total"] for score in scores)
    errors = {key: 100 * sum(score["details"][name] for score in scores) / ref
              for key, name in ERRORS.items()}
    jer = 100 * sum(score["jer_details"]["speaker error"] for score in scores) / sum(
        score["jer_details"]["speaker count"] for score in scores)
    count_deltas = [score["predicted_speakers"] - score["reference_speakers"] for score in scores]
    time_key = "selection_extra_excluding_teacher" if method == "automl_vbx" else method
    times = [record["seconds"].get(time_key) for record in records]
    return {"recordings": len(records), "reference_speaker_seconds": ref, "der_pct": sum(errors.values()),
            **{f"{key}_pct": value for key, value in errors.items()}, "jer_pct": jer,
            "speaker_count_mae": sum(map(abs, count_deltas)) / len(scores),
            "speaker_count_bias": sum(count_deltas) / len(scores),
            "speaker_count_exact_fraction": count_deltas.count(0) / len(scores),
            "method_seconds": sum(times) if all(value is not None for value in times) else None}


def paired(records, policy, config):
    import numpy as np

    delta_seconds, ref_seconds, deltas = [], [], []
    for record in records:
        fixed, auto = (record["scores"][name][policy] for name in MAIN[:2])
        ref = fixed["details"]["total"]
        if not math.isclose(ref, auto["details"]["total"], abs_tol=1e-7):
            raise ValueError("Paired score denominator mismatch")
        delta = auto["der"] - fixed["der"]
        delta_seconds.append(delta * ref)
        ref_seconds.append(ref)
        deltas.append({"id": record["id"], "delta_pp": 100 * delta})
    boot = config["bootstrap"]
    rng = np.random.default_rng(boot["seed"])
    sample = rng.integers(len(records), size=(boot["draws"], len(records)))
    bootstrap = 100 * np.asarray(delta_seconds)[sample].sum(axis=1) / np.asarray(ref_seconds)[sample].sum(axis=1)
    tolerance = 100 * config["equal_der_tolerance"]
    return {"delta_pp": 100 * sum(delta_seconds) / sum(ref_seconds),
            "wins": sum(row["delta_pp"] < -tolerance for row in deltas),
            "ties": sum(abs(row["delta_pp"]) <= tolerance for row in deltas),
            "losses": sum(row["delta_pp"] > tolerance for row in deltas),
            "ci95_pp": np.quantile(bootstrap, [0.025, 0.975]).tolist() if len(records) >= 2 else None,
            "worst_regressions": sorted((row for row in deltas if row["delta_pp"] > tolerance),
                                        key=lambda row: -row["delta_pp"])[:10]}


def score(args):
    config = json.loads((args.output / "frozen.json").read_text())
    references = index_files(args.references, ".rttm")
    if len(references) != config["expected_recordings"][config["split"]]:
        raise ValueError(f"Unexpected reference count for {config['split']}: {len(references)}")
    planned = set(config["planned_recordings"])
    unknown = sorted(planned - references.keys())
    records, exclusions = [], []
    for uri, gold in references.items():
        prediction = args.output / "prediction" / f"{uri}.json"
        if uri not in planned or not prediction.is_file():
            reason = "outside_predeclared_smoke_sample" if config["limit"] is not None and uri not in planned else (
                "audio_missing_from_inference_manifest" if uri not in planned else "prediction_missing")
            exclusions.append({"id": uri, "reason": reason})
            continue
        record = json.loads(prediction.read_text())
        try:
            if "error" in record or record["id"] != uri:
                raise ValueError(record.get("error", "Prediction ID mismatch"))
            duration = record["duration_seconds"]
            reference = read_track(gold, uri)
            if not reference:
                raise ValueError("Reference RTTM is empty")
            # The common audio UEM clips short annotation tails for scoring.
            overrun = max(0.0, max(span["end"] for span in reference) - duration)
            scores = {}
            method_errors = record["method_errors"].copy()
            for name, spans in record["methods"].items():
                try:
                    scores[name] = score_track(name, spans, uri, duration, gold, args.output, config["collar_seconds"])
                except ValueError as exc:
                    method_errors[name] = str(exc)
            if not all(name in scores for name in MAIN[:2]):
                raise ValueError(str(method_errors))
            records.append({key: value for key, value in record.items() if key != "methods"} |
                           {"scores": scores, "method_errors": method_errors,
                            "reference_tail_outside_uem_seconds": overrun})
        except (KeyError, OSError, ValueError) as exc:
            exclusions.append({"id": uri, "reason": str(exc)})
    write_json(args.output / "recordings.json", records)
    summary = {"split": config["split"], "scope": "full" if len(records) == len(references) else "subset",
               "expected": len(references), "scored": len(records), "exclusions": exclusions,
               "scoring_runner_sha256": file_sha256(Path(__file__)),
               "reference_tail_outside_uem_seconds": {
                   r["id"]: r["reference_tail_outside_uem_seconds"] for r in records
                   if r["reference_tail_outside_uem_seconds"] > 1e-8},
               "unmatched_audio_ids": unknown, "policies": POLICIES, "collar_seconds": config["collar_seconds"],
               "scoring_interval": "full audio [0, duration) per recording",
               "der_aggregation": "sum error speaker-seconds / sum reference speaker-seconds",
               "jer_aggregation": "sum Jaccard speaker errors / sum scored reference speakers",
               "teacher_role": "Community-1 ordinary activity when supplied; WeSpeaker acoustic pseudo-labels otherwise",
               "selection_evidence_sources": dict(collections.Counter(
                   row["selection"].get("evidence_source", "legacy") for row in records)),
               "selection": {"switched": sum(r["selection"]["switched_threshold"] for r in records),
                             "changed_partition": sum(r["selection"]["changed_partition"] for r in records),
                             "fallback_reasons": dict(collections.Counter(
                                 reason for r in records if not r["selection"]["switched_threshold"]
                                 for reason in r["selection"]["reasons"]))},
               "shared_preprocessing_seconds": {key: sum(r["seconds"][key] for r in records)
                                                for key in ("vad", "wespeaker")},
               "audio_seconds": sum(r["duration_seconds"] for r in records),
               "same_input": {}, "end_to_end": {}, "matched_common_methods": {}, "paired": {}}
    for policy in POLICIES:
        if records:
            summary["paired"][policy] = paired(records, policy, config)
        common = [record for record in records if all(name in record["scores"] for name in MAIN)]
        summary["matched_common_methods"][policy] = {name: totals(common, name, policy) for name in MAIN} if common else {}
        for group, names in [("same_input", MAIN), ("end_to_end", ("community_1",))]:
            summary[group][policy] = {}
            for name in names:
                scored = [record for record in records if name in record["scores"]]
                if scored:
                    summary[group][policy][name] = totals(scored, name, policy)
                    if name == "community_1":
                        summary[group][policy]["fixed_vbx_same_recordings"] = totals(scored, "fixed_vbx", policy)
                        summary[group][policy]["automl_vbx_same_recordings"] = totals(scored, "automl_vbx", policy)
    write_json(args.output / "summary.json", summary)
    flat = []
    for record in records:
        decision = record["selection"]
        for method, scores in record["scores"].items():
            for policy, metric in scores.items():
                flat.append({"id": record["id"], "method": method, "policy": policy,
                             "audio_seconds": record["duration_seconds"], "der_pct": 100 * metric["der"],
                             "reference_tail_outside_uem_seconds": record["reference_tail_outside_uem_seconds"],
                             "jer_pct": 100 * metric["jer_details"]["jaccard error rate"],
                             "reference_speaker_seconds": metric["details"]["total"],
                             **{f"{key}_seconds": metric["details"][component] for key, component in ERRORS.items()},
                             "reference_speakers": metric["reference_speakers"],
                             "predicted_speakers": metric["predicted_speakers"],
                             "selected_ahc_threshold": decision["recommended_ahc_threshold"],
                             "switched": decision["switched_threshold"], "selection_reasons": "|".join(decision["reasons"]),
                             **{f"{key}_seconds": value for key, value in record["seconds"].items()}})
    if flat:
        with (args.output / "recordings.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in flat for key in row)))
            writer.writeheader()
            writer.writerows(flat)
    print(f"{config['split']}: scored {len(records)}/{len(references)} recordings", flush=True)
    if not records:
        raise RuntimeError("No record passed paired scoring; see summary.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    inference = commands.add_parser("infer")
    for flag in ("audio", "output", "model", "embedding", "vad-model", "silero-utils", "spectral-source"):
        inference.add_argument(f"--{flag}", type=Path, required=True)
    inference.add_argument("--community-tracks", type=Path)
    inference.add_argument("--split", choices=("dev", "test"), required=True)
    inference.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    inference.add_argument("--limit", type=int)
    tuning = commands.add_parser("retune")
    for flag in ("previous-run", "output", "model", "embedding"):
        tuning.add_argument(f"--{flag}", type=Path, required=True)
    scoring = commands.add_parser("score")
    scoring.add_argument("--references", type=Path, required=True)
    scoring.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "infer":
        if args.limit is not None and (args.split == "test" or args.limit < 1):
            parser.error("--limit is for a positive dev smoke sample only")
        infer(args)
    elif args.action == "retune":
        retune(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
