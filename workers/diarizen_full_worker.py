"""Isolated complete official DiariZen inference; no external dialogue cuts."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workers.diarization_rank import MODEL_FILES, profile_assets
from workers.diarizen_worker import scope_activity, source_activity
from workers.speaker_pipeline import DIARIZEN_MODEL, DIARIZEN_REVISION


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def apply_profile(config, path, assets):
    path = Path(path)
    if not path.is_absolute() or not path.is_file():
        raise ValueError("Selection profile requires an existing absolute path")
    profile = json.loads(path.read_text())
    if profile.get("version") != 1 or profile.get("method") != "leave_one_out" or profile.get("asset_sha256") != assets:
        raise ValueError("Selection profile protocol or DiariZen assets differ")
    step, median, ahc, fa, fb = profile["parameters"]
    if type(step) not in (int, float) or not 0 < step <= 1 or type(median) is not bool:
        raise ValueError("Invalid segmentation parameters in selection profile")
    clustering = {"ahc_threshold": ahc, "Fa": fa, "Fb": fb}
    if any(type(v) not in (int, float) or not 0 < v <= (15 if k == "Fb" else 1) for k, v in clustering.items()):
        raise ValueError("Invalid clustering parameters in selection profile")
    config["inference"]["args"].update(segmentation_step=step, apply_median_filtering=median)
    config["clustering"]["args"].update(clustering)
    return {
        "method": "leave_one_out",
        "profile_sha256": sha(path),
        "dataset": profile.get("dataset"),
        "frozen_choice_sha256": profile.get("frozen_choice_sha256"),
        "selected_parameters": profile["parameters"],
    }


def run_request(request, *, loader=None):
    start = time.perf_counter()
    result = {
        "protocol_version": "1.0",
        "backend": "diarizen-full",
        "status": "error",
        "model": DIARIZEN_MODEL,
        "expected_model_revision": DIARIZEN_REVISION,
        "diarization_spans": [],
        "raw_diarization_spans": [],
        "exclusive_spans": [],
    }
    try:
        if request.get("protocol_version") != "1.0" or request.get("device", "cpu") not in ("cpu", "cuda"):
            raise ValueError("Invalid full DiariZen request")
        model, embedding = Path(request["model_path"]), Path(request["embedding_path"])
        assets = [model / n for n in MODEL_FILES]
        if not model.is_absolute() or not embedding.is_absolute() or not all(p.is_file() for p in [*assets, embedding]):
            raise ValueError("Full DiariZen requires local segmentation checkpoint, PLDA, config and WeSpeaker assets")
        import toml

        config = toml.load(model / "config.toml")
        batch_size = request.get("batch_size")
        if batch_size is not None:
            if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
                raise ValueError("batch_size must be a positive integer")
            config.setdefault("inference", {}).setdefault("args", {})["batch_size"] = batch_size
        overrides = request.get("clustering_parameters", {})
        if not isinstance(overrides, dict) or not overrides.keys() <= {"ahc_threshold", "Fa", "Fb"}:
            raise ValueError("Invalid clustering overrides")
        if any(type(v) not in (int, float) or not 0 < v <= (15 if k == "Fb" else 1) for k, v in overrides.items()):
            raise ValueError("Invalid clustering override values")
        digests = profile_assets(model, embedding)
        profile = request.get("selection_profile")
        optimization = apply_profile(config, profile, digests) if profile else None
        config["clustering"]["args"].update(overrides)
        result.update(
            parameters=config,
            asset_sha256={
                str(p): digests[n] for p, n in zip([*assets, embedding], (*MODEL_FILES, "embedding"), strict=True)
            },
            clustering_input="official_local_speaker_embeddings",
            optimization=optimization,
        )
        result["model_revision"] = "sha256:" + result["asset_sha256"][str(model / "pytorch_model.bin")]
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        if loader is None:
            if request.get("device", "cpu") == "cpu":
                # The upstream constructor otherwise selects CUDA automatically.
                os.environ["CUDA_VISIBLE_DEVICES"] = ""
            from diarizen.pipelines.inference import DiariZenPipeline

            loader = DiariZenPipeline
        if request.get("preflight"):
            return {**result, "status": "completed", "reason": None}
        audio = Path(request["audio_path"])
        if not audio.is_absolute() or not audio.is_file():
            raise ValueError("Source audio must be an existing absolute local file")
        import soundfile as sf
        import torch

        if request.get("device") == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        info = sf.info(audio)
        duration = info.frames / info.samplerate
        with tempfile.TemporaryDirectory(prefix="stagetts_full_") as directory:
            canonical = Path(directory) / "pytorch_model.bin"
            try:
                canonical.symlink_to(embedding)
            except OSError:
                shutil.copy2(embedding, canonical)
            parsed = (
                {k: copy.deepcopy(config[k]) for k in ("inference", "clustering")}
                if (overrides or profile or batch_size is not None)
                else None
            )
            pipeline = loader(diarizen_hub=model, embedding_model=str(canonical), config_parse=parsed)
            pipeline.to(torch.device(request.get("device", "cpu")))
            annotation = pipeline(str(audio), sess_name=audio.stem)
            raw = [
                {"start": float(t.start), "end": float(t.end), "speaker": str(s)}
                for t, _, s in annotation.itertracks(yield_label=True)
            ]
        digest = sha(audio)
        activity = source_activity(raw, duration)
        scope = hashlib.sha256((digest + json.dumps(config, sort_keys=True)).encode()).hexdigest()[:12]
        spans, grouping = scope_activity(activity, scope)
        result.update(
            status="completed",
            reason=None,
            raw_diarization_spans=raw,
            diarization_spans=spans,
            source_audio_sha256=digest,
            duration_seconds=duration,
            grouping=grouping,
            review_reasons=[] if spans else ["no_speaker_activity_returned"],
        )
    except Exception as exc:
        result["reason"] = f"{type(exc).__name__}: {exc}"
    finally:
        result["elapsed_seconds"] = time.perf_counter() - start
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import contextlib

    with contextlib.redirect_stdout(sys.stderr):
        result = run_request(json.loads(args.request.read_text()))
    args.output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False))
