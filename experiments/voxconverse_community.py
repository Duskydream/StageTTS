"""Generate ordinary Community-1 activity offline with the existing diarization worker."""
from __future__ import annotations

import argparse
import functools
from pathlib import Path

from diarization_worker import _load_pipeline, run_request
from voxconverse import file_sha256, index_files, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--package-version", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    audio_paths = index_files(args.audio, ".wav")
    if not audio_paths:
        parser.error("No WAV recordings found")
    loader = functools.lru_cache(maxsize=1)(_load_pipeline)
    for uri, audio in audio_paths.items():
        result = run_request({"protocol_version": "1.0", "backend": "community-1", "source_id": uri,
                              "audio_source": "raw", "audio_path": str(audio.resolve()),
                              "model_path": str(args.model.resolve()), "device": args.device,
                              "expected_package_version": args.package_version}, pipeline_loader=loader)
        result["source_audio_sha256"] = file_sha256(audio)
        write_json(args.output / f"{uri}.json", result)
        print(uri, result["status"], result.get("reason") or "", flush=True)


if __name__ == "__main__":
    main()
