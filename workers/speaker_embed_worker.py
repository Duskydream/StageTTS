"""CPU speaker verification with the bundled GPT-SoVITS ERes2NetV2 checkpoint.

Runs in the GPT-SoVITS runtime via subprocess (env isolation), reads a JSON
request of WAV spans and returns normalized embeddings. Never downloads models.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    request = json.loads(args.input.read_text(encoding="utf-8"))
    gsv_root = Path(request["gsv_root"])
    ckpt = gsv_root / "GPT_SoVITS" / "pretrained_models" / "sv" / "pretrained_eres2netv2w24s4ep4.ckpt"
    result: dict = {"status": "not_run", "embeddings": [], "error": None}
    if not ckpt.is_file():
        result["error"] = f"missing bundled speaker checkpoint: {ckpt}"
        args.output.write_text(json.dumps(result), encoding="utf-8")
        return 1
    os.chdir(gsv_root)
    sys.path[:0] = [
        str(gsv_root / "GPT_SoVITS"),
        str(gsv_root),
        str(gsv_root / "GPT_SoVITS" / "eres2net"),
    ]
    try:
        import torch
        import torchaudio

        torch.set_num_threads(int(request.get("threads", 4)))
        from sv import SV

        model = SV("cpu", False)
        embeddings = []
        for item in request.get("items", []):
            path = Path(item["wav"])
            entry = {"id": item["id"], "embedding": None, "error": None}
            try:
                wav, rate = torchaudio.load(str(path))
                if wav.shape[0] > 1:
                    wav = wav.mean(0, keepdim=True)
                if rate != 16000:
                    wav = torchaudio.functional.resample(wav, rate, 16000)
                start = float(item.get("start") or 0.0)
                end = item.get("end")
                first = int(start * 16000)
                last = wav.shape[-1] if end is None else int(float(end) * 16000)
                wav = wav[:, first:last]
                if wav.shape[-1] < 16000:
                    entry["error"] = "clip_shorter_than_1s"
                else:
                    emb = model.compute_embedding3(wav)
                    vec = torch.as_tensor(emb).flatten().float()
                    vec = vec / (vec.norm() + 1e-9)
                    entry["embedding"] = [round(float(v), 6) for v in vec.tolist()]
            except Exception as exc:  # noqa: BLE001 - per-item isolation
                entry["error"] = f"{type(exc).__name__}: {exc}"
            embeddings.append(entry)
        result = {"status": "ok", "embeddings": embeddings, "error": None, "model": "eres2netv2"}
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
    args.output.write_text(json.dumps(result), encoding="utf-8")
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
