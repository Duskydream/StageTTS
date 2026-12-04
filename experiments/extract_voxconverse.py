"""Extract original WAV payloads from the diarizers-community VoxConverse mirror."""
import argparse
import hashlib
from pathlib import Path


def main():
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for shard in args.parquet:
        count = 0
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=1, columns=["audio"]):
            audio = batch.column(0)[0].as_py()
            name = Path(audio["path"]).name
            payload = audio["bytes"]
            if not name.endswith(".wav") or not (args.references / f"{Path(name).stem}.rttm").is_file():
                raise ValueError(f"Audio filename does not match official split: {name}")
            if payload[:4] != b"RIFF" or payload[8:12] != b"WAVE":
                raise ValueError(f"{name} is not a WAV payload")
            target = args.output / name
            if target.exists() and target.read_bytes() != payload:
                raise ValueError(f"Conflicting duplicate audio: {name}")
            if not target.exists():
                temporary = target.with_suffix(".tmp")
                temporary.write_bytes(payload)
                temporary.replace(target)
            count += 1
        with shard.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        print(f"{count}\t{digest}\t{shard.name}", flush=True)


if __name__ == "__main__":
    main()
