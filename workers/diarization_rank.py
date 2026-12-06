"""Fixed-pool recording-level ranking shared by the DiariZen selector."""

import hashlib
from statistics import mean

MODEL_FILES = ("config.toml", "pytorch_model.bin", "plda/plda.npz", "plda/xvec_transform.npz")


def profile_assets(model, embedding):
    def digest(path):
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(block)
        return hasher.hexdigest()

    return {**{name: digest(model / name) for name in MODEL_FILES}, "embedding": digest(embedding)}


def leave_one_out_deltas(deltas: dict[str, float]) -> dict[str, float]:
    if len(deltas) < 2:
        return dict(deltas)
    return {uri: mean(delta for other, delta in deltas.items() if other != uri) for uri in deltas}
