"""Speaker verification & reference purity via the bundled ERes2NetV2 embedding model.

Outputs continuous confidence margins (never hard re-labels): low-margin segments
are flagged for human review, contaminated references are surfaced, and acoustically
identical characters are proposed as merge candidates.
"""
from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path

from backend import config
from backend.agent.tools import load_project_script, save_project_script
from backend.schemas import (
    ProjectScript,
    SpeakerVerifyReference,
    SpeakerVerifyResponse,
    SpeakerVerifySegment,
)

_MIN_VERIFY_SECONDS = 2.5
_MAX_SEGMENTS_PER_SPEAKER = 6
_SUSPICIOUS_MARGIN = 0.05
_MERGE_CANDIDATE_COS = 0.80
# Emotional references legitimately deviate from the neutral centroid.
_REF_MARGIN_BY_EMOTION = {"neutral": 0.06, "happy": 0.10, "angry": 0.10, "sad": 0.16, "whisper": 0.16}


def _resolve_python() -> str:
    python_cmd = (config.GPT_SOVITS_PYTHON or "").strip()
    if python_cmd and Path(python_cmd).is_file():
        return python_cmd
    raise ValueError("未配置 GPT_SOVITS_PYTHON，无法运行声纹校验（复用 GPT-SoVITS 运行时与声纹模型）")


def _cos(a: list[float], b: list[float]) -> float:
    return float(sum(x * y for x, y in zip(a, b)))


def _centroid(vectors: list[list[float]]) -> list[float]:
    n = len(vectors)
    mean = [sum(v[i] for v in vectors) / n for i in range(len(vectors[0]))]
    norm = math.sqrt(sum(x * x for x in mean)) + 1e-9
    return [x / norm for x in mean]


def _run_embeddings(items: list[dict]) -> dict[str, list[float]]:
    if not items:
        return {}
    if config.GPT_SOVITS_ROOT is None:
        raise ValueError("未配置 GPT_SOVITS_ROOT，无法定位捆绑声纹模型")
    worker = config.WORKERS_DIR / "speaker_embed_worker.py"
    with tempfile.TemporaryDirectory(prefix="stagetts_sv_") as temp:
        req = Path(temp) / "request.json"
        out = Path(temp) / "result.json"
        req.write_text(json.dumps({
            "gsv_root": str(config.GPT_SOVITS_ROOT),
            "items": items,
        }), encoding="utf-8")
        proc = subprocess.run(
            [_resolve_python(), "-u", str(worker), "--input", str(req), "--output", str(out)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600,
        )
        if proc.returncode != 0 or not out.is_file():
            raise RuntimeError(f"声纹校验子进程失败: {(proc.stderr or proc.stdout or '')[-400:]}")
        report = json.loads(out.read_text(encoding="utf-8"))
    if report.get("status") != "ok":
        raise RuntimeError(f"声纹模型不可用: {report.get('error')}")
    return {
        row["id"]: row["embedding"]
        for row in report.get("embeddings", [])
        if row.get("embedding")
    }


def verify_project_speakers(
    project_id: str,
    *,
    segment_ids: list[int] | None = None,
    mark_review: bool = True,
    embed_runner=None,
) -> SpeakerVerifyResponse:
    script = load_project_script(project_id)
    mark_review = mark_review and script.parse_backend != "whisperx_diarizen"
    response = SpeakerVerifyResponse(project_id=project_id, status="ok")
    vocals: Path | None = None
    if script.media.vocals_wav:
        try:
            candidate = config.resolve_media_path(script.media.vocals_wav)
            if candidate.is_file():
                vocals = candidate
        except ValueError:
            vocals = None
    speakers = [spk for spk in script.characters if spk != "UNKNOWN"]
    if vocals is None or len(speakers) < 1:
        response.status = "not_run"
        response.errors.append("缺少人声轨或角色，无法声纹校验")
        return response

    # 1. Build centroids from up to N clean mid-length segments per speaker.
    items: list[dict] = []
    centroid_keys: dict[str, list[str]] = {}
    for spk in speakers:
        cand = [
            seg for seg in script.segments
            if seg.speaker == spk and _MIN_VERIFY_SECONDS <= seg.end - seg.start <= 10
            and not seg.keep_original
        ]
        cand.sort(key=lambda seg: abs(seg.end - seg.start - 6))
        keys = []
        for seg in cand[:_MAX_SEGMENTS_PER_SPEAKER]:
            key = f"centroid:{spk}:{seg.id}"
            items.append({"id": key, "wav": str(vocals), "start": seg.start, "end": seg.end})
            keys.append(key)
        centroid_keys[spk] = keys

    # 2. Verification targets: requested (or sampled) segments + all references.
    targets = [
        seg for seg in script.segments
        if seg.speaker in speakers and seg.end - seg.start >= _MIN_VERIFY_SECONDS
        and (segment_ids is None or seg.id in segment_ids)
    ]
    if segment_ids is None and len(targets) > 60:
        step = max(1, len(targets) // 60)
        targets = targets[::step]
    for seg in targets:
        items.append({"id": f"seg:{seg.id}", "wav": str(vocals), "start": seg.start, "end": seg.end})
    ref_items: list[tuple[str, str, str]] = []
    for spk in speakers:
        for emotion, ref in (script.characters[spk].emotion_refs or {}).items():
            if not ref or not ref.wav:
                continue
            try:
                path = config.resolve_media_path(ref.wav)
            except ValueError:
                continue
            if path.is_file():
                key = f"ref:{spk}:{emotion}"
                items.append({"id": key, "wav": str(path)})
                ref_items.append((spk, emotion, key))

    embeddings = (embed_runner or _run_embeddings)(items)
    centroids: dict[str, list[float]] = {}
    for spk, keys in centroid_keys.items():
        vectors = [embeddings[k] for k in keys if k in embeddings]
        if vectors:
            centroids[spk] = _centroid(vectors)
    if len(centroids) < 1:
        response.status = "not_run"
        response.errors.append("没有足够长的干净片段建立角色声纹 centroid")
        return response

    # 3. Merge candidates: acoustically near-identical characters (over-split).
    names = list(centroids)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            if _cos(centroids[left], centroids[right]) >= _MERGE_CANDIDATE_COS:
                response.merge_candidates.append([left, right])

    # 4. Segment margins.
    by_id = {seg.id: seg for seg in script.segments}
    marked: list[int] = []
    for seg in targets:
        vec = embeddings.get(f"seg:{seg.id}")
        if vec is None:
            continue
        sims = {spk: _cos(vec, centroid) for spk, centroid in centroids.items()}
        best = max(sims, key=sims.get)
        own = sims.get(seg.speaker, 0.0)
        margin = round(sims[best] - own, 4)
        suspicious = best != seg.speaker and margin >= _SUSPICIOUS_MARGIN
        response.segments.append(SpeakerVerifySegment(
            segment_id=seg.id, speaker=seg.speaker, best_speaker=best,
            own_similarity=round(own, 4), best_similarity=round(sims[best], 4),
            margin=margin, suspicious=suspicious,
        ))
        if suspicious and mark_review:
            target = by_id.get(seg.id)
            if target is not None and not target.speaker_needs_review:
                target.speaker_needs_review = True
                target.speaker_fallback_reason = "speaker_embedding_low_margin"
                marked.append(seg.id)

    # 5. Reference purity (emotion-adaptive margin).
    for spk, emotion, key in ref_items:
        vec = embeddings.get(key)
        if vec is None or spk not in centroids:
            continue
        sims = {name: _cos(vec, centroid) for name, centroid in centroids.items()}
        best = max(sims, key=sims.get)
        own = sims.get(spk, 0.0)
        margin = sims[best] - own
        threshold = _REF_MARGIN_BY_EMOTION.get(emotion, 0.10)
        response.references.append(SpeakerVerifyReference(
            speaker=spk, emotion=emotion,
            own_similarity=round(own, 4), best_speaker=best,
            best_similarity=round(sims[best], 4),
            suspicious=best != spk and margin >= threshold,
        ))

    if marked:
        save_project_script(script)
        response.marked_review_ids = marked
        response.script = load_project_script(project_id)
    return response
