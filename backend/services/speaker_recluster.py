"""Reassign existing dialogue clips without rerunning recognition or cutting."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from backend import config
from backend.schemas import CharacterConfig, ProjectScript
from backend.services.task_runner import _prepare_gpu_for_parse, gpu_task_guard, read_gpu_memory
from workers.speaker_pipeline import run_speaker_job


def recluster_existing_dialogue(script: ProjectScript, audio: Path) -> int:
    if script.parse_backend != "whisperx_diarizen":
        raise ValueError("请先用 Final 解析路线解析项目")
    if script.uses_full_diarizen:
        raise ValueError("完整 DiariZen 的参数会改变活动轨，请重新运行对白切分")
    if not script.segments:
        raise ValueError("项目没有可重新聚类的台词")
    if not audio.is_file():
        raise FileNotFoundError("找不到项目的对白轨")

    units = [
        {
            "id": seg.id,
            "start": seg.source_audio_start if seg.source_audio_start is not None else seg.start,
            "end": seg.source_audio_end if seg.source_audio_end is not None else seg.end,
        }
        for seg in script.segments
    ]
    parameters = script.model_parameters
    overrides = {
        name: value for name, value in (
            ("ahc_threshold", parameters.diarizen_ahc_threshold),
            ("Fa", parameters.diarizen_fa),
            ("Fb", parameters.diarizen_fb),
        ) if value is not None
    } if parameters else {}

    with gpu_task_guard():
        _prepare_gpu_for_parse()
        result = run_speaker_job(audio, {
            "python": config.ENV_DIARIZATION_PYTHON,
            "model_path": str(config.DIARIZEN_MODEL_PATH or ""),
            "embedding_path": str(config.DIARIZEN_EMBEDDING_PATH or ""),
            "device": "cuda" if read_gpu_memory() else "cpu",
            "batch_size": config.DIARIZEN_BATCH_SIZE,
            "timeout": config.PARSE_TIMEOUT_SEC,
            "clustering_parameters": overrides,
            "dialogue_units": units,
        })

    assignments = result["dialogue_assignments"]
    by_id = {row["id"]: row for row in assignments}
    if len(by_id) != len(assignments) or by_id.keys() != {unit["id"] for unit in units}:
        raise RuntimeError("DiariZen 未返回每句唯一的聚类结果")

    old_groups: dict[str, set[int]] = defaultdict(set)
    new_groups: dict[str, set[int]] = defaultdict(set)
    for seg in script.segments:
        if seg.speaker != "UNKNOWN":
            old_groups[seg.speaker].add(seg.id)
        speaker = by_id[seg.id]["speaker"]
        if speaker != "UNKNOWN":
            new_groups[speaker].add(seg.id)

    # Carry names and trained voices only when membership is identical. A cluster
    # that splits or merges receives a new unbound role.
    preserved = {frozenset(ids): key for key, ids in old_groups.items()}
    speakers = {}
    next_group = 1
    for key, ids in new_groups.items():
        if original := preserved.get(frozenset(ids)):
            speakers[key] = original
            continue
        role = key
        while role in script.characters:
            role = f"{key}_r{next_group}"
            next_group += 1
        script.characters[role] = CharacterConfig(display_name=f"新聚类 {len(speakers) + 1}")
        speakers[key] = role

    changed = 0
    for seg in script.segments:
        if seg.speaker_reviewed_by_user:
            continue
        row = by_id[seg.id]
        target = speakers.get(row["speaker"], "UNKNOWN")
        if target != seg.speaker:
            seg.speaker = target
            changed += 1
            seg.invalidate_audio()
        reason = ("source_overlap" if seg.overlap_status == "detected" else
                  row.get("reason") or ("speaker_assignment_missing" if target == "UNKNOWN" else None)
                  or ("dialogue_alignment_needs_review" if seg.alignment_needs_review else None))
        seg.speaker_needs_review = bool(reason)
        seg.speaker_fallback_reason = reason
        for word in seg.words:
            word.speaker = target if not reason and word.start is not None and word.end is not None else None

    if changed:
        script.media.output_video = None
    return changed
