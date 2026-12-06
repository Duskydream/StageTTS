"""Final project checkpoints, cluster training and range dubbing."""

from __future__ import annotations

import re
import subprocess
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, model_validator

from backend import config
from backend.agent.tools import load_project_script, project_task_guard, save_project_script
from backend.services.activity_log import begin_stage, end_stage
from backend.services.dubbing_artifacts import cut, dubbing_revision, get_manifest, project_revision, publish_manifest, read_json, write_json
from backend.services.gsv_finetune import FinetuneStartRequest, get_finetune_status, start_finetune_job
from backend.services.media_mixer import mix_and_render
from backend.services.speaker_recluster import recluster_existing_dialogue
from backend.services.synthesis import synthesize_with_duration_check
from backend.services.task_runner import _prepare_gpu_for_parse, gpu_task_guard
from backend.services.translation import create_openai_client, translate_script
from backend.services.tts_settings import read_tts_engine

router = APIRouter(prefix="/api/dubbing-workflow")
_launch_lock = threading.Lock()
_running: set[str] = set()


class DubbingRange(BaseModel):
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def check_range(self):
        if self.start >= self.end:
            raise ValueError("结束时间须晚于开始时间")
        return self


def _project(project_id):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", project_id):
        raise HTTPException(404)
    result = load_project_script(project_id)
    if result.parse_backend != "whisperx_diarizen":
        raise HTTPException(409, "请选择 Final DiariZen 解析路线")
    return result, config.WORKSPACE_DIR / project_id


def _job_path(folder):
    return folder / "workflow-status.json"


def _recorded_job(project_id, folder):
    with _launch_lock:
        job = read_json(_job_path(folder), {})
        if job.get("running") and project_id not in _running:
            job.update(running=False, error="服务已重启，可从保存的阶段重新运行")
        return job


@router.get("/{project_id}")
def status(project_id: str):
    script, folder = _project(project_id)
    result = read_json(folder / "dubbing-result.json")
    if result and result.get("revision") != dubbing_revision(script):
        result = None
    return {
        "separated": bool(script.media.cinematic_stems and script.media.vocals_wav and script.media.bgm_wav),
        "split": bool(script.segments),
        "clustered": bool(get_manifest(script) or any(row.speaker != "UNKNOWN" for row in script.segments)),
        "duration": script.media.duration,
        "source": script.media.source_video,
        "segments": len(script.segments),
        "sources": read_json(folder / "sources.json", []),
        "job": _recorded_job(project_id, folder),
        "result": result,
    }


def _launch(project_id, folder, stage, action, *, project_lock=True):
    with _launch_lock:
        if _running:
            raise HTTPException(409, "已有配音流程任务正在运行")
        logs = folder / "workflow-logs"
        logs.mkdir(exist_ok=True)
        log = logs / f"{stage}-{uuid4().hex[:10]}.log"
        log.touch()
        job = {"stage": stage, "running": True, "error": "",
               "log": f"/workspace/{project_id}/workflow-logs/{log.name}"}
        write_json(_job_path(folder), job)
        _running.add(project_id)

        def execute():
            error = ""
            try:
                begin_stage(project_id, stage, f"开始执行 {stage}")
                with project_task_guard(project_id) if project_lock else nullcontext():
                    action(log)
            except Exception as exc:
                error = str(exc)
                with log.open("a", encoding="utf-8") as output:
                    print(error, file=output)
            finally:
                with _launch_lock:
                    _running.discard(project_id)
                    write_json(_job_path(folder), {**job, "running": False, "error": error})
                end_stage(project_id, stage, error or "已完成", "error" if error else "success")

        threading.Thread(target=execute, name=f"final-{stage}-{project_id}", daemon=True).start()
        return job


@router.post("/{project_id}/stage/{stage}", status_code=202)
def run_stage(project_id: str, stage: str):
    script, folder = _project(project_id)
    if stage not in {"separate", "split", "cluster"}:
        raise HTTPException(404)
    if stage == "split" and not script.media.cinematic_stems:
        raise HTTPException(409, "请先完成四轨分离")
    if stage == "cluster" and not script.segments:
        raise HTTPException(409, "请先完成切分")

    def action(log):
        current = load_project_script(project_id)
        if stage == "cluster":
            if not current.media.vocals_wav:
                raise ValueError("项目缺少对白轨")
            if not current.uses_full_diarizen:
                audio = config.resolve_media_path(current.media.vocals_wav)
                recluster_existing_dialogue(current, audio)
            with log.open("a", encoding="utf-8") as output:
                action_label = "归档全片角色" if current.uses_full_diarizen else "聚类完成"
                print(f"{action_label}，共 {len(current.segments)} 条台词", file=output)
            publish_manifest(current)
            save_project_script(current)
            return
        from backend.main import _find_input_media

        source = _find_input_media(project_id, current)
        if not config.ENV_FINAL_PARSE_PYTHON:
            raise ValueError("请配置 ENV_FINAL_PARSE_PYTHON")
        with gpu_task_guard(), log.open("w", encoding="utf-8") as output:
            _prepare_gpu_for_parse()
            subprocess.run(
                [config.ENV_FINAL_PARSE_PYTHON, str(config.WORKERS_DIR / "dubbing_steps.py"), stage, project_id, str(source)],
                cwd=config.ROOT_DIR, stdout=output, stderr=subprocess.STDOUT, check=True,
                timeout=max(config.PARSE_TIMEOUT_SEC, current.media.duration * 5 + 600),
            )
    return _launch(project_id, folder, stage, action)


def _selection(script, span):
    if span.end > script.media.duration:
        raise HTTPException(400, "配音范围超出项目时长")
    lines = [row for row in script.segments if row.dub_start < span.end
             and (row.speech_cue.speech_end if row.speech_cue else row.end) > span.start]
    if not lines:
        raise HTTPException(400, "所选范围没有对白")
    missing = [row.id for row in lines if not row.keep_original and (
        row.speaker == "UNKNOWN" or row.speaker not in script.characters)]
    speakers = {row.speaker for row in lines if not row.keep_original and row.id not in missing}
    requirements = []
    requires_weights = read_tts_engine() == "gpt_sovits"
    for speaker in sorted(speakers):
        role = script.characters[speaker]
        ready = not requires_weights
        if requires_weights and role.sovits_weights:
            try:
                ready = config.resolve_media_path(role.sovits_weights).is_file()
                if role.gpt_weights:
                    ready = ready and config.resolve_media_path(role.gpt_weights).is_file()
            except (OSError, ValueError):
                pass
        requirements.append({"speaker": speaker, "name": role.display_name,
                             "lines": sum(row.speaker == speaker and not row.keep_original for row in lines),
                             "trained": ready})
    return lines, missing, requirements


@router.post("/{project_id}/plan")
def plan(project_id: str, span: DubbingRange):
    script, _ = _project(project_id)
    lines, missing, requirements = _selection(script, span)
    return {"lines": len(lines), "unassigned": missing, "requirements": requirements,
            "revision": project_revision(script)}


def train_roles(project_id, folder, speakers, revision):
    if not speakers:
        raise HTTPException(409, "选区所需模型已就绪")

    def action(log):
        for speaker in speakers:
            if project_revision(load_project_script(project_id)) != revision:
                raise RuntimeError("台词或聚类已修改，请重新规划训练")
            started = start_finetune_job(project_id, speaker, FinetuneStartRequest(
                allow_unreviewed=True, bind_to_character=True, save_as_preset=False,
            ))
            while True:
                progress = get_finetune_status(project_id, speaker)
                if progress.job_id != started.job_id:
                    raise RuntimeError("训练任务已被替换，请检查训练状态")
                if not progress.active:
                    with log.open("a", encoding="utf-8") as output:
                        print("\n".join(progress.logs), file=output)
                    if progress.stage != "completed":
                        raise RuntimeError(progress.error or "角色训练未完成")
                    break
                time.sleep(1)
    return _launch(project_id, folder, "train", action, project_lock=False)


@router.post("/{project_id}/train", status_code=202)
def train_required(project_id: str, span: DubbingRange):
    script, folder = _project(project_id)
    _, missing, requirements = _selection(script, span)
    if missing:
        raise HTTPException(409, "请先处理未分配角色的台词")
    return train_roles(project_id, folder,
                       [row["speaker"] for row in requirements if not row["trained"]],
                       project_revision(script))


def _relative_lines(lines, start, end):
    duration = end - start
    relative = []
    for original in lines:
        line = original.model_copy(deep=True)
        line.start = max(0, line.start - start)
        line.end = min(duration, line.end - start)
        if line.source_audio_start is not None:
            line.source_audio_start = max(0, line.source_audio_start - start)
        if line.source_audio_end is not None:
            line.source_audio_end = min(duration, line.source_audio_end - start)
        if line.speech_cue:
            line.speech_cue.speech_start -= start
            line.speech_cue.speech_end -= start
            line.speech_cue.latest_end = min(duration, line.speech_cue.latest_end - start)
        line.overlap_turns = [
            turn.model_copy(update={"start": max(0, turn.start - start), "end": min(duration, turn.end - start)})
            for turn in line.overlap_turns if turn.start < end and turn.end > start
        ]
        for word in line.words:
            if word.start is not None and word.end is not None:
                if start <= word.start < word.end <= end:
                    word.start -= start
                    word.end -= start
                else:
                    word.start = word.end = None
        line.source_token_ids = []
        line.source_turn_ids = []
        line.translation_unit_ids = []
        line.performance_unit_ids = []
        line.invalidate_audio()
        relative.append(line)
    return relative


@router.post("/{project_id}/dub", status_code=202)
def dub(project_id: str, span: DubbingRange):
    script, folder = _project(project_id)
    _, missing, requirements = _selection(script, span)
    if missing or any(not row["trained"] for row in requirements):
        raise HTTPException(409, "请确认角色并完成选区所需的角色训练")
    revision = dubbing_revision(script)

    def action(log):
        current = load_project_script(project_id)
        if dubbing_revision(current) != revision:
            raise RuntimeError("台词或聚类已修改，请重新规划配音")
        lines, missing_now, voice_plans = _selection(current, span)
        if missing_now or any(not row["trained"] for row in voice_plans):
            raise RuntimeError("选区角色或权重已修改")
        start = min(span.start, *(min(row.start, row.dub_start) for row in lines))
        end = min(current.media.duration, max(span.end, *(max(row.end, row.dub_end) for row in lines)))
        result_id = f"{project_id[:43]}-dub-{uuid4().hex[:8]}"
        directory = config.WORKSPACE_DIR / result_id
        directory.mkdir()
        url = f"/workspace/{result_id}"
        sliced = current.model_copy(deep=True)
        sliced.project_id = result_id
        sliced.segments = _relative_lines(lines, start, end)
        sliced.evidence = None
        sliced.media.duration = end - start
        sliced.media.output_video = None
        sliced.media.cinematic_stems = None
        if current.media.source_video:
            cut(config.resolve_media_path(current.media.source_video), directory / "source.mp4", start, end - start,
                "-map", "0:v:0", "-an", "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p")
            sliced.media.source_video = f"{url}/source.mp4"
        for name in ("vocals", "bgm"):
            field = f"{name}_wav"
            value = getattr(current.media, field)
            if value:
                cut(config.resolve_media_path(value), directory / f"{name}.wav", start, end - start,
                    "-vn", "-c:a", "pcm_s16le")
                setattr(sliced.media, field, f"{url}/{name}.wav")
        # Resolve stable references against the original project's clean corpus.
        from backend.services.tts_client import _resolve_ref_for_segment

        for item in voice_plans:
            speaker = item["speaker"]
            representative = next(row for row in lines if row.speaker == speaker)
            voice = _resolve_ref_for_segment(current, current.characters[speaker], representative)
            if voice is None:
                raise RuntimeError(f"角色 {speaker} 缺少可用固定参考音")
            sliced.characters[speaker].emotion_refs["neutral"] = voice[0]
        needed = {row.id for row in sliced.segments if not row.keep_original
                  and row.orig_text.strip() == row.target_text.strip()
                  and sliced.source_lang != row.target_lang}
        if needed:
            # Preserve surrounding lines as full-context source, but copy back only those
            # missing translation so hand-edited text is never overwritten.
            translation = sliced.model_copy(deep=True)
            translated_ids = set(translate_script(translation, create_openai_client()))
            if needed - translated_ids:
                raise RuntimeError("部分选区台词未获得译文")
            translated = {row.id: row for row in translation.segments}
            sliced.segments = [translated[row.id] if row.id in needed else row for row in sliced.segments]
        save_project_script(sliced)
        try:
            _, _, errors = synthesize_with_duration_check(sliced, None)
        finally:
            save_project_script(sliced)
        if any(not row.keep_original and row.status != "ready" for row in sliced.segments):
            raise RuntimeError("部分台词配音失败：" + "；".join(errors[-3:]))
        output, seconds = mix_and_render(sliced)
        sliced.media.output_video = output
        save_project_script(sliced)
        write_json(folder / "dubbing-result.json", {"url": output, "duration": seconds, "start": start,
                   "end": end, "project_id": result_id, "lines": len(lines), "revision": revision})
        with log.open("a", encoding="utf-8") as stream:
            print(f"选区已配音 {len(lines)} 句", file=stream)
    return _launch(project_id, folder, "dub", action)
