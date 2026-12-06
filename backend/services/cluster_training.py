"""Compatibility API for Final cluster archives, aliases and role training."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend import config
from backend.agent.tools import load_project_script, project_task_guard, save_project_script
from backend.schemas import ModelParameters
from backend.services import dubbing_workflow
from backend.services.dubbing_artifacts import get_manifest, project_revision, publish_manifest
from backend.services.speaker_recluster import recluster_existing_dialogue

router = APIRouter(prefix="/api/cluster-training")


@router.get("/projects")
def projects():
    available = []
    for path in config.WORKSPACE_DIR.glob("*/script.json"):
        try:
            script = load_project_script(path.parent.name)
        except (ValueError, OSError):
            continue
        if script.parse_backend == "whisperx_diarizen":
            available.append(path.parent.name)
    return {"projects": sorted(available)}


def _role_for_cluster(script, label):
    manifest = get_manifest(script)
    if manifest is None:
        raise HTTPException(409, "试听清单已过期，请重新导出或聚类")
    speaker = next((name for name, index in manifest["labels"].items() if index == label), None)
    if speaker is None or speaker not in script.characters:
        raise HTTPException(404, "没有该聚类")
    return speaker


@router.get("/{project_id}")
def status(project_id: str):
    script, folder = dubbing_workflow._project(project_id)
    manifest = get_manifest(script)
    labels = manifest["labels"] if manifest else {}
    aliases = {str(label): script.characters[speaker].display_name for speaker, label in labels.items()
               if speaker in script.characters}
    voices = [{"speaker": speaker, "gpt": role.gpt_weights, "sovits": role.sovits_weights}
              for speaker, role in script.characters.items() if speaker in labels and role.sovits_weights]
    job = dubbing_workflow._recorded_job(project_id, folder)
    return {"enabled": bool(config.GPT_SOVITS_ROOT), "revision": project_revision(script),
            "aliases": aliases, "voices": voices, "jobs": [job] if job else [], "busy": bool(job.get("running")),
            "clips": manifest["clips"] if manifest else []}


@router.post("/{project_id}/archive", status_code=202)
def archive(project_id: str):
    _, folder = dubbing_workflow._project(project_id)

    def action(log):
        current = load_project_script(project_id)
        manifest = publish_manifest(current)
        with log.open("a", encoding="utf-8") as output:
            print(f"已保存 {len(manifest['clips'])} 条角色试听音频", file=output)

    return dubbing_workflow._launch(project_id, folder, "archive", action)


class ClusterParameters(BaseModel):
    ahc_threshold: float = Field(gt=0, le=1)
    Fa: float = Field(gt=0, le=1)
    Fb: float = Field(gt=0, le=1)


@router.post("/{project_id}/recluster/start", status_code=202)
def recluster(project_id: str, parameters: ClusterParameters):
    script, folder = dubbing_workflow._project(project_id)
    if script.uses_full_diarizen:
        raise HTTPException(409, "完整 DiariZen 的参数会改变活动轨，请重新运行对白切分")

    def action(log):
        current = load_project_script(project_id)
        values = (current.model_parameters or ModelParameters()).model_dump()
        values.update(diarizen_ahc_threshold=parameters.ahc_threshold,
                      diarizen_fa=parameters.Fa, diarizen_fb=parameters.Fb)
        current.model_parameters = ModelParameters.model_validate(values)
        if not current.media.vocals_wav:
            raise ValueError("项目缺少对白轨")
        count = recluster_existing_dialogue(current, config.resolve_media_path(current.media.vocals_wav))
        publish_manifest(current)
        save_project_script(current)
        with log.open("a", encoding="utf-8") as output:
            print(f"已重新分配 {count} 条台词", file=output)

    return dubbing_workflow._launch(project_id, folder, "cluster", action)


@router.post("/{project_id}/{cluster}", status_code=202)
def train(project_id: str, cluster: int):
    script, folder = dubbing_workflow._project(project_id)
    if cluster < 0:
        raise HTTPException(400, "未分组台词不能训练")
    return dubbing_workflow.train_roles(project_id, folder, [_role_for_cluster(script, cluster)],
                                       project_revision(script))


class ClusterAlias(BaseModel):
    alias: str = Field(min_length=1, max_length=80)


@router.put("/{project_id}/{cluster}/alias")
def alias(project_id: str, cluster: int, body: ClusterAlias):
    with project_task_guard(project_id):
        script, _ = dubbing_workflow._project(project_id)
        speaker = _role_for_cluster(script, cluster)
        name = body.alias.strip()
        if not name:
            raise ValueError("请输入角色名称")
        script.characters[speaker].display_name = name
        save_project_script(script)
        return status(project_id)
