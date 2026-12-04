"""Run separately checkpointed final audio stages in the final parse environment."""

from __future__ import annotations

import shutil
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import config
from backend.agent.tools import load_project_script, save_project_script
from backend.schemas import ModelParameters
from workers import parse_final_worker as parser


def separate(project_id, script, source, output, device, parameters):
    folder = Path(tempfile.mkdtemp(prefix="cinematic-", dir=output))
    try:
        with tempfile.TemporaryDirectory() as work:
            extracted = Path(work) / "input.wav"
            duration = parser._extract_wav_and_probe(source, extracted)
            parser._stage_banquet(extracted, folder, device, hop_seconds=parameters.banquet_hop_seconds)
        voice, bgm, stems = parser._finish_four_stems(folder, project_id)
        script.media.duration = duration
        script.media.cinematic_stems = stems
        script.media.vocals_wav = parser._project_media_url(voice, output, project_id)
        script.media.bgm_wav = parser._project_media_url(bgm, output, project_id)
        script.media.output_video = None
        script.segments = []
        script.evidence = None
        save_project_script(script)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def split(project_id, script, source, output, device, parameters):
    if not script.media.vocals_wav or not script.media.cinematic_stems:
        raise ValueError("请先完成四轨分离")
    voice = config.resolve_media_path(script.media.vocals_wav)
    audio, aligned, language, units = parser.split_and_scan(
        voice, device, parameters, source_lang=script.source_lang,
    )
    if not units:
        raise ValueError("对白轨没有识别到台词")
    context = {}
    rows = parser._stage_diarize(voice, aligned, device, True, context, prepared_segments=units)
    arguments = Namespace(
        project_id=project_id, input=source, output_dir=output, source_lang=script.source_lang,
        target_lang=script.segments[0].target_lang if script.segments else "zh",
        mode=script.mode, skip_llm=True,
    )
    parser._build_and_save_script(
        arguments, script.media.duration, voice,
        config.resolve_media_path(script.media.bgm_wav) if script.media.bgm_wav else None,
        rows, language, cinematic_stems=script.media.cinematic_stems,
        evidence_context=context, audio_samples=audio,
    )


def main():
    stage, project_id, source_path = sys.argv[1:4]
    output = (config.WORKSPACE_DIR / project_id).resolve()
    source = Path(source_path)
    script = load_project_script(project_id)
    if script.parse_backend != "whisperx_diarizen":
        raise ValueError("独立音频阶段仅适用于 WhisperX + SaT + DiariZen 路线")
    params = script.model_parameters or ModelParameters()
    device = parser._resolve_device("auto")
    try:
        {"separate": separate, "split": split}[stage](project_id, script, source, output, device, params)
    finally:
        parser._release_cuda_memory()


if __name__ == "__main__":
    main()
