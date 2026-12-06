import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from backend import config
from backend.agent import orchestrator
from backend.schemas import CharacterConfig, EmotionRef, MediaInfo, ProjectScript, Segment, SpeechCue
from backend.services import dubbing_artifacts, dubbing_workflow, translation, tts_client
from backend.services.gsv_finetune import _final_training_slices


def make_line(index, *, status="clear", rms=-24.0, length=2.0, **kwargs):
    start = index * 32.0
    return Segment(
        id=index, speaker="A", start=start, end=start + length + 0.3, orig_text="これは猫です",
        overlap_status=status,
        speech_cue=SpeechCue(
            speech_start=start + 0.1, speech_end=start + length,
            latest_end=start + length + 0.3, rms_dbfs=rms,
            reference_ja="これはネコです", reference_zh="这是一只猫",
        ),
        **kwargs,
    )


def make_script(*lines):
    return ProjectScript(
        project_id="demo", parse_backend="whisperx_diarizen", source_lang="ja",
        media=MediaInfo(duration=180, vocals_wav="/workspace/demo/vocals.wav"),
        characters={"A": CharacterConfig(display_name="A")}, segments=list(lines),
    )


def test_final_full_context_translation_keeps_asr_and_subtitle_evidence():
    script = make_script(make_line(0), make_line(1))
    client = Mock()
    client._stagetts_model = "configured-text-model"
    response = [{"id": 0, "corrected_source_text": "これはネコです", "target_text": "这是一只小猫",
                 "emotion": "neutral", "action": "idle", "keep_original": False,
                 "self_check": {"semantic_complete": True, "omitted_info": []}}]
    client.chat.completions.create.return_value.choices = [
        SimpleNamespace(message=SimpleNamespace(content=json.dumps(response))),
    ]
    with patch.object(config, "TRANSLATION_CHUNK_SIZE", 1):
        assert translation.translate_script(script, client, director_client=Mock()) == [0]
    calls = client.chat.completions.create.call_args_list
    assert len(calls) == 2
    options = calls[0].kwargs
    assert options["model"] == "configured-text-model"
    assert "同音" in options["messages"][0]["content"]
    payload = json.loads(options["messages"][1]["content"])
    assert "这是" in json.dumps(payload, ensure_ascii=False)
    assert "[1] A: これは猫です" in payload["dialogue"]
    assert payload["batch_ids"] == [0]
    assert script.segments[0].orig_text == "これは猫です"
    assert script.segments[0].speech_cue.reference_ja == "これはネコです"
    assert script.segments[0].speech_cue.corrected_source_text == "これはネコです"
    assert script.segments[1].target_text == ""


def test_final_training_uses_all_clear_audible_utterances_and_keeps_bounds():
    script = make_script(
        make_line(0, length=0.72),
        make_line(1, length=23),
        make_line(2, status="detected"),
        make_line(3, status="unchecked"),
        make_line(4, rms=-47),
        make_line(5, rms=None),
        make_line(6, training_excluded=True),
    )
    slices = _final_training_slices(script, "A")
    assert [(row.clip_id, row.start, row.end) for row in slices] == [
        ("seg_0000", 0.1, 0.72), ("seg_0001", 32.1, 55.0),
    ]
    assert [row.text for row in slices] == ["これは猫です", "これは猫です"]


def test_archive_is_versioned_and_dubbing_revision_tracks_text_independently(tmp_path):
    script = make_script(make_line(0, status="detected", rms=-42))
    project = tmp_path / "demo"
    project.mkdir()
    dubbing_artifacts.write_json(project / "sources.json", [{"index": 2, "start": 0, "end": 3, "name": "episode"}])
    with patch.object(config, "WORKSPACE_DIR", tmp_path), patch.object(dubbing_artifacts, "cut") as cut:
        cut.side_effect = lambda source, output, *args: Path(output).touch()
        first = dubbing_artifacts.publish_manifest(script)
        clip = first["clips"][0]
        assert clip["episode"] == 2 and clip["source_name"] == "episode"
        assert (clip["start"], clip["end"], clip["rms_dbfs"]) == (0.1, 2.0, -42)
        assert clip["overlap"] == "detected" and clip["training_excluded"]
        assert config.resolve_media_path(clip["url"]).is_file()
        audio_revision = dubbing_artifacts.dubbing_revision(script)
        script.segments[0].target_text = "人工确认过的译文"
        assert dubbing_artifacts.dubbing_revision(script) != audio_revision
        assert dubbing_artifacts.publish_manifest(script) == first
        script.segments[0].speech_cue.rms_dbfs = -43
        assert dubbing_artifacts.get_manifest(script) is None
        latest = dubbing_artifacts.publish_manifest(script)
        assert latest["revision"] != first["revision"]
        assert cut.call_count == 2


def test_final_stage_resume_and_moss_isolation(tmp_path):
    script = make_script(make_line(0))
    project = tmp_path / "demo"
    project.mkdir()
    dubbing_artifacts.write_json(project / "workflow-status.json", {"stage": "cluster", "running": True})
    with patch.object(config, "WORKSPACE_DIR", tmp_path), patch.object(
        dubbing_workflow, "load_project_script", return_value=script,
    ):
        job = dubbing_workflow.status("demo")["job"]
        assert not job["running"] and job["stage"] == "cluster" and "重启" in job["error"]
        script.parse_backend = "moss"
        with pytest.raises(dubbing_workflow.HTTPException, match="DiariZen"):
            dubbing_workflow.status("demo")


def test_range_rebases_source_and_speech_cues_without_touching_input():
    line = make_line(1, source_audio_start=32.08, source_audio_end=34.2,
                     status="clear", tts_wav="old.wav")
    sliced, = dubbing_workflow._relative_lines([line], 31.0, 35.0)
    assert sliced.dub_start == pytest.approx(1.1)
    assert sliced.dub_end == pytest.approx(3.3)
    assert sliced.source_audio_start == pytest.approx(1.08)
    assert sliced.speech_cue.rms_dbfs == -24
    assert sliced.tts_wav is None
    assert line.dub_start == 32.1 and line.tts_wav == "old.wav"


def test_final_gpt_path_makes_one_deterministic_request(tmp_path):
    line = make_line(1, target_text="原来的台词")
    ref = EmotionRef(wav="reference.wav", lang="ja", text="これは猫です")
    ref_path = tmp_path / "reference.wav"
    client = Mock()
    client.post.return_value.status_code = 200
    client.post.return_value.content = b"audio returned by the active engine"
    sampling = {"temperature": 0.65, "top_k": 18, "top_p": 0.8, "repetition_penalty": 1.35}
    for _ in range(2):
        tts_client._synthesize_single_line(
            client, line, ref, ref_path, tmp_path / "result.wav",
            api_url="http://engine.test", final_sampling=sampling,
        )
    assert client.post.call_count == 2
    first, second = client.post.call_args_list
    assert first == second
    request = first.kwargs["json"]
    assert request["temperature"] == 0.65 and request["top_k"] == 18
    assert request["speed_factor"] == 1.0 and "seed" in request
    assert (tmp_path / "result.wav").read_bytes() == client.post.return_value.content



def test_final_qa_uses_timestamp_checks_instead_of_upstream_editor():
    line = make_line(0, status="clear", actual_duration=4.5)
    line.status = "ready"
    script = make_script(line)
    with patch.object(orchestrator, "load_project_script", return_value=script), patch.object(
        orchestrator, "inspect_project_quality",
    ) as upstream, patch.object(orchestrator, "synthesize_project") as synthesize:
        report = orchestrator.run_auto_qa_loop("demo", auto_synthesize=False)
        assert "#0" in report.reply
        upstream.assert_not_called()
        synthesize.assert_not_called()


def test_parse_request_and_worker_forward_precision_device_and_skip_llm(tmp_path):
    import sys
    from backend.schemas import ParseRequest
    from backend.services import task_runner

    req = ParseRequest(
        target_lang="zh",
        parse_backend="whisperx_diarizen",
        compute_type="int8_float16",
        device="cpu",
        skip_llm=True,
        whisper_model="D:/models/large-v3",
        diarizen_ahc_threshold=0.45,
        diarizen_fa=0.12,
        diarizen_fb=0.45,
        reuse_stems=True,
    )
    assert req.compute_type == "int8_float16"
    assert req.device == "cpu"
    assert req.skip_llm is True
    assert req.reuse_stems is True

    media = tmp_path / "demo.mp4"
    media.write_bytes(b"mp4")
    banquet_root = tmp_path / "banquet"
    banquet_root.mkdir()
    banquet_ckpt = tmp_path / "banquet.ckpt"
    banquet_ckpt.write_bytes(b"ckpt")
    out_script = tmp_path / "demo" / "script.json"
    out_script.parent.mkdir()
    out_script.write_text("{}", encoding="utf-8")

    captured = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        proc = Mock()
        proc.stdout = iter(["[Done] ok\n"])
        proc.wait.return_value = 0
        proc.poll.return_value = 0
        proc.returncode = 0
        return proc

    with patch.object(config, "ENV_FINAL_PARSE_PYTHON", sys.executable), patch.object(
        config, "WORKSPACE_DIR", tmp_path
    ), patch.object(
        config, "resolve_banquet_paths", return_value=(banquet_root, banquet_ckpt)
    ), patch.object(
        task_runner, "_prepare_gpu_for_parse"
    ), patch.object(
        task_runner, "probe_media_duration", return_value=10.0
    ), patch.object(
        task_runner.subprocess, "Popen", side_effect=fake_popen
    ):
        task_runner.run_parse_worker(
            project_id="demo",
            input_path=media,
            target_lang=req.target_lang,
            parse_backend=req.parse_backend,
            compute_type=req.compute_type,
            device=req.device,
            skip_llm=req.skip_llm,
            whisper_model=req.whisper_model,
            diarizen_ahc_threshold=req.diarizen_ahc_threshold,
            diarizen_fa=req.diarizen_fa,
            diarizen_fb=req.diarizen_fb,
            reuse_stems=req.reuse_stems,
        )

    cmd = captured["cmd"]
    assert "--device" in cmd and cmd[cmd.index("--device") + 1] == "cpu"
    assert "--skip-llm" in cmd
    assert "--reuse-stems" in cmd
    assert "--compute-type" in cmd and cmd[cmd.index("--compute-type") + 1] == "int8_float16"
    assert "--asr-model" in cmd and cmd[cmd.index("--asr-model") + 1] == "D:/models/large-v3"
    assert "--diarizen-ahc-threshold" in cmd and cmd[cmd.index("--diarizen-ahc-threshold") + 1] == "0.45"
    assert "--diarizen-fa" in cmd and cmd[cmd.index("--diarizen-fa") + 1] == "0.12"
    assert "--diarizen-fb" in cmd and cmd[cmd.index("--diarizen-fb") + 1] == "0.45"


def test_try_reuse_existing_stems_validates_workspace_bounds(tmp_path):
    from backend.schemas import ProjectScript
    from workers.parse_final_worker import _try_reuse_existing_stems

    proj_dir = tmp_path / "demo"
    stems_dir = proj_dir / "cinematic-abc"
    stems_dir.mkdir(parents=True)
    dialogue = stems_dir / "dialogue.wav"
    dialogue.write_bytes(b"RIFF" + b"\x00" * 100)
    bgm = stems_dir / "bgm.wav"
    bgm.write_bytes(b"RIFF" + b"\x00" * 100)
    script_path = proj_dir / "script.json"
    script_path.write_text(
        ProjectScript(
            project_id="demo",
            parse_backend="whisperx_diarizen",
            media=MediaInfo(
                duration=42.5,
                vocals_wav="/workspace/demo/cinematic-abc/dialogue.wav",
                bgm_wav="/workspace/demo/cinematic-abc/bgm.wav",
            ),
        ).model_dump_json(),
        encoding="utf-8",
    )
    args = SimpleNamespace(output_dir=proj_dir.resolve(), input=proj_dir / "input.mp4")
    with patch.object(config, "WORKSPACE_DIR", tmp_path):
        reused = _try_reuse_existing_stems(script_path, args)
    assert reused is not None
    v_path, b_path, _, dur, c_dir = reused
    assert v_path == dialogue.resolve()
    assert b_path == bgm.resolve()
    assert dur == 42.5
    assert c_dir == stems_dir.resolve()


def test_windows_terminate_process_tree_runs_taskkill_before_terminate():
    import os
    from backend.services import task_runner

    events = []
    proc = Mock()
    proc.pid = 4242
    proc.poll.side_effect = [None, 1, 1]
    proc.terminate.side_effect = lambda: events.append("terminate")

    def fake_run(cmd, **kwargs):
        events.append(cmd)
        return SimpleNamespace(returncode=0)

    with patch.object(os, "name", "nt"), patch.object(task_runner.subprocess, "run", side_effect=fake_run):
        task_runner._terminate_process_tree(proc, grace_sec=0.1)

    assert events[0] == ["taskkill", "/T", "/F", "/PID", "4242"]
    assert "terminate" not in events


def test_full_diarizen_worker_honors_batch_size(tmp_path):
    import sys
    from workers import diarizen_full_worker

    for name in ("config.toml", "pytorch_model.bin", "plda/plda.npz", "plda/xvec_transform.npz", "embedding.bin"):
        p = tmp_path / name
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(b"fixture")
    fake_toml = SimpleNamespace(
        load=lambda _: {
            "inference": {"args": {"seg_duration": 16, "segmentation_step": 0.1, "batch_size": 32, "apply_median_filtering": True}},
            "clustering": {"args": {"ahc_threshold": 0.6, "Fa": 0.07, "Fb": 0.8}},
        }
    )
    with patch.dict(sys.modules, {"toml": fake_toml}):
        res = diarizen_full_worker.run_request(
            {
                "protocol_version": "1.0",
                "model_path": str(tmp_path),
                "embedding_path": str(tmp_path / "embedding.bin"),
                "batch_size": 1,
                "preflight": True,
            },
            loader=lambda **kw: None,
        )
        assert res["status"] == "completed"
        assert res["parameters"]["inference"]["args"]["batch_size"] == 1

        bad = diarizen_full_worker.run_request(
            {
                "protocol_version": "1.0",
                "model_path": str(tmp_path),
                "embedding_path": str(tmp_path / "embedding.bin"),
                "batch_size": 0,
                "preflight": True,
            },
            loader=lambda **kw: None,
        )
        assert bad["status"] == "error"
        assert "batch_size" in bad["reason"]


def test_translation_fidelity_accepts_cjk_and_english_numeral_words():
    from backend.services import final_translation, translation

    cases = [
        ("8歳の誕生日おめでとう", "祝你八岁生日快乐"),
        ("それから5本読んでおままごとして", "然后读了五本书再玩过家家"),
        ("2個ください", "请给我两个"),
        ("12時です", "现在十二点了"),
        ("100回試した", "试了一百次"),
        ("3.5倍速", "三点五倍速"),
        ("2026年", "二零二六年"),
        ("It took 8 years.", "It took eight years."),
    ]
    for orig, translated in cases:
        seg = make_line(0)
        seg.orig_text = orig
        assert final_translation._fidelity_issues(seg, translated) == []
        assert translation._fidelity_issues(seg, translated) == []

    omitted = make_line(0)
    omitted.orig_text = "8歳の誕生日おめでとう"
    assert any("8" in msg for msg in final_translation._fidelity_issues(omitted, "生日快乐"))
    assert any("8" in msg for msg in translation._fidelity_issues(omitted, "生日快乐"))


def test_reparse_prunes_stale_default_characters_and_keeps_customized(tmp_path):
    from backend.schemas import ProjectScript
    from workers.parse_final_worker import _build_and_save_script

    proj_dir = tmp_path / "demo"
    proj_dir.mkdir()
    vocals = proj_dir / "dialogue.wav"
    vocals.write_bytes(b"RIFF" + b"\x00" * 64)
    (proj_dir / "script.json").write_text(
        ProjectScript(
            project_id="demo",
            parse_backend="whisperx_diarizen",
            media=MediaInfo(duration=5.0, vocals_wav="/workspace/demo/dialogue.wav"),
            characters={
                "DZ_old_1": CharacterConfig(display_name="角色 A"),
                "DZ_custom": CharacterConfig(display_name="自定义女主", speaking_style="calm"),
            },
        ).model_dump_json(),
        encoding="utf-8",
    )
    args = SimpleNamespace(
        project_id="demo",
        input=vocals,
        output_dir=proj_dir,
        mode="video_dubbing",
        target_lang="zh",
        skip_llm=True,
    )
    raw = [
        {"id": 0, "start": 0.0, "end": 1.0, "speaker": "DZ_new_1", "orig_text": "hello", "words": []},
        {"id": 1, "start": 1.2, "end": 2.0, "speaker": "DZ_new_2", "orig_text": "world", "words": []},
    ]
    out_path = _build_and_save_script(args, 5.0, vocals, None, raw, "en")
    saved = ProjectScript.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert "DZ_old_1" not in saved.characters
    assert "DZ_custom" in saved.characters
    assert saved.characters["DZ_new_1"].display_name == "角色 A"
    assert saved.characters["DZ_new_2"].display_name == "角色 B"


def test_translation_fidelity_handles_compound_glossary_acronyms_and_en_to_zh_ratio():
    from backend.services import final_translation, translation

    glossary = {
        "AI research": "人工智能研究",
        "empirical": "实证的",
        "empirical science": "实证科学",
    }
    cases = [
        ("Could be wrong about that.", "也许我错了", None),
        ("Go players in the world.", "的围棋棋手", None),
        ("AI research itself", "人工智能研究本身", glossary),
        ("better at doing empirical science.", "更擅长做实证科学。", glossary),
        ("the empirical part constraint", "实证部分的这种限制", glossary),
    ]
    for orig, translated, gl in cases:
        seg = make_line(0)
        seg.orig_text = orig
        assert final_translation._fidelity_issues(seg, translated, gl) == []
        assert translation._fidelity_issues(seg, translated, gl) == []

    # True abbreviation still triggers length repair
    abbrev = make_line(0)
    abbrev.orig_text = "Here's the basic logic."
    assert translation._fidelity_issues(abbrev, "思路") == ["译文过短，疑似摘要或名词短语"]
