import copy
from types import SimpleNamespace

import pytest

from workers.full_dialogue import clip_ranges, transcribe_clips


def test_decoder_retains_ffmpeg_mono_format_without_whisperx(monkeypatch):
    np = pytest.importorskip("numpy")
    from workers.full_dialogue import read_audio

    def execute(command, **options):
        assert command[command.index("-ac") + 1] == "1"
        assert command[command.index("-ar") + 1] == "16000"
        assert command[command.index("-f") + 1] == "f32le"
        return SimpleNamespace(stdout=np.array([0.1, -0.2], dtype="<f4").tobytes())

    monkeypatch.setattr("subprocess.run", execute)
    assert np.allclose(read_audio("track.wav"), [0.1, -0.2])


def test_midpoint_caps_real_tail_and_never_changes_activity():
    spans = [{"start": 1, "end": 2, "speaker": "A"}, {"start": 8, "end": 9, "speaker": "B"}]
    original = copy.deepcopy(spans)
    rows = clip_ranges(spans, 10)
    assert [(r["source_audio_start"], r["source_audio_end"]) for r in rows] == [(1, 4), (8, 9.25)]
    assert [r["speech_end"] for r in rows] == [2, 9]
    assert spans == original
    near = clip_ranges([spans[0], {"start": 2.1, "end": 3, "speaker": "B"}], 3.1)
    assert near[0]["source_audio_end"] == 2.05
    assert near[1]["source_audio_end"] == 3.1


def test_overlap_is_retained_and_excluded_not_made_exclusive():
    rows = clip_ranges([{"start": 0, "end": 2, "speaker": "A"}, {"start": 1, "end": 3, "speaker": "B"}], 4)
    assert [(r["start"], r["end"]) for r in rows] == [(0, 2), (1, 3)]
    assert all(r["training_excluded"] and r["overlap_status"] == "detected" for r in rows)
    assert [r["source_audio_end"] for r in rows] == [2, 3]


def test_text_only_recognition_does_not_resegment_or_invent_word_times():
    np = pytest.importorskip("numpy")
    rows = clip_ranges([{"start": 1, "end": 2, "speaker": "A"}], 3)
    original = copy.deepcopy(rows)

    def factory(*args, **kwargs):
        assert kwargs["local_files_only"]

        def transcribe(audio, **options):
            assert options["vad_filter"] is False and options["word_timestamps"] is False
            return iter([SimpleNamespace(text=" はい。", end=0.9)]), SimpleNamespace(language="ja")

        return SimpleNamespace(transcribe=transcribe)

    assert transcribe_clips(np.zeros(48000), rows, factory=factory) == "ja"
    assert rows[0]["words"] == [] and rows[0]["alignment_granularity"] == "segment"
    assert rows[0]["orig_text"] == "はい。"
    assert all(
        rows[0][k] == original[0][k] for k in ("start", "end", "source_audio_start", "source_audio_end", "speaker")
    )
    assert rows[0]["segment_timing_needs_review"]


def test_full_worker_preflight_requires_segmentation_weights(tmp_path):
    from workers.diarizen_full_worker import run_request

    request = {
        "protocol_version": "1.0",
        "model_path": str(tmp_path),
        "embedding_path": str(tmp_path / "embedding.bin"),
        "preflight": True,
    }
    assert run_request(request)["status"] == "error"
    for name in ("config.toml", "pytorch_model.bin", "plda/plda.npz", "plda/xvec_transform.npz", "embedding.bin"):
        p = tmp_path / name
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(b"fixture")
    (tmp_path / "config.toml").write_text("[clustering.args]\nahc_threshold=0.6\nFa=0.07\nFb=0.8\n")
    result = run_request(request, loader=lambda **kw: pytest.fail("preflight must not load model"))
    assert result["status"] == "completed"
    assert result["parameters"]["clustering"]["args"] == {"ahc_threshold": 0.6, "Fa": 0.07, "Fb": 0.8}
    result = run_request({**request, "clustering_parameters": {"Fb": 1.5}}, loader=lambda **kw: None)
    assert result["status"] == "completed"
    assert result["parameters"]["clustering"]["args"]["Fa"] == 0.07
    assert result["parameters"]["clustering"]["args"]["Fb"] == 1.5


def test_opt_in_profile_controls_full_worker_and_keeps_explicit_override(tmp_path):
    import json

    from workers.diarization_rank import MODEL_FILES, profile_assets
    from workers.diarizen_full_worker import run_request

    embedding = tmp_path / "embedding.bin"
    for name in (*MODEL_FILES, "embedding.bin"):
        p = tmp_path / name
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(b"fixture")
    (tmp_path / "config.toml").write_text(
        "[inference.args]\nsegmentation_step=0.1\napply_median_filtering=true\n"
        "[clustering.args]\nahc_threshold=0.6\nFa=0.07\nFb=0.8\n"
    )
    profile = tmp_path / "profile.json"
    profile.write_text(
        json.dumps(
            {
                "version": 1,
                "method": "leave_one_out",
                "asset_sha256": profile_assets(tmp_path, embedding),
                "parameters": [0.075, False, 0.55, 0.07, 0.8],
            }
        )
    )
    request = {
        "protocol_version": "1.0",
        "model_path": str(tmp_path),
        "embedding_path": str(embedding),
        "selection_profile": str(profile),
        "clustering_parameters": {"Fb": 1.5},
        "preflight": True,
    }
    result = run_request(request, loader=lambda **kw: None)
    assert result["status"] == "completed"
    assert result["parameters"]["inference"]["args"] == {"segmentation_step": 0.075, "apply_median_filtering": False}
    assert result["parameters"]["clustering"]["args"] == {"ahc_threshold": 0.55, "Fa": 0.07, "Fb": 1.5}
    assert result["optimization"]["method"] == "leave_one_out"
    embedding.write_bytes(b"different asset")
    assert run_request(request, loader=lambda **kw: None)["status"] == "error"


def test_full_provenance_saves_segment_only_without_fake_alignment(tmp_path):
    from backend.schemas import ProjectScript
    from workers.parse_final_worker import _build_and_save_script

    source = tmp_path / "dialogue.wav"
    source.write_bytes(b"fixture")
    rows = clip_ranges([{"start": 0, "end": 1, "speaker": "DZ_A"}], 2)
    rows[0]["orig_text"] = "はい。"
    settings = SimpleNamespace(
        project_id="full-fixture",
        input=source,
        output_dir=tmp_path,
        mode="virtual_stage",
        target_lang="zh",
        skip_llm=True,
    )
    context = {
        "full_diarizen": True,
        "raw_segments": [{"start": 0, "end": 1, "text": "はい。", "words": []}],
        "diarization_spans": [{"start": 0, "end": 1, "speaker": "DZ_A"}],
        "parameters": {"model": {"args": {"chunk_size": 16}}},
    }
    path = _build_and_save_script(settings, 2, source, None, rows, "ja", evidence_context=context)
    result = ProjectScript.model_validate_json(path.read_text())
    assert result.segments[0].timing_source == "diarizen_full"
    assert not result.segments[0].words
    assert result.segments[0].segment_timing_needs_review
    assert result.evidence.provenance[1].parameters["activity_kind"] == "official_frame_activity"


def test_explicit_review_cannot_clear_overlap_or_low_loudness_exclusions():
    from backend.schemas import Segment, SpeechCue
    from backend.services.training_review import confirm_full_clip

    row = Segment(
        id=0,
        start=0,
        end=2,
        speaker="A",
        orig_text="Reviewed",
        timing_source="diarizen_full",
        segment_timing_needs_review=False,
        speaker_needs_review=False,
        overlap_status="clear",
        training_excluded=True,
        training_exclusion_reasons=["asr_extends_beyond_diarizen_speech"],
        speech_cue=SpeechCue(speech_start=0, speech_end=2, latest_end=2.2, rms_dbfs=-30),
    )
    confirm_full_clip(row)
    assert not row.training_excluded and row.alignment_needs_review
    row.training_excluded = True
    row.training_exclusion_reasons = ["asr_extends_beyond_diarizen_speech", "low_rms_dbfs"]
    confirm_full_clip(row)
    assert row.training_excluded and row.training_exclusion_reasons == ["low_rms_dbfs"]


def test_checkpointed_split_keeps_full_recording_labels_and_tail(tmp_path, monkeypatch):
    from backend.schemas import CinematicStems, ProjectScript
    from backend.services import dubbing_artifacts, gsv_finetune, speaker_recluster
    from workers import dubbing_steps

    source = tmp_path / "dialogue.wav"
    source.write_bytes(b"fixture")
    rows = clip_ranges(
        [
            {"start": 1, "end": 2, "speaker": "DZ_GLOBAL"},
            {"start": 8, "end": 9, "speaker": "DZ_NEXT"},
        ],
        10,
    )
    for row in rows:
        row["orig_text"] = "Hello"
    audio = pytest.importorskip("numpy").full(160000, 0.1, dtype="float32")
    context = {"full_diarizen": True}
    script = ProjectScript(
        project_id=tmp_path.name,
        parse_backend="whisperx_diarizen",
        source_lang="en",
        media={"vocals_wav": "dialogue.wav", "duration": 10},
    )
    script.media.cinematic_stems = CinematicStems(
        dialogue="dialogue.wav", singing="song.wav", music="music.wav", effects="effects.wav"
    )
    monkeypatch.setattr(dubbing_steps.config, "resolve_media_path", lambda _: source)
    monkeypatch.setattr(dubbing_steps.parser, "_stage_full_dialogue", lambda *_, **__: (audio, rows, "en", context))
    dubbing_steps.split(script.project_id, script, source, tmp_path, "cpu", None)
    script = ProjectScript.model_validate_json((tmp_path / "script.json").read_text())
    assert script.uses_full_diarizen
    assert not gsv_finetune._final_training_slices(script, "DZ_GLOBAL")
    script.segments[0].segment_timing_needs_review = False
    (training,) = gsv_finetune._final_training_slices(script, "DZ_GLOBAL")
    assert (training.start, training.end) == (1, 4)

    with pytest.raises(ValueError, match="重新运行对白切分"):
        speaker_recluster.recluster_existing_dialogue(script, source)

    monkeypatch.setattr(dubbing_artifacts.config, "WORKSPACE_DIR", tmp_path.parent)
    crops = []

    def cut(src, target, start, duration, *options):
        assert src == source and "32000" in options
        crops.append((start, duration))
        target.write_bytes(b"fixture")

    monkeypatch.setattr(dubbing_artifacts, "cut", cut)
    result = dubbing_artifacts.publish_manifest(script)
    assert crops == [(1, 3), (8, 1.25)]
    assert [row["speaker"] for row in result["clips"]] == ["DZ_GLOBAL", "DZ_NEXT"]
