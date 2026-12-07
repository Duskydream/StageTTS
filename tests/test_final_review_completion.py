from pathlib import Path
from unittest.mock import patch

from pydub import AudioSegment
from pydub.generators import Sine

from backend.schemas import CharacterConfig, EmotionRef, MediaInfo, ProjectScript, Segment, SpeechCue
from backend.services import speaker_recluster, tts_client
from backend.services.speech_loudness import sync_existing_dub_loudness


def make_line(index, speaker, **kwargs):
    start = index * 4.0
    return Segment(
        id=index, speaker=speaker, start=start, end=start + 3.0, orig_text="日本語",
        speech_cue=SpeechCue(speech_start=start + 0.05, speech_end=start + 2.8,
                             latest_end=start + 3.0, rms_dbfs=-28),
        **kwargs,
    )


def make_script(segments, **kwargs):
    return ProjectScript(project_id="demo", parse_backend="whisperx_diarizen",
                         media=MediaInfo(duration=20), segments=segments, **kwargs)


def write_tone(path: Path, dbfs=-12, milliseconds=4000):
    Sine(180).to_audio_segment(duration=milliseconds).apply_gain(dbfs).export(path, format="wav")


def test_final_route_reuses_a_single_reference_across_emotions(tmp_path):
    reference_path = tmp_path / "neutral.wav"
    other_path = tmp_path / "happy.wav"
    write_tone(reference_path)
    write_tone(other_path)
    neutral = EmotionRef(wav=str(reference_path), text="普通の声", lang="ja")
    happy = EmotionRef(wav=str(other_path), text="笑い声", lang="ja")
    role = CharacterConfig(display_name="A", emotion_refs={"neutral": neutral, "happy": happy})
    rows = [make_line(0, "A", emotion="happy"), make_line(1, "A", emotion="sad")]
    script = make_script(rows, characters={"A": role})
    with patch.object(tts_client.config, "resolve_media_path", side_effect=Path), \
         patch.object(tts_client, "automatic_reference") as auto:
        results = [tts_client._resolve_ref_for_segment(script, role, row) for row in rows]
    assert [path for _, path in results] == [other_path, reference_path]
    auto.assert_not_called()


def test_final_gpt_empty_override_preserves_emotion_sampling(tmp_path):
    from unittest.mock import Mock

    line = make_line(0, "A", emotion="sad", target_text="我一直在忍着不哭。")
    ref_path = tmp_path / "sad.wav"
    write_tone(ref_path)
    ref = EmotionRef(wav=str(ref_path), text="泣くのを我慢していました。", lang="ja")

    client = Mock()
    client.post.return_value.status_code = 200
    client.post.return_value.content = ref_path.read_bytes()

    tts_client._synthesize_single_line(
        client, line, ref, ref_path, tmp_path / "out_default.wav",
        api_url="http://engine.test", engine="gpt_sovits_v5", final_sampling={},
    )
    req_default = client.post.call_args.kwargs["json"]
    assert req_default["temperature"] == 0.94
    assert req_default["top_p"] == 0.94
    assert req_default["top_k"] == 18

    tts_client._synthesize_single_line(
        client, line, ref, ref_path, tmp_path / "out_override.wav",
        api_url="http://engine.test", engine="gpt_sovits_v5", final_sampling={"temperature": 0.72},
    )
    req_override = client.post.call_args.kwargs["json"]
    assert req_override["temperature"] == 0.72
    assert req_override["top_p"] == 0.94


def test_final_route_persists_the_auto_reference_as_neutral(tmp_path):
    reference_path = tmp_path / "candidate.wav"
    write_tone(reference_path)
    auto_ref = EmotionRef(wav=str(reference_path), text="普通の声", lang="ja")
    role = CharacterConfig(display_name="A")
    line = make_line(0, "A", emotion="angry")
    script = make_script([line], characters={"A": role})
    with patch.object(tts_client.config, "resolve_media_path", side_effect=Path), \
         patch.object(tts_client, "automatic_reference", return_value=auto_ref) as auto:
        assert tts_client._resolve_ref_for_segment(script, role, line)[1] == reference_path
        assert role.emotion_refs["neutral"] == auto_ref
        assert tts_client._resolve_ref_for_segment(script, role, line)[1] == reference_path
    auto.assert_called_once()


def test_recluster_keeps_manual_reviews_and_unchanged_group_names(tmp_path):
    audio = tmp_path / "dialogue.wav"
    audio.touch()
    script = make_script([
        make_line(0, "A", speaker_reviewed_by_user=True, tts_wav="fixed.wav", status="ready"),
        make_line(1, "A", tts_wav="old.wav", status="ready"),
        make_line(2, "B", tts_wav="unchanged.wav", status="ready"),
        make_line(3, "C", overlap_status="detected"),
    ], characters={key: CharacterConfig(display_name=key, gpt_weights=f"{key}.ckpt") for key in "ABC"})
    script.media.output_video = "mixed.mp4"
    original_bounds = [(row.start, row.end, row.speech_cue.model_dump()) for row in script.segments]
    with patch.object(speaker_recluster, "_prepare_gpu_for_parse"), \
         patch.object(speaker_recluster, "read_gpu_memory", return_value=[]), \
         patch.object(speaker_recluster, "run_speaker_job", return_value={
             "dialogue_assignments": [
                 {"id": 0, "speaker": "new1"}, {"id": 1, "speaker": "new2"},
                 {"id": 2, "speaker": "new3"}, {"id": 3, "speaker": "new2"},
             ],
         }) as worker:
        assert speaker_recluster.recluster_existing_dialogue(script, audio) == 2
    assert [unit["id"] for unit in worker.call_args.args[1]["dialogue_units"]] == [0, 1, 2, 3]
    manual, moved, same, overlap = script.segments
    assert (manual.speaker, manual.tts_wav) == ("A", "fixed.wav")
    assert (same.speaker, same.tts_wav) == ("B", "unchanged.wav")
    assert moved.speaker == overlap.speaker == "new2"
    assert moved.tts_wav is None and script.characters[moved.speaker].gpt_weights is None
    assert overlap.training_excluded and overlap.speaker_fallback_reason == "source_overlap"
    assert script.media.output_video is None
    assert [(row.start, row.end, row.speech_cue.model_dump()) for row in script.segments] == original_bounds


def test_matching_existing_audio_publishes_a_new_file_once(tmp_path):
    directory = tmp_path / "demo" / "tts"
    directory.mkdir(parents=True)
    original = directory / "seg_0000.wav"
    write_tone(original)
    original_bytes = original.read_bytes()
    line = make_line(0, "A", status="ready", tts_wav="/workspace/demo/tts/seg_0000.wav")
    script = make_script([line])
    script.media.output_video = "previous.mp4"
    with patch.object(tts_client.config, "WORKSPACE_DIR", tmp_path):
        sync_existing_dub_loudness(script)
        rendered = tts_client.config.resolve_media_path(line.tts_wav)
        assert abs(AudioSegment.from_wav(rendered).dBFS + 28) < 0.15
        assert line.tts_source_rms_dbfs == -28
        assert script.media.output_video is None
        sync_existing_dub_loudness(script)
        assert len(list(directory.glob("*.wav"))) == 2
    assert original.read_bytes() == original_bytes
