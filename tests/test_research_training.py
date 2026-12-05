import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from workers.emilia_runner import apply_diarizen_override, apply_filter_overrides
from workers.emilia_segments import exclusive_turns, pad_exported_tails
from workers.research_training import character_for_clip, load_config, overlap_windows, prepare_dataset


def turn(speaker, start, end, needs_review=False):
    return {"speaker": speaker, "start": start, "end": end, "speaker_needs_review": needs_review}


def test_emilia_diarizer_override_removes_token_gate_and_keeps_processing():
    source = '''from pyannote.audio import Pipeline
def main_process():
    speakerdia = speaker_diarization(audio)
    vad_list = vad.vad(speakerdia, audio)
if __name__ == "__main__":
    if not cfg["huggingface_token"].startswith("hf"):
        raise ValueError("token")
    dia_pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1")
    dia_pipeline.to(device)
    asr_model = load_asr()
'''
    result = apply_diarizen_override(source)
    compile(result, "fixture", "exec")
    assert "huggingface_token" not in result
    assert "Pipeline.from_pretrained" not in result
    assert "dia_pipeline = stage_tts_diarizen_pipeline" in result
    assert "asr_model = load_asr()" in result
    assert "save_report(save_path)" in result
    with pytest.raises(ValueError, match="Unexpected Emilia"):
        apply_diarizen_override("changed upstream")


def test_emilia_overrides_apply_before_asr_and_during_final_filter():
    source = (
        "MIN_SEGMENT_LENGTH = 3  # min segment length in seconds\n"
        "calculate_audio_stats(mos_list)\n"
        "    filtered_segment = len(filtered_audio_stats)\n"
    )
    adjusted = apply_filter_overrides(source, 2.0, 2.6)

    assert "MIN_SEGMENT_LENGTH = 2.0" in adjusted
    assert "calculate_audio_stats(mos_list, min_duration=2.0, min_dnsmos=2.6)" in adjusted
    assert "if not all_audio_stats:\n        return []" in adjusted
    with pytest.raises(ValueError, match="Unexpected Emilia CLI source"):
        apply_filter_overrides("calculate_audio_stats(mos_list)", 2.0, 2.6)


def test_exclusive_turns_retains_short_turn_and_removes_shared_audio():
    timeline = [turn("A", 0, 1), turn("B", 0.8, 1.15), turn("A", 1.15, 1.5)]

    assert exclusive_turns(timeline) == [(0, 0.8, "A"), (1, 1.15, "B"), (1.15, 1.5, "A")]


def test_exported_tails_can_overlap_a_neighbor_without_changing_speech_times():
    speech = [turn("A", 0, 1), turn("B", 1, 1.95)]
    exported = pad_exported_tails(speech, duration=2, tail_ms=150)

    assert [clip["end"] for clip in exported] == [1.15, 2]
    assert [clip["speech_end"] for clip in exported] == [1, 1.95]
    assert speech[0]["end"] == 1


def test_overlap_context_does_not_cross_a_third_role():
    timeline = [turn("C", 0, 2), turn("A", 2, 4), turn("B", 3, 6), turn("D", 5, 7)]
    assert overlap_windows(timeline[:3], 7) == [
        {"start": 2, "end": 5.5, "overlap_start": 3, "overlap_end": 4, "candidate_characters": ["A", "B"]},
    ]
    assert overlap_windows(timeline, 7)[0]["end"] == 5
    assert not overlap_windows([turn("A", 2, 4, True), turn("B", 3, 6)], 7)
    assert character_for_clip([turn("A", 2, 4)], 1, 4) is None
    assert character_for_clip([turn("A", 2, 4)], 2, 4) == "A"


def test_toolchain_keeps_venv_python_link(tmp_path):
    env = tmp_path / "venv"
    env.mkdir()
    python = env / "python"
    try:
        python.symlink_to(sys.executable)
    except OSError as exc:
        pytest.skip(f"Symbolic links are unavailable: {exc}")
    config = tmp_path / "toolchain.json"
    config.write_text(json.dumps({"feature_python": "venv/python"}), encoding="utf-8")
    assert load_config(config)["feature_python"] == str(python)


def test_prepare_preserves_native_clips_and_links_model_features(tmp_path):
    original = tmp_path / "input.wav"
    original.write_bytes(b"source audio fixture")
    overlap = tmp_path / "overlap.wav"
    overlap.touch()
    output = tmp_path / "corpus"
    stages = []

    def model_job(_config, stage, job):
        stages.append(stage)
        assert stage == "features"
        for clip in job["clips"]:
            assert Path(clip["audio"]).is_file()
            Path(clip["features"]).touch()

    def emilia(_config, inputs, filters):
        assert filters["min_clip_seconds"] == 2.0
        assert filters["min_dnsmos"] == 2.6
        assert "turn_boundaries" not in filters
        stages.append("emilia")
        assert (inputs / "original.wav").read_bytes() == original.read_bytes()
        for source in inputs.glob("*.wav"):
            target = inputs.with_name("emilia_processed") / source.stem
            target.mkdir(parents=True)
            (target / f"{source.stem}.json").write_text(json.dumps([
                {"start": 0, "end": 4, "text": "大丈夫。", "language": "ja", "dnsmos": 3.7},
                {"start": 4.1, "end": 8, "text": "重疊", "language": "ja", "dnsmos": 3.7},
                {"start": 8.1, "end": 10, "text": "小さな声", "language": "ja", "dnsmos": 3.7},
            ]), encoding="utf-8")
            (target / f"{source.stem}_0.mp3").touch()
            (target / f"{source.stem}_1.mp3").touch()
            (target / f"{source.stem}_2.mp3").touch()

    with (
        patch("workers.research_training.validate_emilia"),
        patch("workers.overlap_scan.scan_speaker_activity", return_value=[
            {"start": 0, "end": 11, "speaker": "A"}, {"start": 5, "end": 6, "speaker": "B"},
        ]),
        patch("workers.research_training.measure_training_audio", side_effect=[-45.0, -51.0]),
        patch("workers.research_training.run_job", side_effect=model_job),
        patch("workers.research_training.run_emilia", side_effect=emilia),
    ):
        prepare_dataset({}, output, original, None, [overlap],
                        emilia_filter={"fine_turns": True, "min_clip_seconds": 2.0, "min_dnsmos": 2.6})

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert stages == ["emilia", "features"]
    assert manifest["emilia_filter"] == {
        "fine_turns": True, "min_clip_seconds": 2.0, "min_dnsmos": 2.6,
    }
    assert not (output / "subtitle-boundaries.json").exists()
    assert [row["text"] for row in manifest["clips"]] == ["大丈夫。"]
    assert len(list((output / "emilia_processed").rglob("*.mp3"))) == 1
    for clip in manifest["clips"]:
        assert clip["character_id"] is None
        assert (output / clip["audio"]).is_file()
        assert (output / clip["features"]).is_file()


def test_voice_corpus_uses_scoped_speaker_ids_without_feature_models(tmp_path):
    from argparse import Namespace

    from workers.research_voice_corpus import build_voice_corpus

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    rows = []
    for i, (source, speaker) in enumerate([("one", "UNKNOWN"), ("one", "A"), ("one", "A"), ("two", "A"),
                                           ("two", "A")]):
        audio = corpus / f"{i}.wav"
        audio.touch()
        rows.append({"audio": audio.name, "start": 0, "end": 4, "speaker": speaker,
                     "text": "はい。", "language": "ja", "rms_dbfs": -60 if i == 4 else -30,
                     "provenance": {"source": source, "origin": "original"}})
    (corpus / "manifest.json").write_text(json.dumps({"clips": rows}), encoding="utf-8")
    output = tmp_path / "voices"
    args = Namespace(corpus=corpus, output=output, min_clips=1, min_seconds=1,
                     min_clip_seconds=1, max_clip_seconds=10)

    def ffmpeg(command, **kwargs):
        Path(command[-1]).touch()

    with patch("workers.research_voice_corpus.subprocess.run", side_effect=ffmpeg):
        build_voice_corpus(args)
    report = json.loads((output / "voices.json").read_text(encoding="utf-8"))
    assert report["group_by"] == "speaker"
    assert [[clip["row"] for clip in voice["clips"]] for voice in report["voices"]] == [[1, 2], [3]]
    for voice in report["voices"]:
        labels = (output / "training-candidates" / voice["voice"] / "labels.list").read_text(encoding="utf-8")
        assert "|ja|はい。" in labels
        assert all("similarity" not in clip for clip in voice["clips"])
