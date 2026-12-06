"""Mock-only M1 parse snapshot regression tests; no model or user project loads."""
import copy
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from backend.schemas import ProjectScript
from workers import parse_final_worker as parse_worker


class ParseEvidenceTest(unittest.TestCase):
    def setUp(self):
        patch.object(parse_worker, "_release_cuda_memory").start()
        self.addCleanup(patch.stopall)

    def test_snapshot_precedes_mutating_word_assignment_and_preserves_overlap(self):
        raw = {"segments": [{"start": 0, "end": 2, "text": "Hello there.", "words": [
            {"word": "Hello", "start": 0, "end": 1, "score": 0.73},
            {"word": "there.", "start": 1, "end": 2}]}]}
        original = copy.deepcopy(raw)
        rows = [{"start": 0, "end": 2, "speaker": "A"}, {"start": 0.5, "end": 1.5, "speaker": "B"}]
        context = {}
        result = {"diarization_spans": rows, "dialogue_assignments": [{"id": 0, "speaker": "A"}],
                  "model_revision": "fixture", "source_audio_sha256": "fixture"}
        with tempfile.TemporaryDirectory() as temporary, \
             patch("workers.speaker_pipeline.run_speaker_job", return_value=result):
            audio = Path(temporary) / "dialogue.wav"
            segments = parse_worker._stage_diarize(audio, raw, "cpu", False, context)
        self.assertEqual(raw, original)
        self.assertEqual(context["raw_segments"], original["segments"])
        self.assertEqual(context["diarization_spans"], rows)
        self.assertEqual(context["exclusive_spans"], [])
        self.assertTrue(segments[0]["speaker_needs_review"])
        self.assertEqual(segments[0]["speaker_fallback_reason"], "overlapping_speaker_activity")
        self.assertNotIn("speaker", context["raw_segments"][0]["words"][0])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vocals = root / "source.wav"
            vocals.write_bytes(b"immutable-source-fixture")
            args = Namespace(project_id="evidence", input=vocals, output_dir=root,
                             mode="video_dubbing", target_lang="zh", skip_llm=True, whisper_model="fixture")
            saved = parse_worker._build_and_save_script(args, 2, vocals, None, segments, "en",
                                                        evidence_context=context)
            script = ProjectScript.model_validate_json(saved.read_text(encoding="utf-8"))
            evidence = script.evidence
            self.assertTrue(evidence.source_id.startswith("sha256:"))
            self.assertEqual(len(evidence.diarization_spans), 2)
            self.assertEqual({turn.speaker for turn in evidence.source_turns}, {"A", "B"})
            self.assertEqual({c.speaker for c in evidence.source_tokens[0].speaker_candidates}, {"A", "B"})
            self.assertTrue(evidence.source_tokens[0].review.needs_review)
            self.assertEqual(evidence.source_tokens[0].review.score, 0.73)
            self.assertTrue(script.segments[0].source_token_ids)
            self.assertTrue(script.segments[0].source_turn_ids)
            self.assertTrue(script.segments[0].translation_unit_ids)
            self.assertTrue(script.segments[0].performance_unit_ids)
            before = evidence.model_dump()
            script.segments[0].target_text = "你好。"
            script.segments[0].tts_wav = "new.wav"
            self.assertEqual(script.evidence.model_dump(), before)
            self.assertEqual(json.loads(saved.read_text(encoding="utf-8"))["evidence"]["exclusive_spans"], [])

    def test_skipped_diarization_snapshot_is_unknown_not_stale_asr_speaker(self):
        raw = {"segments": [{"start": 0, "end": 1, "text": "Wait.", "speaker": "stale",
                             "words": [{"word": "Wait.", "start": 0, "end": 1, "speaker": "stale"}]}]}
        context = {}
        segments = parse_worker._stage_diarize(None, raw, "cpu", True, context)
        self.assertEqual(context["fallback_reason"], "diarization_skipped")
        self.assertEqual(context["raw_segments"], raw["segments"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vocals = root / "source.wav"
            vocals.write_bytes(b"fixture")
            args = Namespace(project_id="unknown-evidence", input=vocals, output_dir=root,
                             mode="video_dubbing", target_lang="zh", skip_llm=True)
            saved = parse_worker._build_and_save_script(args, 1, vocals, None, segments, "en",
                                                        evidence_context=context)
            script = ProjectScript.model_validate_json(saved.read_text(encoding="utf-8"))
            self.assertEqual(script.evidence.diarization_spans, [])
            self.assertIn("diarization_skipped", script.evidence.review_reasons)
            self.assertEqual(script.evidence.source_tokens[0].speaker_candidates, [])
            self.assertIsNone(script.evidence.source_turns[0].speaker)
            self.assertEqual(script.segments[0].speaker, "UNKNOWN")
            self.assertEqual(script.segments[0].speaker_fallback_reason, "diarization_skipped")

    def test_production_pipeline_passes_saved_parameters_to_full_diarizen(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.wav"
            source.touch()
            output = root / "output"
            output.mkdir()
            script = ProjectScript(project_id="mock-pipeline", media={"duration": 1}, model_parameters={
                "banquet_hop_seconds": 0.5, "asr_vad_threshold": 0.62,
                "asr_recheck_vad_threshold": 0.84, "diarizen_fb": 0.41,
            })
            (output / "script.json").write_text(script.model_dump_json())
            args = Namespace(project_id=script.project_id, input=source, output_dir=output,
                             device="cpu", source_lang="ja", skip_diarization=False)
            context = {"full_diarizen": True}
            with patch("workers.speaker_pipeline.run_full_speaker_job") as preflight, \
                 patch.object(parse_worker, "_resolve_device", return_value="cpu"), \
                 patch.object(parse_worker, "_extract_wav_and_probe", return_value=1), \
                 patch.object(parse_worker, "_stage_banquet") as banquet, \
                 patch.object(parse_worker, "_finish_four_stems", side_effect=lambda folder, pid: (folder / "dialogue.wav", folder / "bgm.wav", None)), \
                 patch.object(parse_worker, "_stage_full_dialogue", return_value=(None, [], "ja", context)) as full, \
                 patch.object(parse_worker, "_stage_whisperx_asr_align") as legacy, \
                 patch.object(parse_worker, "_build_and_save_script", return_value=output / "script.json") as save, \
                 patch.object(parse_worker, "_cleanup_stale_cinematic_dirs"):
                parse_worker.run_pipeline(args)
            self.assertEqual(banquet.call_args.kwargs["hop_seconds"], 0.5)
            self.assertEqual(full.call_args.args[2].diarizen_fb, 0.41)
            self.assertEqual(full.call_args.kwargs["source_lang"], "ja")
            self.assertEqual(preflight.call_args.args[1]["clustering_parameters"], {"Fb": 0.41})
            self.assertTrue(preflight.call_args.kwargs["preflight"])
            legacy.assert_not_called()
            self.assertEqual(save.call_args.kwargs["detected_lang"], "ja")
            self.assertIs(context, save.call_args.kwargs["evidence_context"])

    def test_same_source_reparse_preserves_only_unambiguous_human_assignments(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.wav"
            source.write_bytes(b"fixture")
            args = Namespace(project_id="review", input=source, output_dir=root,
                             mode="video_dubbing", target_lang="zh", skip_llm=True)
            row = {"id": 0, "start": 0.2, "end": 1.5, "orig_text": "Hello.", "speaker": "A"}
            path = parse_worker._build_and_save_script(args, 4, source, None, [dict(row)], "en",
                                                      evidence_context={})
            saved = ProjectScript.model_validate_json(path.read_text(encoding="utf-8"))
            saved.segments[0].speaker_reviewed_by_user = True
            path.write_text(saved.model_dump_json(), encoding="utf-8")
            changed = {**row, "speaker": "B", "id": 4, "start": 0.26, "end": 1.56}
            repeated = {**row, "speaker": "B", "id": 6, "start": 2, "end": 3}
            parse_worker._build_and_save_script(args, 4, source, None, [changed, repeated], "en",
                                             evidence_context={})
            parsed = ProjectScript.model_validate_json(path.read_text(encoding="utf-8"))
            first, second = parsed.segments
            self.assertEqual(first.id, 4)
            self.assertEqual(first.speaker, "A")
            self.assertTrue(first.speaker_reviewed_by_user)
            self.assertEqual(second.speaker, "B")
            self.assertIsNone(second.speaker_reviewed_by_user)


if __name__ == "__main__":
    unittest.main()
