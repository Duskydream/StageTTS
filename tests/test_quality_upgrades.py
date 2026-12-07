"""Regression tests for the quality-upgrade pass: re-refine, silence compression,
effective-window duration QA, tail-slack floor, speaker verification, metrics."""
from __future__ import annotations

import json
import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import config
from backend.main import app
from backend.schemas import CharacterConfig, EmotionRef, MediaInfo, ProjectScript, Segment
from backend.services import synthesis, tts_client
from backend.services.evidence import build_source_evidence
from workers.moss_segmentation import (
    detect_chained_timestamps,
    refine_moss_segments,
)


def _write_blocks(path: Path, blocks: list[tuple[float, float, float]], total: float, rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(total * rate))
    buf = [0] * n
    for start, end, amp in blocks:
        for i in range(int(start * rate), min(n, int(end * rate))):
            buf[i] = int(amp * 32767 * math.sin(2 * math.pi * 300 * i / rate))
    with wave.open(str(path), "wb") as wf:
        wf.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wf.writeframes(struct.pack(f"<{n}h", *buf))


class TailTrimAndChainedTest(unittest.TestCase):
    def test_trailing_silence_is_reclaimed(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "v.wav"
            # speech 0.2..4.0 then 3s of dead silence inside a 0..7 slot
            _write_blocks(wav, [(0.2, 4.0, 0.3)], 7.0)
            raw = [dict(start=0.0, end=7.0, orig_text="一句话而已。", speaker="A", words=[])]
            out = refine_moss_segments(raw, wav)
            self.assertEqual(len(out), 1)
            self.assertLess(out[0]["end"], 4.5)
            self.assertGreater(out[0]["end"], 3.8)

    def test_chained_timestamps_detected_and_flagged(self):
        segs = [dict(start=i * 5.0, end=(i + 1) * 5.0, orig_text="话", speaker="A") for i in range(8)]
        self.assertTrue(detect_chained_timestamps(segs))
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "v.wav"
            _write_blocks(wav, [(i * 5 + 0.2, i * 5 + 3.0, 0.3) for i in range(8)], 40.0)
            out = refine_moss_segments(segs, wav)
            self.assertTrue(all("moss_chained_timestamps_acoustic_refit" in s["boundary_review_reasons"] for s in out))
            self.assertTrue(all(s["end"] - s["start"] < 4.0 for s in out))

    def test_unpunctured_long_segment_splits_at_valley_with_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "v.wav"
            _write_blocks(wav, [(0.2, 6.0, 0.3), (8.5, 15.5, 0.3)], 16.0)
            text = "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろ"
            raw = [dict(start=0.0, end=16.0, orig_text=text, speaker="A", words=[])]
            out = refine_moss_segments(raw, wav)
            self.assertEqual(len(out), 2)
            self.assertTrue(all("unpunctured_valley_split" in s["boundary_review_reasons"] for s in out))
            self.assertEqual("".join(s["orig_text"] for s in out), text)


class SilenceCompressionTest(unittest.TestCase):
    def test_internal_silence_compressed(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "t.wav"
            _write_blocks(wav, [(0.1, 2.0, 0.3), (4.5, 6.0, 0.3)], 6.2, rate=32000)
            removed = tts_client.compress_internal_silence(wav)
            self.assertGreater(removed, 1.5)
            with wave.open(str(wav), "rb") as wf:
                dur = wf.getnframes() / wf.getframerate()
            self.assertLess(dur, 4.5)

    def test_short_pause_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "t.wav"
            _write_blocks(wav, [(0.1, 2.0, 0.3), (2.5, 4.0, 0.3)], 4.2, rate=32000)
            self.assertEqual(tts_client.compress_internal_silence(wav), 0.0)

    def test_metrics_include_internal_silence(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "t.wav"
            _write_blocks(wav, [(0.1, 2.0, 0.3), (4.5, 6.0, 0.3)], 6.2, rate=32000)
            lead, tail, active, internal = tts_client.wav_edge_activity_metrics(wav)
            self.assertGreater(internal, 2.0)
            self.assertLess(lead, 0.3)

    def test_low_level_breath_noise_not_counted_as_speech(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "b.wav"
            # 0..0.8s 低电平呼吸噪声（-38dBFS，高于绝对门限但低于峰值6%），
            # 1.0..3.0s 正常语音：相对门限应把呼吸段判为静音并剪掉。
            _write_blocks(wav, [(0.0, 0.8, 0.012), (1.0, 3.0, 0.3)], 3.2, rate=32000)
            lead, _, _, _ = tts_client.wav_edge_activity_metrics(wav)
            self.assertGreater(lead, 0.7)  # 测量口径确认呼吸段是「静音」
            raw = wav.read_bytes()
            trimmed = tts_client._trim_runaway_edge_silence(raw)
            self.assertNotEqual(trimmed, raw)
            lead2, _, _, _ = tts_client.wav_edge_activity_metrics(wav)  # 原文件未动
            self.assertGreater(lead2, 0.7)
            wav.write_bytes(trimmed)
            lead3, _, _, _ = tts_client.wav_edge_activity_metrics(wav)
            self.assertLess(lead3, 0.3)


class DurationQATest(unittest.TestCase):
    def _seg(self, slot=10.0, actual=6.0, **kw):
        return Segment(id=1, start=0.0, end=slot, speaker="A", actual_duration=actual,
                       target_text="x", status="ready", **kw)

    def test_speech_window_avoids_false_underflow(self):
        seg = self._seg(slot=10.0, actual=6.0)
        # full slot says too_short; real speech window (0..6.5, active 6.0s) says fine
        self.assertIsNotNone(synthesis._check_duration(seg))
        self.assertIsNone(synthesis._check_duration(seg, speech_window=(0.0, 6.5, 6.0)))

    def test_short_slot_skips_reflection(self):
        seg = self._seg(slot=0.6, actual=1.5)
        check = synthesis._check_duration(seg, tail_slack=0.25)
        self.assertIsNotNone(check)
        self.assertFalse(check.needs_reflection)
        self.assertIsNone(synthesis._check_duration(self._seg(slot=0.6, actual=0.8), tail_slack=0.25))

    def test_tail_slack_floor_for_short_slots(self):
        ordered = [self._seg(slot=0.6, actual=0.8), Segment(id=2, start=5.0, end=6.0, speaker="A")]
        slacks = synthesis.compute_tail_slack_map(ordered, 10.0)
        self.assertGreaterEqual(slacks[1], 0.24)

    def _run_fill(self, seg, window, slot, *, measured):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "seg.wav"
            wav.write_bytes(b"OLD")
            adjusted = Path(tmp) / "adjusted.wav"
            adjusted.write_bytes(b"NEW")
            seg.tts_wav = str(wav)
            with (
                patch.object(synthesis.config, "resolve_media_path", return_value=wav),
                patch.object(synthesis, "apply_gentle_tempo", return_value=adjusted) as tempo,
                patch.object(synthesis, "measure_wav_duration", return_value=measured),
            ):
                synthesis._fill_speech_span(seg, window, slot)
            return tempo, wav.read_bytes() == b"NEW"

    def test_fill_speech_span_slows_front_loaded_dub(self):
        seg = self._seg(slot=8.5, actual=4.47)
        tempo, written = self._run_fill(seg, (0.0, 8.5, 5.13), 8.5, measured=5.08)
        self.assertTrue(written)
        self.assertAlmostEqual(tempo.call_args.args[1], config.MIN_GENTLE_SPEED, places=3)
        self.assertEqual(seg.actual_duration, 5.08)
        self.assertAlmostEqual(seg.applied_speed_factor, config.MIN_GENTLE_SPEED, places=3)

    def test_fill_speech_span_targets_span_not_active_seconds(self):
        # 源区间 6.5s、真实发声 6.0s：旧的欠长判定认为已填满，新贴合仍应铺满区间。
        seg = self._seg(slot=6.5, actual=6.0)
        self.assertIsNone(synthesis._check_duration(seg, speech_window=(0.0, 6.5, 6.0)))
        tempo, written = self._run_fill(seg, (0.0, 6.5, 6.0), 6.5, measured=6.3)
        self.assertTrue(written)
        self.assertAlmostEqual(tempo.call_args.args[1], 0.952, places=3)

    def test_fill_speech_span_keeps_cumulative_cap(self):
        seg = self._seg(slot=8.5, actual=4.47, applied_speed_factor=1.15)
        tempo, _ = self._run_fill(seg, (0.0, 8.5, 5.13), 8.5, measured=5.85)
        self.assertAlmostEqual(tempo.call_args.args[1], round(config.MIN_GENTLE_SPEED / 1.15, 3), places=3)
        self.assertAlmostEqual(seg.applied_speed_factor, config.MIN_GENTLE_SPEED, places=2)

    def test_fill_speech_span_skips_sparse_source(self):
        seg = self._seg(slot=8.8, actual=3.9)
        tempo, written = self._run_fill(seg, (0.0, 8.53, 3.0), 8.8, measured=5.0)
        tempo.assert_not_called()
        self.assertFalse(written)

    def test_fill_speech_span_respects_user_choices(self):
        for kwargs in ({"speed_factor": 1.06}, {"keep_original": True}):
            with self.subTest(**kwargs):
                seg = self._seg(slot=8.5, actual=4.47, **kwargs)
                tempo, _ = self._run_fill(seg, (0.0, 8.5, 5.13), 8.5, measured=5.08)
                tempo.assert_not_called()

    def test_fill_speech_span_noop_when_already_filled(self):
        seg = self._seg(slot=8.5, actual=8.4)
        tempo, _ = self._run_fill(seg, (0.0, 8.5, 8.0), 8.5, measured=8.4)
        tempo.assert_not_called()
        self.assertIsNone(seg.applied_speed_factor)


class ReRefineApiTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        patcher = patch.object(config, "WORKSPACE_DIR", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.project = self.root / "reref"
        self.project.mkdir()
        _write_blocks(self.project / "vocals.wav", [(0.2, 6.0, 0.3), (8.5, 15.5, 0.3)], 16.0, rate=32000)
        text = "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろ"
        self.script = ProjectScript(
            project_id="reref", source_lang="ja",
            media=MediaInfo(duration=16.0, vocals_wav="/workspace/reref/vocals.wav"),
            characters={"A": CharacterConfig(display_name="A")},
            segments=[Segment(id=0, start=0.0, end=16.0, speaker="A", orig_text=text,
                              target_text="这是一段很长的中文译文用来测试按比例切分 carry over 的效果。",
                              target_lang="zh", alignment_granularity="segment",
                              timing_source="moss_joint_generated")],
        )
        self.script.evidence = build_source_evidence(
            [dict(start=0.0, end=16.0, text=text, words=[])],
            [dict(start=0.0, end=16.0, speaker="A")],
            self.script.segments, source_id="sha256:test",
        )
        (self.project / "script.json").write_text(self.script.model_dump_json(), encoding="utf-8")
        self.client = TestClient(app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def test_re_refine_splits_and_carries_translation(self):
        res = self.client.post("/api/projects/reref/re-refine", json={})
        self.assertEqual(res.status_code, 200, res.text)
        data = res.json()
        self.assertEqual(data["before_count"], 1)
        self.assertGreaterEqual(data["after_count"], 2)
        segs = data["script"]["segments"]
        self.assertTrue(all(s["end"] - s["start"] <= 14.0 for s in segs))
        self.assertTrue(all(s["target_text"] for s in segs))
        self.assertTrue(all(s["status"] == "pending" for s in segs))

    def test_dry_run_does_not_write(self):
        before = (self.project / "script.json").read_text(encoding="utf-8")
        res = self.client.post("/api/projects/reref/re-refine", json={"dry_run": True})
        self.assertEqual(res.status_code, 200)
        self.assertEqual((self.project / "script.json").read_text(encoding="utf-8"), before)

    def test_re_refine_merges_joins_translations_invalidates_audio_and_links_evidence(self):
        proj = self.root / "reref_merge"
        (proj / "tts").mkdir(parents=True)
        _write_blocks(proj / "vocals.wav", [(0.15, 3.9, 0.3), (4.0, 5.9, 0.3)], 6.5, rate=32000)
        _write_blocks(proj / "tts" / "0.wav", [(0.1, 1.5, 0.3)], 1.6, rate=32000)
        _write_blocks(proj / "tts" / "1.wav", [(0.1, 1.5, 0.3)], 1.6, rate=32000)
        segs = [
            Segment(
                id=0, start=0.1, end=3.95, speaker="A",
                orig_text="The limit is 400 milligrams, so don't drink",
                target_text="上限是400毫克，所以别喝",
                target_lang="zh", status="ready",
                tts_wav="/workspace/reref_merge/tts/0.wav", actual_duration=1.6,
                alignment_granularity="segment", timing_source="moss_joint_generated",
            ),
            Segment(
                id=1, start=3.95, end=6.0, speaker="A",
                orig_text="more than four cups of coffee.",
                target_text="超过四杯咖啡。",
                target_lang="zh", status="ready",
                tts_wav="/workspace/reref_merge/tts/1.wav", actual_duration=1.6,
                alignment_granularity="segment", timing_source="moss_joint_generated",
            ),
        ]
        script = ProjectScript(
            project_id="reref_merge", source_lang="en",
            media=MediaInfo(duration=6.5, vocals_wav="/workspace/reref_merge/vocals.wav"),
            characters={"A": CharacterConfig(display_name="A")},
            segments=segs,
        )
        script.evidence = build_source_evidence(
            [
                dict(start=0.1, end=3.95, text=segs[0].orig_text, words=[]),
                dict(start=3.95, end=6.0, text=segs[1].orig_text, words=[]),
            ],
            [dict(start=0.1, end=3.95, speaker="A"), dict(start=3.95, end=6.0, speaker="A")],
            segs, source_id="sha256:merge",
        )
        expected_tokens = list(script.evidence.source_utterances[0].source_token_ids) + list(
            script.evidence.source_utterances[1].source_token_ids
        )
        (proj / "script.json").write_text(script.model_dump_json(), encoding="utf-8")

        res = self.client.post("/api/projects/reref_merge/re-refine", json={})
        self.assertEqual(res.status_code, 200, res.text)
        data = res.json()
        self.assertEqual(data["before_count"], 2)
        self.assertEqual(data["after_count"], 1)
        merged = data["script"]["segments"][0]
        self.assertEqual(
            merged["orig_text"],
            "The limit is 400 milligrams, so don't drink more than four cups of coffee.",
        )
        self.assertEqual(merged["target_text"], "上限是400毫克，所以别喝超过四杯咖啡。")
        self.assertEqual(merged["status"], "pending")
        self.assertIsNone(merged["tts_wav"])
        self.assertEqual(merged["source_token_ids"], expected_tokens)


class MossMergeRulesTest(unittest.TestCase):
    def test_mid_sentence_english_split_merges_regardless_of_duration(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "v.wav"
            _write_blocks(wav, [(0.1, 3.4, 0.3), (3.45, 5.9, 0.3)], 6.5)
            raw = [
                dict(start=0.05, end=3.45, orig_text="So don't drink", speaker="A", words=[]),
                dict(start=3.45, end=6.0, orig_text="more than four cups of regular coffee.", speaker="A", words=[]),
            ]
            out = refine_moss_segments(raw, wav)
            self.assertEqual(len(out), 1)
            self.assertEqual(out[0]["orig_text"], "So don't drink more than four cups of regular coffee.")

    def test_tight_short_complete_english_sentences_merge_with_spaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "v.wav"
            _write_blocks(wav, [(0.1, 1.0, 0.3), (1.05, 2.0, 0.3), (2.05, 4.4, 0.3)], 5.0)
            raw = [
                dict(start=0.05, end=1.05, orig_text="Not worth it.", speaker="A", words=[]),
                dict(start=1.05, end=2.05, orig_text="B B was good.", speaker="A", words=[]),
                dict(start=2.05, end=4.45, orig_text="He was just gonna need some coffee.", speaker="A", words=[]),
            ]
            out = refine_moss_segments(raw, wav)
            self.assertEqual(len(out), 1)
            self.assertEqual(
                out[0]["orig_text"],
                "Not worth it. B B was good. He was just gonna need some coffee.",
            )

    def test_different_speaker_or_large_gap_does_not_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "v.wav"
            _write_blocks(wav, [(0.1, 2.5, 0.3), (2.6, 4.8, 0.3), (5.8, 8.0, 0.3)], 8.5)
            raw = [
                dict(start=0.05, end=2.55, orig_text="First clause without period", speaker="A", words=[]),
                dict(start=2.55, end=4.85, orig_text="answered by someone else", speaker="B", words=[]),
                dict(start=5.75, end=8.05, orig_text="after a long pause.", speaker="B", words=[]),
            ]
            out = refine_moss_segments(raw, wav)
            self.assertEqual(len(out), 3)


class SpeakerVerifyTest(unittest.TestCase):
    def test_verify_with_injected_embeddings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(config, "WORKSPACE_DIR", root):
                project = root / "sv"
                project.mkdir()
                _write_blocks(project / "vocals.wav", [(i * 6 + 0.2, i * 6 + 5.0, 0.3) for i in range(4)], 24.0, rate=32000)
                segments = [
                    Segment(id=i, start=i * 6.0, end=i * 6 + 5.5, speaker="A" if i < 3 else "B",
                            orig_text="话", speaker_needs_review=False, segment_timing_needs_review=False)
                    for i in range(4)
                ]
                script = ProjectScript(
                    project_id="sv", media=MediaInfo(duration=24.0, vocals_wav="/workspace/sv/vocals.wav"),
                    characters={"A": CharacterConfig(display_name="A"), "B": CharacterConfig(display_name="B")},
                    segments=segments,
                )
                (project / "script.json").write_text(script.model_dump_json(), encoding="utf-8")

                def fake_embeddings(items):
                    out = {}
                    for item in items:
                        # seg 3 belongs to B but embeds like A -> suspicious
                        if item["id"] == "seg:3":
                            out[item["id"]] = [1.0, 0.0]
                        elif ":B" in item["id"]:
                            out[item["id"]] = [0.0, 1.0]
                        else:
                            out[item["id"]] = [1.0, 0.0]
                    return out

                from backend.services.speaker_verification import verify_project_speakers

                res = verify_project_speakers("sv", embed_runner=fake_embeddings)
                self.assertEqual(res.status, "ok")
                flagged = [s for s in res.segments if s.suspicious]
                self.assertIn(3, [s.segment_id for s in flagged])
                self.assertIn(3, res.marked_review_ids)


class MetricsApiTest(unittest.TestCase):
    def test_metrics_endpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(config, "WORKSPACE_DIR", root):
                project = root / "m"
                (project / "tts").mkdir(parents=True)
                _write_blocks(project / "tts" / "s.wav", [(0.1, 1.0, 0.3)], 1.2, rate=32000)
                script = ProjectScript(
                    project_id="m", media=MediaInfo(duration=5.0),
                    characters={"A": CharacterConfig(display_name="A")},
                    segments=[Segment(id=0, start=0.0, end=1.2, speaker="A", status="ready",
                                      tts_wav="/workspace/m/tts/s.wav", actual_duration=1.2,
                                      applied_speed_factor=1.0)],
                )
                (project / "script.json").write_text(script.model_dump_json(), encoding="utf-8")
                with TestClient(app) as client:
                    res = client.get("/api/projects/m/metrics")
                self.assertEqual(res.status_code, 200, res.text)
                data = res.json()
                self.assertEqual(data["segment_count"], 1)
                self.assertEqual(data["audio_health"]["measured"], 1)
                self.assertIn("A", data["references"])

    def test_source_gaps_separates_early_finish_from_natural_silence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(config, "WORKSPACE_DIR", root):
                project = root / "g"
                project.mkdir()
                # 源音频 0.2..4.8 说话；seg0 配音只到 2.0（真实提前说完），
                # seg1 槽 5..10 但源音频只有 5.2..6.0 说话，配音到 6.0（其后是自然留白）。
                _write_blocks(project / "vocals.wav", [(0.2, 4.8, 0.3), (5.2, 6.0, 0.3)], 10.0)
                script = ProjectScript(
                    project_id="g", media=MediaInfo(duration=10.0, vocals_wav="/workspace/g/vocals.wav"),
                    characters={"A": CharacterConfig(display_name="A")},
                    segments=[
                        Segment(id=0, start=0.0, end=5.0, speaker="A", actual_duration=2.0),
                        Segment(id=1, start=5.0, end=10.0, speaker="A", actual_duration=1.0),
                    ],
                )
                (project / "script.json").write_text(script.model_dump_json(), encoding="utf-8")
                from backend.services.project_metrics import compute_project_metrics

                gaps = compute_project_metrics("g").source_gaps
                self.assertEqual(gaps["big_gap_count"], 2)
                self.assertEqual(gaps["true_early_finish_count"], 1)
                self.assertEqual(gaps["natural_gap_count"], 1)


class SpeakerMarginTest(unittest.TestCase):
    """成品串角裕量：margin = cos(成品, 本角色参考) − max cos(成品, 其他角色参考)。"""

    def _report(self, tts_vec: list[float], names: tuple[str, ...] = ("A", "B")) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(config, "WORKSPACE_DIR", root):
                project = root / "sp"
                (project / "tts").mkdir(parents=True)
                _write_blocks(project / "tts" / "s.wav", [(0.05, 1.0, 0.3)], 1.2)
                for name in names:
                    _write_blocks(project / f"{name}.wav", [(0.05, 3.0, 0.3)], 3.5)
                script = ProjectScript(
                    project_id="sp", media=MediaInfo(duration=5.0),
                    characters={
                        name: CharacterConfig(display_name=name, emotion_refs={
                            "neutral": EmotionRef(wav=f"/workspace/sp/{name}.wav", text="参考台词"),
                        })
                        for name in names
                    },
                    segments=[Segment(id=0, start=0.0, end=1.2, speaker=names[0], status="ready",
                                      tts_wav="/workspace/sp/tts/s.wav", actual_duration=1.2)],
                )
                (project / "script.json").write_text(script.model_dump_json(), encoding="utf-8")
                vectors = {f"ref:{name}:neutral": vec for name, vec in
                           zip(names, ([1.0, 0.0], [0.0, 1.0]))}
                vectors["tts:0"] = tts_vec
                from experiments import eval_pipeline

                with patch("backend.services.speaker_verification._run_embeddings",
                           side_effect=lambda items: {i["id"]: vectors[i["id"]] for i in items}):
                    return eval_pipeline._speaker_similarity("sp")

    def test_negative_margin_flags_cross_speaker(self):
        report = self._report([0.6, 0.8])
        self.assertEqual(report["cosine_mean"], 0.6)
        margin = report["margin"]
        self.assertEqual(margin["mean"], -0.2)
        self.assertEqual(margin["cross_speaker_count"], 1)
        self.assertEqual(margin["low_margin_count"], 1)
        row = report["per_segment"][0]
        self.assertEqual(row["best_other_speaker"], "B")
        self.assertEqual(row["margin"], -0.2)

    def test_positive_margin_when_timbre_holds(self):
        margin = self._report([0.8, 0.6])["margin"]
        self.assertEqual(margin["mean"], 0.2)
        self.assertEqual(margin["min"], 0.2)
        self.assertEqual(margin["cross_speaker_count"], 0)
        self.assertEqual(margin["low_margin_count"], 0)

    def test_single_speaker_project_reports_no_margin(self):
        report = self._report([1.0, 0.0], names=("A",))
        self.assertEqual(report["margin"], {"status": "not_evaluated_single_speaker"})
        self.assertEqual(report["cosine_mean"], 1.0)


class ClearDubbingApiTest(unittest.TestCase):
    def test_clear_dubbing_project_and_speaker_scopes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(config, "WORKSPACE_DIR", root):
                proj = root / "cdub"
                (proj / "tts").mkdir(parents=True)
                wav_a = proj / "tts" / "seg_0000.wav"
                wav_b = proj / "tts" / "seg_0001.wav"
                _write_blocks(wav_a, [(0.05, 1.0, 0.3)], 1.2, rate=32000)
                _write_blocks(wav_b, [(0.05, 1.0, 0.3)], 1.2, rate=32000)
                script = ProjectScript(
                    project_id="cdub",
                    media=MediaInfo(duration=4.0),
                    characters={
                        "A": CharacterConfig(
                            display_name="角色A",
                            gpt_weights="GPT_weights_v2Pro/a.ckpt",
                            sovits_weights="SoVITS_weights_v2Pro/a.pth",
                        ),
                        "B": CharacterConfig(
                            display_name="角色B",
                            gpt_v5_weights="GPT_weights_v5/b.ckpt",
                            sovits_v5_weights="SoVITS_weights_v5/b.pth",
                        ),
                    },
                    segments=[
                        Segment(
                            id=0, start=0.0, end=1.5, speaker="A", status="ready",
                            tts_wav="/workspace/cdub/tts/seg_0000.wav", actual_duration=1.2,
                            applied_speed_factor=1.0, tts_source_rms_dbfs=-18.0,
                        ),
                        Segment(
                            id=1, start=1.6, end=3.0, speaker="B", status="ready",
                            tts_wav="/workspace/cdub/tts/seg_0001.wav", actual_duration=1.2,
                            applied_speed_factor=1.0, tts_source_rms_dbfs=-18.0,
                        ),
                    ],
                )
                (proj / "script.json").write_text(script.model_dump_json(), encoding="utf-8")

                with TestClient(app) as client:
                    # 1. Speaker-scoped clear without unbinding weights
                    res1 = client.post("/api/projects/cdub/clear-dubbing", json={"speaker": "A"})
                    self.assertEqual(res1.status_code, 200, res1.text)
                    d1 = res1.json()
                    self.assertEqual(d1["cleared_segment_ids"], [0])
                    self.assertEqual(d1["cleared_speakers"], [])
                    self.assertEqual(d1["deleted_files"], 1)
                    self.assertFalse(wav_a.exists())
                    self.assertTrue(wav_b.exists())
                    self.assertEqual(d1["script"]["segments"][0]["status"], "pending")
                    self.assertIsNone(d1["script"]["segments"][0]["tts_wav"])
                    self.assertEqual(d1["script"]["characters"]["A"]["gpt_weights"], "GPT_weights_v2Pro/a.ckpt")

                    # 2. Project-wide clear + unbind finetune weights
                    res2 = client.post(
                        "/api/projects/cdub/clear-dubbing",
                        json={"clear_finetune_weights": True},
                    )
                    self.assertEqual(res2.status_code, 200, res2.text)
                    d2 = res2.json()
                    self.assertEqual(d2["cleared_segment_ids"], [1])
                    self.assertEqual(set(d2["cleared_speakers"]), {"A", "B"})
                    self.assertEqual(d2["deleted_files"], 1)
                    self.assertFalse(wav_b.exists())
                    self.assertIsNone(d2["script"]["characters"]["A"]["gpt_weights"])
                    self.assertIsNone(d2["script"]["characters"]["A"]["sovits_weights"])
                    self.assertIsNone(d2["script"]["characters"]["B"]["gpt_v5_weights"])
                    self.assertIsNone(d2["script"]["characters"]["B"]["sovits_v5_weights"])


if __name__ == "__main__":
    unittest.main()
