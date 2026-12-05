"""Unit tests for the StageTTS vs Omni baseline evaluation harness (offline/mocked)."""

from __future__ import annotations

import json
import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from experiments.harness import (
    BenchmarkManifest,
    BenchmarkSample,
    CanonicalSegment,
    CanonicalTranscript,
    RunnerSpec,
    compute_boundary_metrics,
    compute_cer_and_cpcer,
    compute_der,
    compute_structural_metrics,
    from_rttm,
    from_stagetts_script,
    run_benchmark,
    to_rttm,
)
from experiments.harness.windowing import slice_audio_windows, stitch_window_segments


def _write_tone_wav(path: Path, windows: list[tuple[float, float, float]], total_sec: float, rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nframes = int(round(total_sec * rate))
    buf = [0] * nframes
    for start, end, amp in windows:
        i0 = max(0, int(round(start * rate)))
        i1 = min(nframes, int(round(end * rate)))
        for i in range(i0, i1):
            buf[i] = int(amp * 32767 * math.sin(2.0 * math.pi * 440.0 * i / rate))
    with wave.open(str(path), "wb") as wf:
        wf.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wf.writeframes(struct.pack(f"<{nframes}h", *buf))


class EvalHarnessTests(unittest.TestCase):
    def test_schema_and_rttm_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            script_path = tmp_dir / "script.json"
            script_path.write_text(
                json.dumps(
                    {
                        "project_id": "demo",
                        "segments": [
                            {"id": 0, "start": 1.0, "end": 2.5, "speaker": "S01", "orig_text": "你好"},
                            {"id": 1, "start": 3.0, "end": 4.5, "speaker": "S02", "orig_text": "晚上好"},
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            tr = from_stagetts_script(script_path, sample_id="demo")
            self.assertEqual(len(tr.segments), 2)
            self.assertEqual(tr.segments[0].speaker, "S01")

            rttm_path = tmp_dir / "demo.rttm"
            rttm_path.write_text(to_rttm(tr, uri="demo"), encoding="utf-8")
            parsed = from_rttm(rttm_path, sample_id="demo")
            self.assertEqual(len(parsed.segments), 2)
            self.assertAlmostEqual(parsed.segments[1].start, 3.0, places=2)
            self.assertAlmostEqual(parsed.segments[1].end, 4.5, places=2)
            self.assertEqual(parsed.segments[1].speaker, "S02")

    def test_windowing_and_cross_window_speaker_stitching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "long.wav"
            _write_tone_wav(wav, [(0.5, 4.0, 0.25), (6.0, 14.0, 0.25)], total_sec=16.0)
            wins = slice_audio_windows(wav, window_seconds=10.0, overlap_seconds=4.0, target_sr=16000)
            self.assertEqual(len(wins), 2)
            self.assertAlmostEqual(wins[0].start, 0.0, places=2)
            self.assertAlmostEqual(wins[0].end, 10.0, places=2)
            self.assertAlmostEqual(wins[1].start, 6.0, places=2)
            self.assertAlmostEqual(wins[1].end, 16.0, places=2)

            w0 = [
                CanonicalSegment(start=0.5, end=4.0, speaker="SPEAKER_00", text="第一句"),
                CanonicalSegment(start=6.5, end=9.5, speaker="SPEAKER_01", text="重叠前"),
            ]
            # In window 2 ([6..16]), local [0.5..3.5] = global [6.5..9.5], speaker renamed SPEAKER_B -> aligns to SPEAKER_01
            w1 = [
                CanonicalSegment(start=0.5, end=3.5, speaker="SPEAKER_B", text="重叠前"),
                CanonicalSegment(start=4.5, end=8.0, speaker="SPEAKER_B", text="第二窗继续"),
            ]
            stitched = stitch_window_segments([(0.0, 10.0, w0), (6.0, 16.0, w1)], overlap_seconds=4.0)
            self.assertEqual(len(stitched), 3)
            self.assertEqual([s.speaker for s in stitched], ["SPEAKER_00", "SPEAKER_01", "SPEAKER_01"])
            self.assertAlmostEqual(stitched[2].start, 10.5, places=2)
            self.assertAlmostEqual(stitched[2].end, 14.0, places=2)

    def test_der_boundary_and_cpcer_catch_swapped_speakers(self) -> None:
        gold = [
            CanonicalSegment(start=0.0, end=2.0, speaker="Alice", text="你好啊"),
            CanonicalSegment(start=2.5, end=4.5, speaker="Bob", text="晚上好"),
        ]
        # Identical timestamps & text, only speaker labels permuted cleanly -> DER=0, cpCER=0
        permuted = [
            CanonicalSegment(start=0.0, end=2.0, speaker="SPK_01", text="你好啊"),
            CanonicalSegment(start=2.5, end=4.5, speaker="SPK_02", text="晚上好"),
        ]
        der_ok = compute_der(permuted, gold, collar=0.0)
        self.assertEqual(der_ok["der"], 0.0)
        asr_ok = compute_cer_and_cpcer(permuted, gold)
        self.assertEqual(asr_ok["cer"], 0.0)
        self.assertEqual(asr_ok["cpcer"], 0.0)

        # Omni puts both lines under a single merged speaker -> CER=0, but cpCER > 0 and DER speaker_confusion > 0
        merged = [
            CanonicalSegment(start=0.0, end=2.0, speaker="SPK_01", text="你好啊"),
            CanonicalSegment(start=2.5, end=4.5, speaker="SPK_01", text="晚上好"),
        ]
        der_bad = compute_der(merged, gold, collar=0.0)
        self.assertGreater(der_bad["speaker_confusion"], 0.4)
        self.assertEqual(der_bad["speaker_count_error"], -1)
        asr_bad = compute_cer_and_cpcer(merged, gold)
        self.assertEqual(asr_bad["cer"], 0.0)
        self.assertGreater(asr_bad["cpcer"], 0.4)

        b_metrics = compute_boundary_metrics(permuted, gold, tolerances=(0.25,))
        self.assertEqual(b_metrics["by_tolerance"]["@0.25s"]["f1"], 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            dlg_wav = Path(tmp) / "dlg.wav"
            _write_tone_wav(dlg_wav, [(0.0, 2.0, 0.25), (2.5, 4.5, 0.25)], total_sec=5.0)
            # Segment covering dead silence [2.0..2.5] should show silence intrusion
            leaky = CanonicalTranscript(
                sample_id="s",
                runner_id="r",
                segments=[CanonicalSegment(start=0.0, end=4.5, speaker="SPK_01", text="你好啊晚上好")],
            )
            struct_m = compute_structural_metrics(leaky, dialogue_audio=dlg_wav)
            self.assertGreater(struct_m["silence_intrusion_ratio"], 0.08)

    def test_mocked_omni_runners_and_full_benchmark_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_wav = root / "raw.wav"
            dlg_wav = root / "dlg.wav"
            _write_tone_wav(raw_wav, [(0.2, 2.0, 0.2), (2.4, 4.2, 0.2)], total_sec=5.0)
            _write_tone_wav(dlg_wav, [(0.2, 2.0, 0.25), (2.4, 4.2, 0.25)], total_sec=5.0)

            script_path = root / "script.json"
            script_path.write_text(
                json.dumps(
                    {
                        "project_id": "demo",
                        "segments": [
                            {"id": 0, "start": 0.2, "end": 2.0, "speaker": "S01", "orig_text": "你好呀"},
                            {"id": 1, "start": 2.4, "end": 4.2, "speaker": "S02", "orig_text": "还不错"},
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            gold_path = root / "gold.json"
            gold_path.write_text(
                json.dumps(
                    [
                        {"start": 0.2, "end": 2.0, "speaker": "Alice", "text": "你好呀"},
                        {"start": 2.4, "end": 4.2, "speaker": "Bob", "text": "还不错"},
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            manifest = BenchmarkManifest(
                audio_sources=["raw", "dialogue"],
                collar_seconds=0.1,
                runners=[
                    RunnerSpec(id="stagetts", kind="stagetts_script"),
                    RunnerSpec(id="openai_omni", kind="openai_omni", model="gpt-4o-audio-preview", max_retries=1),
                    RunnerSpec(id="gemini_omni", kind="gemini_omni", model="gemini-2.5-flash", max_retries=1),
                ],
                samples=[
                    BenchmarkSample(
                        id="demo",
                        raw_audio=str(raw_wav),
                        dialogue_audio=str(dlg_wav),
                        stagetts_script=str(script_path),
                        gold_json=str(gold_path),
                        language="zh",
                        speaker_hints=["Alice", "Bob"],
                    )
                ],
            )

            call_counts = {"openai": 0, "gemini": 0}

            class _Resp:
                def __init__(self, payload: dict) -> None:
                    self._payload = payload

                def raise_for_status(self) -> None:
                    return None

                def json(self) -> dict:
                    return self._payload

            def fake_post(url: str, *, json: dict, headers: dict, timeout: float):
                if "chat/completions" in url:
                    call_counts["openai"] += 1
                    # Return malformed JSON on attempt 1 to test retry recovery
                    if call_counts["openai"] == 1:
                        return _Resp({"choices": [{"message": {"content": "not json"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}})
                    content = '```json\n{"segments": [{"start": 0.2, "end": 2.0, "speaker": "S1", "text": "你好呀"}, {"start": 2.4, "end": 4.2, "speaker": "S1", "text": "还不错"}]}\n```'
                    return _Resp({"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 100, "completion_tokens": 40}})
                call_counts["gemini"] += 1
                gem_text = '{"segments": [{"start": 0.2, "end": 2.0, "speaker": "A", "text": "你好呀"}, {"start": 2.4, "end": 4.2, "speaker": "B", "text": "还不错"}]}'
                return _Resp({"candidates": [{"content": {"parts": [{"text": gem_text}]}}], "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 45}})

            out_dir = root / "out"
            with patch("experiments.harness.runners.httpx.post", side_effect=fake_post):
                report = run_benchmark(manifest, out_dir)

            self.assertTrue((out_dir / "report.json").is_file())
            md_text = (out_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn("stagetts", md_text)
            self.assertIn("openai_omni", md_text)
            self.assertIn("gemini_omni", md_text)
            self.assertEqual(len(report["runs"]), 5)  # 1 stagetts + 2 openai (raw/dlg) + 2 gemini (raw/dlg)
            self.assertTrue(all(r["status"] == "ok" for r in report["runs"]))

            by_key = {(r["runner_id"], r["audio_source"]): r["metrics"] for r in report["runs"]}
            self.assertEqual(by_key[("stagetts", "dialogue")]["der"]["der"], 0.0)
            self.assertEqual(by_key[("gemini_omni", "raw")]["asr"]["cpcer"], 0.0)
            self.assertGreater(by_key[("openai_omni", "raw")]["asr"]["cpcer"], 0.4)


if __name__ == "__main__":
    unittest.main()
