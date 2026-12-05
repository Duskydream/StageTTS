"""Objective segmentation, diarization/clustering (DER), and joint cpCER metrics."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from experiments.harness.schema import CanonicalSegment, CanonicalTranscript
from workers.moss_segmentation import (
    CHAINED_TIMESTAMP_TOLERANCE,
    MAX_MOSS_SEGMENT_SECONDS,
    SEGMENT_QUALITY_THRESHOLDS,
    TINY_DURATION_SECONDS,
)

_PUNCT_SPACE_RE = re.compile(r"[\s，。！？；：、…,.!?;:\"'“”‘’（）()\[\]【】—\-~·]+")


def compute_structural_metrics(
    pred: CanonicalTranscript,
    *,
    dialogue_audio: Path | None = None,
) -> dict:
    """Measure structural health without requiring gold annotations."""
    segs = sorted(pred.segments, key=lambda s: (s.start, s.end))
    n = len(segs)
    if n == 0:
        return {
            "segment_count": 0,
            "predicted_speakers": 0,
            "tiny_ratio": 0.0,
            "overlong_ratio": 0.0,
            "overlap_ratio": 0.0,
            "chained_boundary_ratio": 0.0,
            "silence_intrusion_ratio": None,
            "thresholds": dict(SEGMENT_QUALITY_THRESHOLDS),
        }

    durs = [s.end - s.start for s in segs]
    tiny = sum(1 for d in durs if d < TINY_DURATION_SECONDS)
    overlong = sum(1 for d in durs if d > MAX_MOSS_SEGMENT_SECONDS)
    chained = sum(1 for a, b in zip(segs, segs[1:]) if abs(a.end - b.start) <= CHAINED_TIMESTAMP_TOLERANCE)
    overlapped = sum(1 for a, b in zip(segs, segs[1:]) if a.end > b.start + CHAINED_TIMESTAMP_TOLERANCE)

    silence_intrusion: float | None = None
    if dialogue_audio is not None and dialogue_audio.is_file():
        data, sr = sf.read(str(dialogue_audio), dtype="float32", always_2d=True)
        mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
        if mono.size > 0 and sr > 0:
            hop = max(1, round(sr * 0.02))
            frame_rms = np.array(
                [float(np.sqrt(np.mean(mono[i:i + hop] ** 2))) for i in range(0, len(mono), hop)],
                dtype=np.float32,
            )
            nonzero = frame_rms[frame_rms > 1e-5]
            gate = max(10 ** (-44.0 / 20.0), float(np.percentile(nonzero, 20)) * 0.6 if nonzero.size else 0.01)
            total_frames = 0
            silent_frames = 0
            for s in segs:
                f0 = max(0, int(round(s.start / 0.02)))
                f1 = min(len(frame_rms), int(round(s.end / 0.02)))
                if f1 > f0:
                    total_frames += f1 - f0
                    silent_frames += int(np.sum(frame_rms[f0:f1] < gate))
            if total_frames > 0:
                silence_intrusion = round(silent_frames / float(total_frames), 4)

    return {
        "segment_count": n,
        "predicted_speakers": len({s.speaker for s in segs}),
        "tiny_ratio": round(tiny / float(n), 4),
        "overlong_ratio": round(overlong / float(n), 4),
        "overlap_ratio": round(overlapped / float(max(1, n - 1)), 4),
        "chained_boundary_ratio": round(chained / float(max(1, n - 1)), 4),
        "silence_intrusion_ratio": silence_intrusion,
        "thresholds": dict(SEGMENT_QUALITY_THRESHOLDS),
    }


def compute_boundary_metrics(
    pred_segs: list[CanonicalSegment],
    gold_segs: list[CanonicalSegment],
    *,
    tolerances: tuple[float, ...] = (0.25, 0.5),
) -> dict:
    """Measure speech-turn boundary precision/recall/F1 and onset/offset MAE against gold."""
    if not gold_segs:
        return {"status": "not_evaluated_no_gold"}

    gold_bounds = sorted({round(s.start, 3) for s in gold_segs})
    pred_bounds = sorted({round(s.start, 3) for s in pred_segs})
    by_tol: dict[str, dict[str, float]] = {}

    for tol in tolerances:
        remaining = list(gold_bounds)
        tp = 0
        errors: list[float] = []
        for p in pred_bounds:
            best_idx = None
            best_err = tol + 1.0
            for idx, g in enumerate(remaining):
                err = abs(p - g)
                if err <= tol and err < best_err:
                    best_err = err
                    best_idx = idx
            if best_idx is not None:
                tp += 1
                errors.append(best_err)
                remaining.pop(best_idx)
        prec = tp / float(len(pred_bounds)) if pred_bounds else 0.0
        rec = tp / float(len(gold_bounds)) if gold_bounds else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        by_tol[f"@{tol:.2f}s"] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "mae_seconds": round(sum(errors) / len(errors), 4) if errors else None,
        }

    # Global onset MAE per gold segment (nearest predicted segment overlapping gold)
    onset_errs: list[float] = []
    offset_errs: list[float] = []
    for g in gold_segs:
        overlapping = [p for p in pred_segs if p.end > g.start and p.start < g.end]
        if overlapping:
            best = max(overlapping, key=lambda p: min(p.end, g.end) - max(p.start, g.start))
            onset_errs.append(abs(best.start - g.start))
            offset_errs.append(abs(best.end - g.end))

    return {
        "status": "evaluated",
        "gold_boundaries": len(gold_bounds),
        "pred_boundaries": len(pred_bounds),
        "by_tolerance": by_tol,
        "matched_onset_mae": round(sum(onset_errs) / len(onset_errs), 4) if onset_errs else None,
        "matched_offset_mae": round(sum(offset_errs) / len(offset_errs), 4) if offset_errs else None,
    }


def compute_der(
    pred_segs: list[CanonicalSegment],
    gold_segs: list[CanonicalSegment],
    *,
    collar: float = 0.25,
    frame_sec: float = 0.01,
    skip_overlap: bool = False,
) -> dict:
    """Compute exact optimal-permutation Diarization Error Rate (DER) and purity/coverage."""
    if not gold_segs:
        return {"status": "not_evaluated_no_gold"}

    max_t = max([s.end for s in gold_segs] + [s.end for s in pred_segs] + [0.1])
    n_frames = max(1, int(math.ceil(max_t / frame_sec)))
    gold_spks = sorted({s.speaker for s in gold_segs})
    pred_spks = sorted({s.speaker for s in pred_segs})
    g_idx = {s: i for i, s in enumerate(gold_spks)}
    p_idx = {s: i for i, s in enumerate(pred_spks)}

    g_mat = np.zeros((n_frames, len(gold_spks)), dtype=bool)
    p_mat = np.zeros((n_frames, len(pred_spks)), dtype=bool)
    for s in gold_segs:
        i0 = max(0, int(round(s.start / frame_sec)))
        i1 = min(n_frames, int(round(s.end / frame_sec)))
        if i1 > i0:
            g_mat[i0:i1, g_idx[s.speaker]] = True
    for s in pred_segs:
        i0 = max(0, int(round(s.start / frame_sec)))
        i1 = min(n_frames, int(round(s.end / frame_sec)))
        if i1 > i0:
            p_mat[i0:i1, p_idx[s.speaker]] = True

    scored = np.ones(n_frames, dtype=bool)
    if collar > 0:
        half = int(round(collar / frame_sec))
        bounds = {s.start for s in gold_segs} | {s.end for s in gold_segs}
        for b in bounds:
            c = int(round(b / frame_sec))
            scored[max(0, c - half):min(n_frames, c + half + 1)] = False

    g_counts = g_mat.sum(axis=1)
    if skip_overlap:
        scored &= g_counts <= 1

    g_s = g_mat[scored]
    p_s = p_mat[scored]
    gold_speech_total = int(g_s.sum())
    if gold_speech_total == 0:
        return {"status": "not_evaluated_zero_gold_speech"}

    # Co-occurrence matrix for optimal Hungarian matching + purity/coverage
    cooc = (g_s.astype(np.int64).T @ p_s.astype(np.int64)) if (gold_spks and pred_spks) else np.zeros((0, 0), dtype=np.int64)
    matched_correct = 0
    if cooc.size > 0:
        row_ind, col_ind = linear_sum_assignment(-cooc)
        for r, c in zip(row_ind, col_ind):
            matched_correct += int(cooc[r, c])

    # Frame-level miss / false alarm / confusion breakdown (standard NIST DER formulation)
    n_g = g_s.sum(axis=1)
    n_p = p_s.sum(axis=1)
    missed = int(np.maximum(0, n_g - n_p).sum())
    false_alarm = int(np.maximum(0, n_p - n_g).sum())
    # Exact speaker confusion: overlapping frames where gold & pred both speak minus optimal matched frames.
    # For single-speaker frames this equals min(n_g, n_p) - matched_correct.
    common = int(np.minimum(n_g, n_p).sum())
    confusion = max(0, common - matched_correct)
    total_err = missed + false_alarm + confusion

    pred_total_frames = int(cooc.sum())
    purity = float(cooc.max(axis=0).sum()) / pred_total_frames if (cooc.size > 0 and pred_total_frames > 0) else 0.0
    coverage = float(cooc.max(axis=1).sum()) / float(cooc.sum()) if (cooc.size > 0 and cooc.sum() > 0) else 0.0

    return {
        "status": "evaluated",
        "der": round(total_err / float(gold_speech_total), 4),
        "missed_speech": round(missed / float(gold_speech_total), 4),
        "false_alarm": round(false_alarm / float(gold_speech_total), 4),
        "speaker_confusion": round(confusion / float(gold_speech_total), 4),
        "speaker_purity": round(purity, 4),
        "speaker_coverage": round(coverage, 4),
        "gold_speakers": len(gold_spks),
        "pred_speakers": len(pred_spks),
        "speaker_count_error": len(pred_spks) - len(gold_spks),
    }


def _normalize_text(text: str) -> str:
    return _PUNCT_SPACE_RE.sub("", (text or "").strip().lower())


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for ca in a:
        curr = [prev[0] + 1]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer_and_cpcer(
    pred_segs: list[CanonicalSegment],
    gold_segs: list[CanonicalSegment],
) -> dict:
    """Compute overall CER and concatenated minimum-permutation speaker-attributed cpCER."""
    gold_full = _normalize_text("".join(s.text for s in sorted(gold_segs, key=lambda x: x.start)))
    if not gold_full:
        return {"status": "not_evaluated_no_gold_text"}

    pred_full = _normalize_text("".join(s.text for s in sorted(pred_segs, key=lambda x: x.start)))
    cer = _levenshtein(pred_full, gold_full) / float(len(gold_full))

    gold_by_spk: dict[str, str] = defaultdict(str)
    for s in sorted(gold_segs, key=lambda x: x.start):
        gold_by_spk[s.speaker] += _normalize_text(s.text)
    pred_by_spk: dict[str, str] = defaultdict(str)
    for s in sorted(pred_segs, key=lambda x: x.start):
        pred_by_spk[s.speaker] += _normalize_text(s.text)

    g_spks = sorted(gold_by_spk)
    p_spks = sorted(pred_by_spk)
    if not g_spks:
        return {"status": "not_evaluated_no_gold_text"}

    # Pad matrix cleanly for unequal speaker counts (virtual empty speakers)
    n = max(len(g_spks), len(p_spks))
    cost_mat = np.zeros((n, n), dtype=np.int64)
    for gi in range(n):
        g_txt = gold_by_spk[g_spks[gi]] if gi < len(g_spks) else ""
        for pi in range(n):
            p_txt = pred_by_spk[p_spks[pi]] if pi < len(p_spks) else ""
            cost_mat[gi, pi] = _levenshtein(p_txt, g_txt)

    row_ind, col_ind = linear_sum_assignment(cost_mat)
    cp_edits = int(cost_mat[row_ind, col_ind].sum())
    cpcer = cp_edits / float(len(gold_full))
    return {
        "status": "evaluated",
        "cer": round(cer, 4),
        "cpcer": round(cpcer, 4),
        "gold_chars": len(gold_full),
        "pred_chars": len(pred_full),
    }


def evaluate_transcript(
    pred: CanonicalTranscript,
    gold: CanonicalTranscript | None = None,
    *,
    collar: float = 0.25,
    dialogue_audio: Path | None = None,
) -> dict:
    """Compute structural metrics and (when gold exists) DER, boundary F1, CER, and cpCER."""
    report: dict = {
        "sample_id": pred.sample_id,
        "runner_id": pred.runner_id,
        "audio_source": pred.audio_source,
        "elapsed_seconds": pred.elapsed_seconds,
        "cost_usd": pred.cost_usd,
        "usage": pred.usage,
        "structural": compute_structural_metrics(pred, dialogue_audio=dialogue_audio),
    }
    if gold is None or not gold.segments:
        report["boundary"] = {"status": "not_evaluated_no_gold"}
        report["der"] = {"status": "not_evaluated_no_gold"}
        report["asr"] = {"status": "not_evaluated_no_gold"}
        return report

    report["boundary"] = compute_boundary_metrics(pred.segments, gold.segments)
    report["der"] = compute_der(pred.segments, gold.segments, collar=collar)
    report["asr"] = compute_cer_and_cpcer(pred.segments, gold.segments)
    return report
