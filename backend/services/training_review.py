"""Clear ASR-only uncertainty after an explicit whole-clip timing review."""

from backend.services.speech_loudness import training_loudness_reason


def confirm_full_clip(segment):
    if (
        segment.timing_source != "diarizen_full"
        or segment.segment_timing_needs_review
        or segment.speaker_needs_review
        or segment.overlap_status != "clear"
        or not segment.orig_text.strip()
        or not segment.speech_cue
        or training_loudness_reason(segment.speech_cue.rms_dbfs)
    ):
        return
    removable = {"asr_empty_text", "asr_extends_beyond_diarizen_speech"}
    if not removable.intersection(segment.training_exclusion_reasons):
        return
    segment.training_exclusion_reasons = [r for r in segment.training_exclusion_reasons if r not in removable]
    if not segment.training_exclusion_reasons:
        segment.training_excluded = False
