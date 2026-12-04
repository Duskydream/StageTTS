"""RMS gate shared by parsed dialogue and training export."""

from __future__ import annotations

import math
import subprocess
import sys
from array import array
from collections.abc import Iterable
from pathlib import Path

MIN_TRAINING_RMS_DBFS = -45.0


def active_rms_dbfs(frame_energy: Iterable[float]) -> float | None:
    energies = list(frame_energy)
    average = math.fsum(energies) / len(energies) if energies else 0.0
    if average <= 0:
        return None
    active = [value for value in energies if value >= average * 0.01]
    return round(10 * math.log10(math.fsum(active) / len(active)), 2)


def training_loudness_reason(dbfs: float | None) -> str | None:
    if dbfs is None or not math.isfinite(dbfs):
        return "rms_unavailable"
    return "low_rms_dbfs" if dbfs < MIN_TRAINING_RMS_DBFS else None


def measure_training_audio(path: Path) -> float | None:
    """Measure normalized mono speech from legacy or standalone corpus clips."""
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000",
         "-f", "s16le", "pipe:1"],
        capture_output=True, check=True, timeout=60,
    )
    samples = array("h")
    samples.frombytes(result.stdout)
    if sys.byteorder == "big":
        samples.byteswap()
    return active_rms_dbfs(
        math.fsum(sample * sample for sample in frame) / len(frame) / (32768 * 32768)
        for i in range(0, len(samples), 320) if (frame := samples[i:i + 320])
    )


def match_source_rms(clip, target_dbfs: float):
    """Match active dialogue RMS and cap gain before PCM peak clipping."""
    mono = clip.set_channels(1)
    scale = mono.max_possible_amplitude
    energy = ((mono[start:start + 20].rms / scale) ** 2 for start in range(0, len(mono), 20))
    current_dbfs = active_rms_dbfs(energy)
    if current_dbfs is None or not math.isfinite(clip.max_dBFS):
        return clip
    return clip.apply_gain(min(target_dbfs - current_dbfs, -0.2 - clip.max_dBFS))


def match_wav_to_source_rms(path: Path, target_dbfs: float) -> None:
    """Apply the same peak-limited level rule used for dialogue export."""
    from pydub import AudioSegment

    with path.open("rb") as source:
        clip = AudioSegment.from_wav(source)
    with path.open("wb") as output:
        match_source_rms(clip, target_dbfs).export(output, format="wav")


def sync_existing_dub_loudness(script) -> None:
    """Publish level-matched copies of existing project synthesis WAVs."""
    import tempfile
    from backend import config

    directory = (config.WORKSPACE_DIR / script.project_id / "tts").resolve()
    jobs = []
    for seg in script.segments:
        target = seg.speech_cue.rms_dbfs if seg.speech_cue else None
        if (target is None or seg.tts_source_rms_dbfs == target or not seg.tts_wav
                or seg.keep_original or seg.status != "ready"):
            continue
        path = config.resolve_media_path(seg.tts_wav)
        if path.parent != directory or not path.is_file() or path.suffix.lower() != ".wav":
            raise ValueError(f"第 {seg.id + 1} 句缺少项目配音 WAV，请重配后同步响度")
        jobs.append((seg, target, path))

    if jobs:
        import shutil

        with tempfile.TemporaryDirectory(dir=directory) as temporary:
            changes = []
            for seg, target, path in jobs:
                draft = Path(temporary) / f"seg_{seg.id:04d}.wav"
                shutil.copyfile(path, draft)
                match_wav_to_source_rms(draft, target)
                name = f"seg_{seg.id:04d}_source_rms_{draft.stat().st_mtime_ns}.wav"
                changes.append((seg, target, draft, name))
            for seg, target, draft, name in changes:
                draft.replace(directory / name)
                seg.tts_wav = f"/workspace/{script.project_id}/tts/{name}"
                seg.tts_source_rms_dbfs = target
        script.media.output_video = None
