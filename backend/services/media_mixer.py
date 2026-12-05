"""音视频后期合成服务：原声保留、响度对齐、人声空间融合、四轨独立混音、自动闪避与 FFmpeg 封装。"""

from __future__ import annotations

import functools
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydub import AudioSegment

from backend import config
from backend.schemas import ProjectScript, Segment, StemVolumes, SubtitleBurnMode, SubtitleLayout
from backend.services.subtitles import write_ass_file
from backend.services.task_runner import probe_media_duration
from workers.prosody_worker import read_wav

_FADE_IN_OUT_MS = 6
_KEEP_ORIG_FADE_MS = 10
_WINDOWS_RESERVED_STEM_RE = re.compile(r"^(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])$", re.IGNORECASE)


def check_ffmpeg_available() -> bool:
    """检查系统 PATH 中是否可用 ffmpeg。"""
    return shutil.which("ffmpeg") is not None


def apply_gentle_tempo(wav_path: Path, speed_factor: float, tmp_dir: Path) -> Path:
    """调用 FFmpeg atempo 滤镜对单句做不变调温和变速（限 0.5 ~ 2.0）。"""
    factor = max(0.5, min(2.0, float(speed_factor)))
    if round(factor, 3) == 1.0:
        return wav_path

    out_path = tmp_dir / f"{wav_path.stem}_spd.wav"
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(wav_path),
        "-filter:a",
        f"atempo={factor:.3f}",
        "-vn",
        str(out_path),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg atempo 处理失败: {proc.stderr[-400:]}")
    return out_path


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """转义单引号包裹的 FFmpeg filtergraph 文件路径参数（如 ass=filename='...'）。"""
    text = path.resolve().as_posix()
    return text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "'\\\\\\''")


def _build_ass_subtitle_filter(ass_path: Path) -> str:
    """Build FFmpeg ass= filter string with Windows drive colons and quotes escaped."""
    escaped = (
        str(ass_path.resolve())
        .replace("\\", "/")
        .replace(":", r"\:")
        .replace("'", r"\'")
    )
    return f"ass='{escaped}'"


def _ass_filter_relative(ass_path: Path, cwd: Path) -> str:
    """ASS filter with a relative filename, avoiding Windows drive-colon parsing.

    FFmpeg's ass filter splits options on ':'; even escaped drive letters can be
    mis-parsed on some builds. Running FFmpeg with cwd=project_dir and a relative
    ass filename sidesteps the issue entirely.
    """
    try:
        rel = ass_path.resolve().relative_to(cwd.resolve()).as_posix()
    except ValueError:
        return _build_ass_subtitle_filter(ass_path)
    return f"ass='{rel}'"


def _find_watermark_font() -> Optional[str]:
    """定位系统中文字体文件并转义为 FFmpeg drawtext fontfile 参数格式。"""
    if os.name == "nt":
        win_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
        candidates = [
            win_fonts / "msyh.ttc",
            win_fonts / "simhei.ttf",
            win_fonts / "msyhbd.ttc",
            win_fonts / "arial.ttf",
        ]
    elif sys.platform == "darwin":
        candidates = [
            Path("/System/Library/Fonts/PingFang.ttc"),
            Path("/System/Library/Fonts/STHeiti Light.ttc"),
            Path("/System/Library/Fonts/Hiragino Sans GB.ttc"),
            Path("/Library/Fonts/Arial Unicode.ttf"),
            Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        ]
    else:
        candidates = [
            Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"),
            Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"),
            Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ]
    for font_path in candidates:
        if font_path.is_file():
            return _escape_ffmpeg_filter_path(font_path)
    return None


def _video_encoder_candidates() -> Tuple[List[str], ...]:
    """按平台返回优先硬件加速与 libx264 兜底视频编码参数。"""
    fallback = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]
    if sys.platform == "darwin":
        return (["-c:v", "h264_videotoolbox", "-q:v", "65"], fallback)
    return (["-c:v", "h264_nvenc", "-preset", "p4"], fallback)


@functools.lru_cache(maxsize=1)
def pick_streaming_video_encoder() -> List[str]:
    """预先探测当前环境可用的最优 H.264 编码器，供流式 pipe 编码直接使用避免中途重试。"""
    fallback = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "19"]
    if not check_ffmpeg_available():
        return list(fallback)
    for candidate in _video_encoder_candidates():
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=black:s=64x64:d=0.04:r=25",
            *candidate,
            "-pix_fmt",
            "yuv420p",
            "-f",
            "null",
            "-",
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
            )
            if proc.returncode == 0:
                return list(candidate)
        except (OSError, subprocess.TimeoutExpired):
            continue
    return list(fallback)


def _measure_source_dialogue_profile(script: ProjectScript) -> tuple[float, float]:
    """Estimate (target_dbfs, room_wetness) from original dialogue stem when available."""
    default_dbfs, default_wet = -18.0, 0.10
    if not script.media.vocals_wav:
        return default_dbfs, default_wet
    try:
        vocals_path = config.resolve_media_path(script.media.vocals_wav)
    except ValueError:
        return default_dbfs, default_wet
    if not vocals_path.is_file():
        return default_dbfs, default_wet

    try:
        with wave.open(str(vocals_path), "rb") as wf:
            wav_dur = wf.getnframes() / float(max(1, wf.getframerate()))
    except (OSError, wave.Error, EOFError):
        return default_dbfs, default_wet

    active_dbs: list[float] = []
    decay_ratios: list[float] = []
    sample_segs = [s for s in script.segments if not s.keep_original and (s.end - s.start) >= 0.6][:15]
    for seg in sample_segs:
        end_t = min(seg.end, wav_dur)
        if end_t - seg.start < 0.5:
            continue
        try:
            samples, rate, _ = read_wav(vocals_path, start=seg.start, end=end_t)
        except (OSError, ValueError, wave.Error, EOFError):
            continue
        hop = max(1, round(rate * 0.02))
        frame_rms = [
            math.sqrt(sum(v * v for v in samples[i:i + hop]) / max(1, len(samples[i:i + hop])))
            for i in range(0, len(samples), hop)
        ]
        if not frame_rms:
            continue
        peak_rms = max(frame_rms)
        if peak_rms <= 1e-6:
            continue
        gate = max(10 ** (-45.0 / 20.0), peak_rms * 0.12)
        active = [r for r in frame_rms if r >= gate]
        silent = [r for r in frame_rms if r < gate]
        if not active:
            continue
        act_rms = math.sqrt(sum(r * r for r in active) / len(active))
        if act_rms > 0:
            active_dbs.append(20.0 * math.log10(act_rms))
            if silent:
                amb_rms = math.sqrt(sum(r * r for r in silent) / len(silent))
                decay_ratios.append(min(1.0, amb_rms / act_rms))

    if not active_dbs:
        return default_dbfs, default_wet
    target_dbfs = round(max(-21.0, min(-15.0, statistics.median(active_dbs))), 2)
    room_wetness = default_wet
    if decay_ratios:
        med_decay = statistics.median(decay_ratios)
        room_wetness = round(max(0.06, min(0.16, 0.06 + med_decay * 0.7)), 3)
    return target_dbfs, room_wetness


def normalize_clip_loudness(
    clip: AudioSegment,
    target_dbfs: float = -18.0,
    max_gain_db: float = 16.0,
    min_gain_db: float = -12.0,
    peak_ceiling_dbfs: float = -1.0,
) -> AudioSegment:
    """Align loudness on active speech chunks without distorting mostly-silent sentinel audio."""
    if len(clip) == 0 or clip.rms == 0 or clip.max_dBFS < -38.0:
        return clip
    threshold = clip.max_possible_amplitude * (10.0 ** (-45.0 / 20.0))
    chunk_ms = 20
    active_sq: list[float] = []
    total_chunks = 0
    for pos in range(0, len(clip), chunk_ms):
        chunk = clip[pos:pos + chunk_ms]
        total_chunks += 1
        if chunk.rms >= threshold:
            active_sq.append(float(chunk.rms) ** 2)
    if total_chunks == 0 or len(active_sq) / total_chunks < 0.15:
        return clip
    active_rms = math.sqrt(sum(active_sq) / len(active_sq))
    if active_rms <= 0:
        return clip
    current_dbfs = 20.0 * math.log10(active_rms / clip.max_possible_amplitude)
    if current_dbfs < -48.0:
        return clip
    desired_gain = max(min_gain_db, min(max_gain_db, target_dbfs - current_dbfs))
    headroom = peak_ceiling_dbfs - clip.max_dBFS
    applied_gain = min(desired_gain, headroom)
    out = clip.apply_gain(applied_gain) if abs(applied_gain) >= 0.25 else clip
    if len(out) >= 120:
        out = out.fade_in(12).fade_out(15)
    elif len(out) >= 80:
        fade_ms = max(8, _FADE_IN_OUT_MS)
        out = out.fade_in(fade_ms).fade_out(fade_ms)
    return out


_normalize_clip_loudness = normalize_clip_loudness


def _probe_wav_sample_rate(wav_path: Path, default: int = 44100) -> int:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            rate = wf.getframerate()
            if rate > 0:
                return rate
    except (OSError, wave.Error, EOFError):
        pass
    return default


def _probe_video_size(path: Path) -> Tuple[int, int]:
    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "json", str(path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20,
        )
        if proc.returncode == 0:
            streams = json.loads(proc.stdout).get("streams") or []
            if streams:
                w = int(streams[0].get("width") or 0)
                h = int(streams[0].get("height") or 0)
                if w > 0 and h > 0:
                    return w, h
    except (OSError, subprocess.SubprocessError, ValueError, TypeError):
        pass
    return 1920, 1080


def _subtitle_canvas(script: ProjectScript) -> Tuple[int, int]:
    """字幕画布跟随源视频分辨率，避免 PlayRes 与实际画面不一致导致字号/边距失真。"""
    if script.media.source_video:
        try:
            path = config.resolve_media_path(script.media.source_video)
        except ValueError:
            return 1920, 1080
        if path.is_file():
            return _probe_video_size(path)
    return 1920, 1080


def _resolve_render_window(
    timeline_duration: float,
    range_start: Optional[float] = None,
    range_end: Optional[float] = None,
) -> Tuple[float, float, bool]:
    """解析并校验导出时间窗口；未裁剪全片时返回 (0.0, timeline_duration, False)。"""
    if range_start is None and range_end is None:
        return 0.0, timeline_duration, False
    eff_start = max(0.0, float(range_start or 0.0))
    eff_end = timeline_duration if range_end is None else min(timeline_duration, float(range_end))
    if eff_end - eff_start < 0.1:
        raise ValueError("导出区间无效：结束时间必须大于开始时间（至少 0.1 秒）")
    is_ranged = eff_start > 0.001 or eff_end < timeline_duration - 0.001
    if not is_ranged:
        return 0.0, timeline_duration, False
    return round(eff_start, 3), round(eff_end, 3), True


def _occupied_audio_end(seg: Segment) -> float:
    """片段在成品人声轨里实际发声到的时刻，而不是被静音撑大的槽位尾部。"""
    if seg.keep_original:
        return seg.speech_cue.speech_end if seg.speech_cue else seg.end
    if seg.status == "ready" and seg.tts_wav and seg.actual_duration:
        return seg.dub_start + seg.actual_duration
    # 尚未配好的片段之后会占上自己的槽位，这里按整槽保守处理。
    return seg.dub_end


def _audible_collision(script: ProjectScript, seg: Segment, clip_end: float) -> Optional[Segment]:
    """溢出只有压到对方真实发声区间才算侵入；切分槽位重叠不等于语音重叠。"""
    for other in script.segments:
        if other.id == seg.id or other.dub_start >= clip_end or other.dub_end <= seg.dub_end:
            continue
        overlap = min(clip_end, _occupied_audio_end(other)) - max(seg.dub_end, other.dub_start)
        if overlap > config.EXPORT_COLLISION_TOLERANCE_SECONDS:
            return other
    return None


def _build_vocal_track(
    script: ProjectScript,
    project_dir: Path,
    *,
    timeline_duration: float | None = None,
    auto_fit_overflow: bool = False,
    range_start: float = 0.0,
    range_end: float | None = None,
) -> Path:
    """Mix complete clips with active loudness normalization and collision guards."""
    timeline_duration = script.media.duration if timeline_duration is None else timeline_duration
    if timeline_duration <= 0:
        raise RuntimeError("导出待审核：项目时长无效，无法安全安排配音。")
    eff_start, eff_end, is_ranged = _resolve_render_window(
        timeline_duration,
        range_start if range_start > 0.0 else None,
        range_end,
    )
    render_duration = max(0.1, eff_end - eff_start)
    total_ms = round(render_duration * 1000)

    ordered_segs = sorted(script.segments, key=lambda item: (item.dub_start, item.id))
    relevant_segs = (
        [seg for seg in ordered_segs if seg.dub_end > eff_start + 0.01 and seg.dub_start < eff_end - 0.01]
        if is_ranged
        else ordered_segs
    )
    for seg in relevant_segs:
        if seg.end > timeline_duration + 0.000001:
            raise RuntimeError(f"片段 #{seg.id} 导出待审核：原始时间范围超过媒体结尾。")

    target_dbfs, _ = _measure_source_dialogue_profile(script)

    frame_rate = 44100
    vocals_audio: Optional[AudioSegment] = None
    needs_vocals_audio = any(seg.keep_original for seg in relevant_segs)
    if script.media.vocals_wav:
        try:
            vocals_path = config.resolve_media_path(script.media.vocals_wav)
            if vocals_path.is_file():
                probed_sr = _probe_wav_sample_rate(vocals_path, default=0)
                if probed_sr > 0 and not needs_vocals_audio:
                    frame_rate = probed_sr
                else:
                    with vocals_path.open("rb") as source:
                        vocals_audio = AudioSegment.from_file(source)
                    frame_rate = vocals_audio.frame_rate
        except ValueError:
            vocals_audio = None

    vocal_track = AudioSegment.silent(duration=total_ms, frame_rate=frame_rate).set_channels(2)
    eff_start_ms = round(eff_start * 1000)
    eff_end_ms = round(eff_end * 1000)

    with tempfile.TemporaryDirectory(prefix="stagetts_mix_") as tmp_name:
        tmp_dir = Path(tmp_name)
        for seg in relevant_segs:
            pos_ms = max(0, round(seg.dub_start * 1000))
            if seg.keep_original:
                if vocals_audio is None:
                    continue
                abs_start_ms = max(eff_start_ms, pos_ms) if is_ranged else pos_ms
                abs_end_ms = min(len(vocals_audio), eff_end_ms if is_ranged else len(vocals_audio), max(pos_ms, int((seg.speech_cue.speech_end if seg.speech_cue else seg.end) * 1000)))
                if abs_end_ms <= abs_start_ms:
                    continue
                clip = vocals_audio[abs_start_ms:abs_end_ms]
                fade_ms = min(_KEEP_ORIG_FADE_MS, len(clip) // 4)
                if fade_ms >= 2:
                    clip = clip.fade_in(fade_ms).fade_out(fade_ms)
                if not seg.speech_cue:
                    clip = _normalize_clip_loudness(clip, target_dbfs=target_dbfs)
                rel_pos_ms = abs_start_ms - eff_start_ms if is_ranged else pos_ms
                vocal_track = vocal_track.overlay(clip, position=rel_pos_ms)
                continue

            if not seg.tts_wav or seg.status != "ready":
                continue
            try:
                tts_path = config.resolve_media_path(seg.tts_wav)
            except ValueError:
                continue
            if not tts_path.is_file():
                continue

            with tts_path.open("rb") as source:
                raw_clip = AudioSegment.from_wav(source)
            clip = raw_clip
            if seg.applied_speed_factor is None:
                # 旧项目的 WAV 仍沿用导出时变速。
                speed = seg.speed_factor
                raw_sec = len(raw_clip) / 1000.0
                slot_sec = max(0.05, seg.dub_end - seg.dub_start)
                if abs(speed - 1.0) < 0.01 and slot_sec * 1.02 < raw_sec <= slot_sec * config.MAX_GENTLE_SPEED:
                    speed = min(config.MAX_GENTLE_SPEED, round(raw_sec / slot_sec, 3))
                if abs(speed - 1.0) >= 0.02:
                    adjusted_path = apply_gentle_tempo(tts_path, speed, tmp_dir)
                    with adjusted_path.open("rb") as source:
                        clip = AudioSegment.from_wav(source)

            clip_dur = clip.frame_count() / clip.frame_rate
            clip_end = seg.dub_start + clip_dur
            boundary_limit = eff_end if (is_ranged and seg.end <= eff_end + 0.001) else timeline_duration
            if auto_fit_overflow and not seg.speech_cue:
                next_starts = [
                    other.start
                    for other in script.segments
                    if other.id != seg.id and other.start > seg.start
                ]
                next_start = min(next_starts) if next_starts else None
                safe_end = boundary_limit
                if next_start is not None:
                    guard_end = next_start - 0.03 if next_start - 0.03 > seg.start + 0.1 else next_start
                    safe_end = min(safe_end, guard_end)
                collides_next = clip_end > seg.dub_end and _audible_collision(script, seg, clip_end) is not None
                needs_fit = clip_end > boundary_limit + 0.000001 or collides_next
                if needs_fit and clip_end > safe_end and safe_end > seg.start + 0.1:
                    avail_sec = safe_end - seg.start
                    needed_speed = (clip_dur / avail_sec) * 1.008
                    if needed_speed <= 1.35:
                        fit_src = tmp_dir / f"fit_{seg.id}.wav"
                        with fit_src.open("wb") as fp:
                            clip.export(fp, format="wav")
                        fitted_path = apply_gentle_tempo(fit_src, needed_speed, tmp_dir)
                        with fitted_path.open("rb") as source:
                            clip = AudioSegment.from_wav(source)
                        clip_dur = clip.frame_count() / clip.frame_rate
                        clip_end = seg.dub_start + clip_dur
                        if safe_end < clip_end <= safe_end + 0.05:
                            limit_ms = max(50, int(avail_sec * 1000))
                            clip = clip[:limit_ms].fade_out(min(15, limit_ms))
                            clip_end = seg.dub_start + clip.frame_count() / clip.frame_rate

            if clip_end > timeline_duration + 0.000001:
                raise RuntimeError(
                    f"片段 #{seg.id} 导出待审核：完整配音超过媒体结尾 "
                    f"{clip_end - timeline_duration:.3f} 秒，不能截尾。"
                )
            if seg.speech_cue and clip_end > seg.dub_end + 0.001:
                raise RuntimeError(f"片段 #{seg.id} 超出配音时间窗，请重配或调整后再导出。")
            if clip_end > seg.dub_end:
                collision = _audible_collision(script, seg, clip_end)
                if collision is not None:
                    raise RuntimeError(
                        f"片段 #{seg.id} 导出待审核：完整配音侵入片段 #{collision.id}，"
                        "请调整配音或审核排程后导出。"
                    )
            if seg.speech_cue and seg.speech_cue.rms_dbfs is not None:
                from backend.services.speech_loudness import match_source_rms
                if seg.tts_source_rms_dbfs != seg.speech_cue.rms_dbfs:
                    clip = match_source_rms(clip, seg.speech_cue.rms_dbfs)
            else:
                clip = _normalize_clip_loudness(clip, target_dbfs=target_dbfs)

            if is_ranged:
                rel_pos_ms = pos_ms - eff_start_ms
                if rel_pos_ms < 0:
                    trim_head_ms = -rel_pos_ms
                    if trim_head_ms >= len(clip) - 20:
                        continue
                    clip = clip[trim_head_ms:]
                    if len(clip) >= 20:
                        clip = clip.fade_in(min(10, len(clip) // 4))
                    rel_pos_ms = 0
                if rel_pos_ms + len(clip) > total_ms:
                    avail_ms = total_ms - rel_pos_ms
                    if avail_ms <= 20:
                        continue
                    clip = clip[:avail_ms].fade_out(min(15, avail_ms))
                vocal_track = vocal_track.overlay(clip, position=rel_pos_ms)
            else:
                placed_frames = round(pos_ms * vocal_track.frame_rate / 1000)
                clip_frames = clip.frame_count() * vocal_track.frame_rate / clip.frame_rate
                if placed_frames + clip_frames > vocal_track.frame_count():
                    raise RuntimeError(f"片段 #{seg.id} 导出待审核：配音超出混音画布，不能截尾。")
                vocal_track = vocal_track.overlay(clip, position=pos_ms)

    dubbed_path = project_dir / "dubbed_vocals.wav"
    with dubbed_path.open("wb") as output:
        vocal_track.export(output, format="wav")
    return dubbed_path


@functools.lru_cache(maxsize=16)
def _ffmpeg_filter_help(filter_name: str) -> str:
    """查询本机 FFmpeg 滤镜帮助文本，若滤镜不存在则返回空字符串。"""
    try:
        probe = subprocess.run(
            ["ffmpeg", "-hide_banner", "-h", f"filter={filter_name}"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if probe.returncode != 0:
        return ""
    text = probe.stdout + probe.stderr
    if "Unknown filter" in text or f"Filter {filter_name}" not in text:
        return ""
    return text


def _ffmpeg_has_filter(filter_name: str) -> bool:
    return bool(_ffmpeg_filter_help(filter_name))


def _ffmpeg_filter_has_option(help_text: str, option: str) -> bool:
    for line in help_text.splitlines():
        name = line.strip().split("<", 1)[0].strip()
        if name == option:
            return True
    return False


def _amix_normalize_option(inputs: int = 2) -> str:
    """Return the amix no-renormalization option supported by the local FFmpeg."""
    text = _ffmpeg_filter_help("amix")
    if not text or "normalize" in text:
        return f"amix=inputs={inputs}:duration=first:normalize=0"
    if _ffmpeg_filter_has_option(text, "weights"):
        weights = " ".join(["1"] * inputs)
        return f"amix=inputs={inputs}:duration=first:weights={weights},volume={inputs}"
    return f"amix=inputs={inputs}:duration=first,volume={inputs}"


def _alimiter_filter() -> str:
    help_text = _ffmpeg_filter_help("alimiter")
    if not help_text:
        return "volume=0.98"
    options = ["limit=0.98"]
    if _ffmpeg_filter_has_option(help_text, "level"):
        options.append("level=0")
    if _ffmpeg_filter_has_option(help_text, "latency"):
        options.append("latency=1")
    return "alimiter=" + ":".join(options)


def _build_vocal_space_filter(room_wetness: float = 0.10) -> str:
    """Apply subtle EQ warmth, dynamic leveling, and early reflections so TTS sits inside the scene."""
    filters: list[str] = []
    if _ffmpeg_has_filter("highpass"):
        filters.append("highpass=f=75")
    if _ffmpeg_has_filter("equalizer"):
        filters.append("equalizer=f=3400:t=q:w=1.2:g=-1.4")
    if _ffmpeg_has_filter("lowpass"):
        filters.append("lowpass=f=15000")
    if _ffmpeg_has_filter("acompressor"):
        # Makeup compensates gentle compression + EQ cut so dialogue retains target loudness.
        filters.append("acompressor=threshold=-20dB:ratio=2.0:attack=12:release=140:makeup=2.8dB")
    if _ffmpeg_has_filter("aecho"):
        wet = max(0.05, min(0.16, float(room_wetness)))
        tap1 = round(wet, 3)
        tap2 = round(wet * 0.55, 3)
        filters.append(f"aecho=1.0:0.98:23|41:{tap1:.3f}|{tap2:.3f}")
    return ",".join(filters)


def _resolve_background_tracks(
    script: ProjectScript,
) -> Tuple[Optional[Tuple[Path, Path, Path]], Optional[Path]]:
    """优先解析独立三背景轨 (effects, music, singing)，否则回退单 bgm.wav。"""
    if script.media.cinematic_stems is not None:
        stem_urls = (
            script.media.cinematic_stems.effects,
            script.media.cinematic_stems.music,
            script.media.cinematic_stems.singing,
        )
        try:
            stem_paths = tuple(config.resolve_media_path(url) for url in stem_urls)
        except ValueError:
            stem_paths = ()
        if len(stem_paths) == 3 and all(path.is_file() for path in stem_paths):
            return (stem_paths[0], stem_paths[1], stem_paths[2]), None

    bgm_path: Optional[Path] = None
    if script.media.bgm_wav:
        try:
            candidate_bgm = config.resolve_media_path(script.media.bgm_wav)
            if candidate_bgm.is_file():
                bgm_path = candidate_bgm
        except ValueError:
            bgm_path = None
    if script.media.cinematic_stems is not None and bgm_path is None:
        raise FileNotFoundError("影视四轨的混合背景轨缺失，请重新分离后导出。")
    return None, bgm_path


def resolve_effective_auto_ducking(
    script: ProjectScript,
    auto_ducking: Optional[bool] = None,
) -> bool:
    """计算本次导出实际生效的自动闪避开关。"""
    requested = script.media.auto_ducking if auto_ducking is None else bool(auto_ducking)
    return requested and _ffmpeg_has_filter("sidechaincompress")


def _build_audio_mix_graph(
    vocal_idx: int,
    bg_inputs: Tuple[int, ...],
    sample_rate: int,
    script: ProjectScript,
    auto_ducking: Optional[bool] = None,
    *,
    room_wetness: float = 0.10,
) -> Tuple[List[str], str, bool]:
    """构建支持人声空间融合、四轨独立增益与 sidechain 自动闪避的 FFmpeg filter_complex。"""
    master = max(0.0, min(2.0, float(script.media.bgm_volume)))
    if script.parse_backend == "whisperx_diarizen":
        fmt = f"aformat=sample_rates={sample_rate}:channel_layouts=stereo"
        # Final mixes the already level-matched dialogue with the original background bed.
        if len(bg_inputs) == 1:
            (background,) = bg_inputs
            return ([f"[{vocal_idx}:a]{fmt}[voice]", f"[{background}:a]volume={master:.3f},{fmt}[bgm]",
                     f"[voice][bgm]{_amix_normalize_option(2)}[aout]"], "[aout]", False)
        chains = [f"[{vocal_idx}:a]{fmt}[voice]"]
        for position, index in enumerate(bg_inputs):
            chains.append(f"[{index}:a]volume={master:.3f},{fmt}[bg{position}]")
        inputs = "[voice]" + "".join(f"[bg{i}]" for i in range(len(bg_inputs)))
        chains.append(f"{inputs}{_amix_normalize_option(1 + len(bg_inputs))}[aout]")
        return chains, "[aout]", False
    sv = script.media.stem_volumes or StemVolumes()
    eff_gain = min(2.0, max(0.0, float(sv.effects)) * master)
    mus_gain = min(2.0, max(0.0, float(sv.music)) * master)
    sng_gain = min(2.0, max(0.0, float(sv.singing)) * master)

    effective_duck = resolve_effective_auto_ducking(script, auto_ducking)
    amix2 = _amix_normalize_option(2)
    amix3 = _amix_normalize_option(3)
    limiter = _alimiter_filter()
    fmt = f"aformat=sample_rates={sample_rate}:channel_layouts=stereo"
    space = _build_vocal_space_filter(room_wetness)
    vocal_fmt = f"{space},{fmt}" if space else fmt

    chains: List[str] = []
    if len(bg_inputs) == 3:
        eff_idx, mus_idx, sng_idx = bg_inputs
        if effective_duck:
            chains.extend([
                f"[{mus_idx}:a]volume={mus_gain:.3f},{fmt}[mus_f]",
                f"[{sng_idx}:a]volume={sng_gain:.3f},{fmt}[sng_f]",
                f"[mus_f][sng_f]{amix2}[ms_bed]",
                f"[{vocal_idx}:a]asplit=2[v_mix][v_sc]",
                f"[v_sc]{fmt}[v_sc_f]",
                "[ms_bed][v_sc_f]sidechaincompress=threshold=0.03:ratio=4:attack=25:release=300:makeup=1[ms_duck]",
                f"[{eff_idx}:a]volume={eff_gain:.3f},{fmt}[eff_f]",
                f"[ms_duck][eff_f]{amix2},{limiter}[bgm_ready]",
                f"[v_mix]{vocal_fmt}[v_mix_f]",
                f"[v_mix_f][bgm_ready]{amix2},{limiter}[aout]",
            ])
        else:
            chains.extend([
                f"[{eff_idx}:a]volume={eff_gain:.3f},{fmt}[eff_f]",
                f"[{mus_idx}:a]volume={mus_gain:.3f},{fmt}[mus_f]",
                f"[{sng_idx}:a]volume={sng_gain:.3f},{fmt}[sng_f]",
                f"[eff_f][mus_f][sng_f]{amix3},{limiter}[bgm_ready]",
                f"[{vocal_idx}:a]{vocal_fmt}[v_mix_f]",
                f"[v_mix_f][bgm_ready]{amix2},{limiter}[aout]",
            ])
        return chains, "[aout]", effective_duck

    (bgm_idx,) = bg_inputs
    if effective_duck:
        chains.extend([
            f"[{bgm_idx}:a]volume={master:.3f},{fmt}[bgm_f]",
            f"[{vocal_idx}:a]asplit=2[v_mix][v_sc]",
            f"[v_sc]{fmt}[v_sc_f]",
            "[bgm_f][v_sc_f]sidechaincompress=threshold=0.03:ratio=4:attack=25:release=300:makeup=1[bgm_duck]",
            f"[v_mix]{vocal_fmt}[v_mix_f]",
            f"[v_mix_f][bgm_duck]{amix2},{limiter}[aout]",
        ])
    else:
        chains.extend([
            f"[{bgm_idx}:a]volume={master:.3f},{fmt}[bgm_f]",
            f"[{vocal_idx}:a]{vocal_fmt}[v_mix_f]",
            f"[v_mix_f][bgm_f]{amix2},{limiter}[aout]",
        ])
    return chains, "[aout]", effective_duck


def _run_ffmpeg_cmd(cmd: List[str], cwd: Optional[Path] = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
        cwd=str(cwd) if cwd is not None else None,
    )


def _build_drawtext_filter() -> str:
    font_spec = _find_watermark_font()
    if font_spec:
        text_expr = "AI 合成语音 · StageTTS"
        font_arg = f"fontfile='{font_spec}':"
    else:
        text_expr = "AI Synthesized Voice - StageTTS"
        font_arg = ""

    return (
        f"drawtext={font_arg}text='{text_expr}':"
        "x=w-tw-24:y=h-th-24:fontsize=22:fontcolor=white@0.88:"
        "box=1:boxcolor=black@0.48:boxborderw=8"
    )


def _sanitize_output_filename(raw_name: Optional[str], expected_ext: str) -> str:
    """校验并规范化导出文件名，防止路径穿越、非法字符或 Windows 保留设备名。"""
    cleaned = (raw_name or "").strip()
    if not cleaned:
        return f"output{expected_ext}"
    if (
        "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned)
        or any(ch in '<>:"|?*' for ch in cleaned)
        or cleaned in {".", ".."}
    ):
        raise ValueError("输出文件名不能包含路径分隔符或非法字符")
    suffix = Path(cleaned).suffix.lower()
    if not suffix:
        cleaned = f"{cleaned}{expected_ext}"
    elif suffix != expected_ext:
        raise ValueError(f"当前模式导出文件后缀必须为 {expected_ext}")
    stem = Path(cleaned).stem
    first_part = cleaned.split(".", 1)[0].rstrip(" ")
    if (
        not stem
        or stem.endswith((" ", "."))
        or _WINDOWS_RESERVED_STEM_RE.match(stem)
        or _WINDOWS_RESERVED_STEM_RE.match(first_part)
    ):
        raise ValueError("输出文件名不能使用系统保留名称或以空格/点结尾")
    return cleaned


def _resolve_export_dir(raw_dir: Optional[str]) -> Optional[Path]:
    """校验并创建外部导出目录（必须为绝对路径或以 ~ 开头）。"""
    cleaned = (raw_dir or "").strip()
    if not cleaned:
        return None
    candidate = Path(cleaned).expanduser()
    if not candidate.is_absolute():
        raise ValueError("保存目录请填写绝对路径（支持 ~ 开头）")
    if candidate.exists() and not candidate.is_dir():
        raise ValueError(f"保存路径不是目录：{candidate}")
    try:
        candidate.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ValueError(f"无法创建保存目录 {candidate}：{exc}") from exc
    return candidate.resolve()


def _copy_file_atomic(src: Path, dest_dir: Path, filename: str) -> Path:
    """在目标目录内原子拷贝产物文件，兼容跨盘/跨分区移动。"""
    target = (dest_dir / filename).resolve()
    if target == src.resolve():
        return target
    with tempfile.TemporaryDirectory(dir=dest_dir, prefix=".stagetts_export_") as tmp_dir:
        tmp_file = Path(tmp_dir) / filename
        shutil.copyfile(src, tmp_file)
        tmp_file.replace(target)
    return target


def build_mixed_audio_track(
    script: ProjectScript,
    output_wav_path: Path,
    *,
    auto_ducking: Optional[bool] = None,
    auto_fit_overflow: bool = True,
    range_start: Optional[float] = None,
    range_end: Optional[float] = None,
    timeline_duration: Optional[float] = None,
) -> Tuple[Path, float, float, float]:
    """构建完整混音音频轨（四轨 BGM + 自动闪避 + 人声拼轨），返回 (wav_path, eff_start, eff_end, duration)。

    视频配音纯音频导出与 2.5D 虚拟舞台 MP4 导出 100% 共用此混音管线。
    """
    if not check_ffmpeg_available():
        raise RuntimeError("未在系统 PATH 中检测到 ffmpeg，请确认已安装 FFmpeg 6.x+。")

    max_seg_end = max((float(seg.end) for seg in script.segments), default=0.0)
    resolved_duration = max(
        float(timeline_duration if timeline_duration is not None else script.media.duration),
        max_seg_end,
    )
    if resolved_duration <= 0:
        raise ValueError("项目时长必须大于 0 才能构建混音轨")

    eff_start, eff_end, is_ranged = _resolve_render_window(resolved_duration, range_start, range_end)
    clip_dur = round(eff_end - eff_start, 3)

    project_dir: Path = config.WORKSPACE_DIR / script.project_id
    project_dir.mkdir(parents=True, exist_ok=True)
    stems_paths, bgm_path = _resolve_background_tracks(script)

    dubbed_vocals_path = _build_vocal_track(
        script,
        project_dir,
        timeline_duration=resolved_duration,
        auto_fit_overflow=auto_fit_overflow,
        range_start=eff_start if is_ranged else 0.0,
        range_end=eff_end if is_ranged else None,
    )
    vocal_sr = _probe_wav_sample_rate(dubbed_vocals_path, default=44100)
    _, room_wetness = _measure_source_dialogue_profile(script)

    def _bg_input_args(path: Path) -> List[str]:
        if is_ranged:
            return ["-ss", f"{eff_start:.3f}", "-t", f"{clip_dur:.3f}", "-i", str(path)]
        return ["-i", str(path)]

    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_wav_path.parent, prefix=".stagetts_audio_") as tmp_dir:
        tmp_wav = Path(tmp_dir) / output_wav_path.name
        if stems_paths is not None or bgm_path is not None:
            cmd = ["ffmpeg", "-y", "-i", str(dubbed_vocals_path)]
            if stems_paths is not None:
                for p in stems_paths:
                    cmd.extend(_bg_input_args(p))
                bg_inputs: Tuple[int, ...] = (1, 2, 3)
            else:
                assert bgm_path is not None
                cmd.extend(_bg_input_args(bgm_path))
                bg_inputs = (1,)
            chains, out_label, _ = _build_audio_mix_graph(
                vocal_idx=0,
                bg_inputs=bg_inputs,
                sample_rate=vocal_sr,
                script=script,
                auto_ducking=auto_ducking,
                room_wetness=room_wetness,
            )
            cmd.extend(["-filter_complex", ";".join(chains), "-map", out_label, str(tmp_wav)])
            proc = _run_ffmpeg_cmd(cmd)
            if proc.returncode != 0:
                raise RuntimeError(f"FFmpeg 音频混音失败: {proc.stderr[-600:]}")
        else:
            shutil.copyfile(dubbed_vocals_path, tmp_wav)
        if tmp_wav.is_file():
            tmp_wav.replace(output_wav_path)

    out_duration = probe_media_duration(output_wav_path) or clip_dur
    return output_wav_path, eff_start, eff_end, out_duration


def mix_and_render(
    script: ProjectScript,
    burn_watermark: bool = False,
    burn_subtitles: SubtitleBurnMode = "none",
    auto_ducking: Optional[bool] = None,
    output_filename: Optional[str] = None,
    *,
    auto_fit_overflow: bool = False,
    range_start: Optional[float] = None,
    range_end: Optional[float] = None,
) -> Tuple[str, float]:
    """执行 pydub 毫秒拼轨与 FFmpeg 混音封装导出（含空间融合、四轨混音与单次硬字幕烧录）。"""
    if not check_ffmpeg_available():
        raise RuntimeError("未在系统 PATH 中检测到 ffmpeg，请确认已安装 FFmpeg 6.x+。")

    source_video_path: Optional[Path] = None
    timeline_duration = script.media.duration
    if script.media.source_video:
        candidate_video = config.resolve_media_path(script.media.source_video)
        if candidate_video.is_file():
            source_video_path = candidate_video
            source_duration = probe_media_duration(candidate_video)
            if source_duration <= 0:
                raise RuntimeError("导出待审核：无法确认源视频时长，不能安全安排配音。")
            timeline_duration = min(timeline_duration, source_duration)

    eff_start, eff_end, is_ranged = _resolve_render_window(timeline_duration, range_start, range_end)
    clip_dur = round(eff_end - eff_start, 3)

    is_audio_export = script.mode == "virtual_stage" and source_video_path is None
    if not is_audio_export and source_video_path is None:
        raise FileNotFoundError(
            f"未找到源视频文件 ({script.media.source_video})，无法封装 output.mp4"
        )
    out_ext = ".wav" if is_audio_export else ".mp4"
    default_name = f"output_{eff_start:.1f}s-{eff_end:.1f}s{out_ext}" if is_ranged else None
    target_filename = _sanitize_output_filename(output_filename or default_name, out_ext)
    if not is_audio_export and burn_subtitles != "none" and not _ffmpeg_has_filter("ass"):
        raise RuntimeError("当前 FFmpeg 未编译 libass (ass) 滤镜，无法烧录 ASS 硬字幕。")

    project_dir: Path = config.WORKSPACE_DIR / script.project_id
    project_dir.mkdir(parents=True, exist_ok=True)
    stems_paths, bgm_path = _resolve_background_tracks(script)
    output_path = (project_dir / target_filename).resolve()
    protected_paths = {
        (project_dir / "vocals.wav").resolve(),
        (project_dir / "bgm.wav").resolve(),
        (project_dir / "dubbed_vocals.wav").resolve(),
    }
    if source_video_path is not None:
        protected_paths.add(source_video_path.resolve())
    if bgm_path is not None:
        protected_paths.add(bgm_path.resolve())
    if stems_paths is not None:
        protected_paths.update(p.resolve() for p in stems_paths)
    if Path(target_filename).stem.lower() == "input" or output_path in protected_paths:
        raise ValueError(f"输出文件名 {target_filename} 与项目源文件或分轨文件冲突，请更换文件名")

    # 模式 B 虚拟舞台若无源视频文件，导出完整混音音频（复用 build_mixed_audio_track）
    if is_audio_export:
        _, _, _, out_duration = build_mixed_audio_track(
            script,
            output_path,
            auto_ducking=auto_ducking,
            auto_fit_overflow=auto_fit_overflow,
            range_start=eff_start if is_ranged else None,
            range_end=eff_end if is_ranged else None,
            timeline_duration=timeline_duration,
        )
        return f"/workspace/{script.project_id}/{target_filename}", out_duration

    dubbed_vocals_path = _build_vocal_track(
        script,
        project_dir,
        timeline_duration=timeline_duration,
        auto_fit_overflow=auto_fit_overflow,
        range_start=eff_start if is_ranged else 0.0,
        range_end=eff_end if is_ranged else None,
    )
    vocal_sr = _probe_wav_sample_rate(dubbed_vocals_path, default=44100)
    _, room_wetness = _measure_source_dialogue_profile(script)

    def _bg_input_args(path: Path) -> List[str]:
        if is_ranged:
            return ["-ss", f"{eff_start:.3f}", "-t", f"{clip_dur:.3f}", "-i", str(path)]
        return ["-i", str(path)]

    assert source_video_path is not None
    output_mp4 = output_path
    base_inputs: List[str] = ["ffmpeg", "-y"]
    if is_ranged:
        base_inputs.extend(["-ss", f"{eff_start:.3f}", "-t", f"{clip_dur:.3f}"])
    base_inputs.extend(["-i", str(source_video_path), "-i", str(dubbed_vocals_path)])
    if stems_paths is not None:
        for p in stems_paths:
            base_inputs.extend(_bg_input_args(p))
        chains, out_label, _ = _build_audio_mix_graph(
            vocal_idx=1,
            bg_inputs=(2, 3, 4),
            sample_rate=vocal_sr,
            script=script,
            auto_ducking=auto_ducking,
            room_wetness=room_wetness,
        )
        audio_filter: Optional[str] = ";".join(chains)
        audio_map = ["-map", "0:v:0", "-map", out_label]
    elif bgm_path is not None:
        base_inputs.extend(_bg_input_args(bgm_path))
        chains, out_label, _ = _build_audio_mix_graph(
            vocal_idx=1,
            bg_inputs=(2,),
            sample_rate=vocal_sr,
            script=script,
            auto_ducking=auto_ducking,
            room_wetness=room_wetness,
        )
        audio_filter = ";".join(chains)
        audio_map = ["-map", "0:v:0", "-map", out_label]
    else:
        audio_filter = None
        audio_map = ["-map", "0:v:0", "-map", "1:a:0"]

    with tempfile.TemporaryDirectory(dir=project_dir, prefix=".stagetts_render_") as render_tmp:
        render_dir = Path(render_tmp)
        tmp_mp4 = render_dir / target_filename
        video_filters: List[str] = []
        if burn_subtitles != "none":
            canvas_w, canvas_h = _subtitle_canvas(script)
            ass_path = write_ass_file(
                script,
                burn_subtitles,
                project_dir / "subtitles.ass",
                range_start=eff_start if is_ranged else None,
                range_end=eff_end if is_ranged else None,
                width=canvas_w,
                height=canvas_h,
            )
            video_filters.append(_ass_filter_relative(ass_path, project_dir))
        if burn_watermark:
            video_filters.append(_build_drawtext_filter())

        if not video_filters and not is_ranged:
            cmd = list(base_inputs)
            if audio_filter:
                cmd.extend(["-filter_complex", audio_filter])
            cmd.extend(audio_map)
            cmd.extend(["-c:v", "copy", "-c:a", "aac", "-b:a", "192k", str(tmp_mp4)])
            proc = _run_ffmpeg_cmd(cmd)
            if proc.returncode != 0:
                raise RuntimeError(f"FFmpeg 无损封装失败: {proc.stderr[-600:]}")
        else:
            vf_expr = ",".join(video_filters)
            for video_codec_args in _video_encoder_candidates():
                cmd = list(base_inputs)
                if audio_filter:
                    cmd.extend(["-filter_complex", audio_filter])
                cmd.extend(audio_map)
                if vf_expr:
                    cmd.extend(["-vf", vf_expr])
                cmd.extend(video_codec_args)
                cmd.extend(["-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k"])
                if is_ranged:
                    cmd.append("-shortest")
                cmd.append(str(tmp_mp4))
                proc = _run_ffmpeg_cmd(cmd, cwd=project_dir)
                if proc.returncode == 0:
                    break
            else:
                raise RuntimeError(f"FFmpeg 视频重编码导出失败: {proc.stderr[-600:]}")
        if tmp_mp4.is_file():
            tmp_mp4.replace(output_mp4)

    out_duration = probe_media_duration(output_mp4) or clip_dur
    return f"/workspace/{script.project_id}/{target_filename}", out_duration


def export_project_deliverables(
    script: ProjectScript,
    *,
    burn_watermark: bool = False,
    burn_subtitles: SubtitleBurnMode = "none",
    export_ass_sidecar: Optional[SubtitleLayout] = None,
    auto_ducking: Optional[bool] = None,
    auto_fit_overflow: bool = False,
    output_filename: Optional[str] = None,
    output_dir: Optional[str] = None,
    range_start: Optional[float] = None,
    range_end: Optional[float] = None,
) -> Dict[str, Any]:
    """导出成片与可选外挂 ASS 字幕，并按需原子落盘至用户指定本机目录。"""
    target_dir = _resolve_export_dir(output_dir)
    has_source_video = bool(
        script.media.source_video and config.resolve_media_path(script.media.source_video).is_file()
    )
    is_audio_export = script.mode == "virtual_stage" and not has_source_video
    effective_watermark = False if is_audio_export else burn_watermark
    effective_burn_subtitles: SubtitleBurnMode = "none" if is_audio_export else burn_subtitles

    output_url, duration = mix_and_render(
        script,
        burn_watermark=effective_watermark,
        burn_subtitles=effective_burn_subtitles,
        auto_ducking=auto_ducking,
        output_filename=output_filename,
        auto_fit_overflow=auto_fit_overflow,
        range_start=range_start,
        range_end=range_end,
    )
    workspace_output = config.resolve_media_path(output_url)
    saved_path = (
        _copy_file_atomic(workspace_output, target_dir, workspace_output.name)
        if target_dir is not None
        else workspace_output
    )

    subtitle_url: Optional[str] = None
    subtitle_saved_path: Optional[str] = None
    if export_ass_sidecar is not None:
        ass_name = f"{workspace_output.stem}.ass"
        workspace_ass = workspace_output.parent / ass_name
        eff_start, eff_end, is_ranged = _resolve_render_window(
            script.media.duration, range_start, range_end,
        )
        canvas_w, canvas_h = _subtitle_canvas(script)
        write_ass_file(
            script,
            export_ass_sidecar,
            workspace_ass,
            range_start=eff_start if is_ranged else None,
            range_end=eff_end if is_ranged else None,
            width=canvas_w,
            height=canvas_h,
        )
        subtitle_url = f"/workspace/{script.project_id}/{ass_name}"
        copied_ass = (
            _copy_file_atomic(workspace_ass, target_dir, ass_name)
            if target_dir is not None
            else workspace_ass
        )
        subtitle_saved_path = str(copied_ass)

    return {
        "output_video": output_url,
        "duration": duration,
        "burn_watermark": effective_watermark,
        "burn_subtitles": effective_burn_subtitles,
        "auto_ducking": resolve_effective_auto_ducking(script, auto_ducking),
        "saved_path": str(saved_path),
        "subtitle_url": subtitle_url,
        "subtitle_saved_path": subtitle_saved_path,
    }
