"""GPT-SoVITS 推理客户端：按说话人分组批量合成 + 动态情绪参考音频路由。"""

from __future__ import annotations

import hashlib
import inspect
import io
import math
import re
import tempfile
import wave
from array import array
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import httpx
import yaml
from pydub import AudioSegment

from backend import config
from backend.schemas import (
    CharacterConfig,
    EmotionRef,
    ProjectScript,
    Segment,
)
from backend.services.emotion_routing import (
    _non_overlapping_ids,
    _resolve_project_vocals,
    extract_segment_acoustics,
)
from backend.services.media_mixer import (
    _measure_source_dialogue_profile,
    apply_gentle_tempo,
    normalize_clip_loudness,
)
from backend.services.pause_alignment import assemble_island_wavs, plan_segment_pause_synthesis
from backend.services.references import automatic_reference, reference_unavailable_reason
from backend.services.speech_loudness import match_wav_to_source_rms
from backend.services.text_normalization import prepare_final_tts_text
from backend.services.task_runner import ensure_tts_running, gpu_task_guard
from backend.services.text_normalization import (
    deterministic_seed,
    normalize_tts_lang,
    prepare_tts_text,
)

_SHORT_UTTERANCE_UNITS = 6
_DEFAULT_SYNTH_TARGET_DBFS = -19.0

_EMOTION_SAMPLING: dict[str, dict[str, float | int]] = {
    "whisper": {"top_k": 12, "top_p": 0.88, "temperature": 0.80},
    "sad": {"top_k": 18, "top_p": 0.94, "temperature": 0.94},
    "neutral": {"top_k": 15, "top_p": 0.92, "temperature": 0.88},
    "happy": {"top_k": 18, "top_p": 0.95, "temperature": 0.95},
    "angry": {"top_k": 18, "top_p": 0.95, "temperature": 0.95},
}


class TTSServiceUnavailableError(RuntimeError):
    """GPT-SoVITS 推理服务不可达或响应超时。"""


# Only track components that StageTTS changed. None marks an uncertain switch.
_active_weights: dict[tuple[str, str], str | None] = {}
_restore_weights: dict[tuple[str, str], str] = {}


def reset_active_weights_cache() -> None:
    """GPT-SoVITS 按需重启后清空模块级权重缓存。"""
    _active_weights.clear()
    _restore_weights.clear()


def _active_tts_engine() -> str:
    from backend.services.tts_settings import read_tts_engine

    return read_tts_engine()


def _tts_base_url(engine: str | None = None) -> str:
    selected = engine or _active_tts_engine()
    return config.tts_api_url(selected)


def check_tts_service(timeout: float = 1.5) -> bool:
    """快速探测当前已选配音推理服务是否在线。"""
    try:
        resp = httpx.get(f"{_tts_base_url()}/", timeout=timeout)
        return resp.status_code < 500
    except httpx.HTTPError:
        return False


def _wav_seconds(path: Path) -> float:
    """Return duration of a WAV file, or 0.0 if unreadable."""
    try:
        with wave.open(str(path), "rb") as wf:
            rate = wf.getframerate()
            return wf.getnframes() / float(rate) if rate > 0 else 0.0
    except (OSError, wave.Error, EOFError):
        return 0.0


def _is_valid_reference(
    ref: EmotionRef | None,
    path: Path | None,
    *,
    min_sec: float = 3.0,
    max_sec: float | None = 10.0,
) -> bool:
    """Check that a reference clip exists, is decodable, and within duration bounds."""
    if ref is None or path is None or not path.is_file():
        return False
    if not (ref.text or "").strip() or not (ref.lang or "").strip():
        return False
    dur = _wav_seconds(path)
    if dur < min_sec:
        return False
    return max_sec is None or dur <= max_sec


def _pick_reference(
    script: ProjectScript,
    character: CharacterConfig | None,
    segment: Segment,
    *,
    min_sec: float,
    max_sec: float | None,
) -> tuple[EmotionRef, Path] | None:
    def _usable(ref: EmotionRef | None) -> Path | None:
        if ref is None or not (ref.text or "").strip() or not (ref.lang or "").strip():
            return None
        try:
            path = config.resolve_media_path(ref.wav)
        except ValueError:
            return None
        return path if _is_valid_reference(ref, path, min_sec=min_sec, max_sec=max_sec) else None

    if character:
        refs = character.emotion_refs
        # 1. Exact emotion ref configured on character takes top priority.
        exact = refs.get(segment.emotion)
        exact_path = _usable(exact)
        if exact is not None and exact_path is not None:
            return exact, exact_path

        fallback_ordered = [
            (ref, _usable(ref))
            for emotion in dict.fromkeys(("neutral", *refs))
            if (ref := refs.get(emotion)) is not None
        ]
        valid_fallbacks = [(ref, path) for ref, path in fallback_ordered if path is not None]

        # 2. If character has no configured refs in bounds, try automatic clip before neutral fallback.
        if not valid_fallbacks:
            auto_emotion = automatic_reference(script, segment.speaker, emotion=segment.emotion)
            auto_path = _usable(auto_emotion)
            if auto_emotion is not None and auto_path is not None:
                return auto_emotion, auto_path
        # 3. Fall back to character's configured neutral/other ref.
        if valid_fallbacks:
            return valid_fallbacks[0]

    auto_ref = automatic_reference(script, segment.speaker, emotion=segment.emotion)
    auto_path = _usable(auto_ref)
    if auto_ref is not None and auto_path is not None:
        return auto_ref, auto_path
    return None


def _resolve_ref_for_segment(
    script: ProjectScript, character: CharacterConfig | None, segment: Segment,
) -> tuple[EmotionRef, Path] | None:
    if script.parse_backend == "whisperx_diarizen":
        references = character.emotion_refs if character else {}
        candidates = []
        if segment.emotion != "neutral" and (exact := references.get(segment.emotion)) is not None:
            candidates.append(exact)
        candidates.append(references.get("neutral"))
        for ref in candidates:
            if ref is not None:
                try:
                    path = config.resolve_media_path(ref.wav)
                    if _is_valid_reference(ref, path, min_sec=3.0, max_sec=10.0):
                        return ref, path
                except (ValueError, OSError):
                    pass

        preview = automatic_reference(script, segment.speaker)
        candidates = [preview, *(references.get(key) for key in sorted(references) if key != "neutral")]
        for ref in candidates:
            if ref is None:
                continue
            try:
                path = config.resolve_media_path(ref.wav)
                if _is_valid_reference(ref, path, min_sec=3.0, max_sec=10.0):
                    fixed = EmotionRef(wav=ref.wav, text=ref.text, lang=ref.lang)
                    if character is not None:
                        character.emotion_refs["neutral"] = fixed
                    return fixed, path
            except (ValueError, OSError):
                continue
        return None

    return (
        _pick_reference(script, character, segment, min_sec=3.0, max_sec=10.0)
        or _pick_reference(script, character, segment, min_sec=0.5, max_sec=None)
    )


def _supports_aux_ref_audio(engine: str) -> bool:
    """GPT-SoVITS only supports multi-ref aux_ref_audio_paths on v1/v2/v2Pro/v2ProPlus.

    V3/V4/V5 flow-matching models store raw_audio in prompt_cache; passing aux_ref_audio_paths
    overwrites prompt_cache['raw_audio'] with the last auxiliary clip while keeping the primary
    ref's prompt_semantic, causing CFMV5 mel mismatch and garbled static audio.
    """
    if not config.is_gpt_sovits_engine(engine) or engine == "gpt_sovits_v5":
        return False
    _, _, config_path = config.gpt_sovits_runtime(engine)
    if config_path:
        try:
            settings = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
            version = str((settings.get("custom") or {}).get("version") or "").strip().lower()
            if version.startswith(("v3", "v4", "v5")):
                return False
        except (OSError, yaml.YAMLError, AttributeError, TypeError):
            pass
    return True


def _default_weights(engine: str = "gpt_sovits") -> dict[str, str | None]:
    _, _, config_path = config.gpt_sovits_runtime(engine)
    weights = {}
    if config_path:
        try:
            settings = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
            custom = settings.get("custom") or {}
            version = settings.get(custom.get("version", "v2")) or {}
            weights = {**version, **{key: value for key, value in custom.items() if value}}
        except (OSError, yaml.YAMLError, AttributeError, TypeError):
            pass
    defaults = {"gpt": str(weights.get("t2s_weights_path") or "") or None,
                "sovits": str(weights.get("vits_weights_path") or "") or None}
    if engine == "gpt_sovits":
        defaults["gpt"] = config.TTS_DEFAULT_GPT_WEIGHTS or defaults["gpt"]
        defaults["sovits"] = config.TTS_DEFAULT_SOVITS_WEIGHTS or defaults["sovits"]
    return defaults


def _set_weight(
    client: httpx.Client, kind: str, custom: str, default: str | None, *, engine: str = "gpt_sovits",
) -> None:
    key = engine, kind
    if not custom and key not in _active_weights:
        return
    baseline = _restore_weights.get(key) or config.resolve_weights_path(default or "", engine=engine)
    desired = config.resolve_weights_path(custom, engine=engine) if custom else baseline
    if key not in _active_weights and desired == baseline:
        return
    if not baseline:
        raise RuntimeError(f"缺少默认 {kind.upper()} 权重")
    if _active_weights.get(key) != desired:
        _restore_weights[key] = baseline
        _active_weights[key] = None
        try:
            response = client.get(
                f"{_tts_base_url(engine)}/set_{kind}_weights",
                params={"weights_path": desired}, timeout=config.TTS_TIMEOUT_SEC,
            )
        except httpx.HTTPError as exc:
            raise TTSServiceUnavailableError(f"无法连接 GPT-SoVITS {kind.upper()} 权重接口") from exc
        if response.status_code != 200:
            raise RuntimeError(f"切换 {kind.upper()} 权重失败 ({response.status_code}): {response.text[:300]}")
    if desired == baseline:
        _active_weights.pop(key, None)
        _restore_weights.pop(key, None)
    else:
        _active_weights[key] = desired


def _switch_weights(
    client: httpx.Client, defaults: dict[str, str | None], gpt: str | None, sovits: str | None,
    *, engine: str = "gpt_sovits",
) -> None:
    requested = {"sovits": (sovits or "").strip(), "gpt": (gpt or "").strip()}
    missing = [kind.upper() for kind, path in requested.items() if path and not defaults[kind]]
    if missing:
        raise RuntimeError(f"请先配置 GPT-SoVITS 的默认 {' / '.join(missing)} 权重，以便切换后恢复")
    # Loading SoVITS can change the active model version.
    for kind, path in requested.items():
        _set_weight(client, kind, path, defaults[kind], engine=engine)


@contextmanager
def _weight_scope(
    client: httpx.Client, errors: list[str], engine: str,
) -> Iterator[dict[str, str | None]]:
    defaults = _default_weights(engine)
    try:
        yield defaults
    finally:
        for kind in ("sovits", "gpt"):
            try:
                _set_weight(client, kind, "", defaults[kind], engine=engine)
            except TTSServiceUnavailableError:
                break
            except RuntimeError as exc:
                errors.append(f"恢复默认权重失败：{exc}")


def measure_wav_duration(wav_path: Path) -> float:
    """精确测量合成 WAV 文件时长（秒）。"""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            rate = wf.getframerate()
            if rate > 0:
                return round(wf.getnframes() / float(rate), 3)
    except (wave.Error, EOFError):
        pass
    with wav_path.open("rb") as source:
        audio = AudioSegment.from_wav(source)
    return round(len(audio) / 1000.0, 3)


def _slice_aux_wav_cached(
    vocals_path: Path,
    project_id: str,
    seg: Segment,
) -> Path | None:
    """Slice and cache a clean 32kHz mono clip for multi-reference timbre fusion."""
    refs_dir = (config.WORKSPACE_DIR / project_id / "references").resolve()
    ws_root = config.WORKSPACE_DIR.resolve()
    if ws_root not in refs_dir.parents:
        return None
    try:
        stat = vocals_path.stat()
        with wave.open(str(vocals_path), "rb") as wf:
            rate = wf.getframerate()
            channels = wf.getnchannels()
            width = wf.getsampwidth()
            total_frames = wf.getnframes()
            start_frame = max(0, round(seg.start * rate))
            end_frame = min(total_frames, round(seg.end * rate))
            if end_frame - start_frame < round(3.0 * rate) or end_frame - start_frame > round(10.0 * rate):
                return None
            key = (str(vocals_path), stat.st_mtime_ns, start_frame, end_frame)
            name = f"aux_{hashlib.sha256(repr(key).encode()).hexdigest()[:20]}.wav"
            out_path = refs_dir / name
            if out_path.is_file():
                return out_path
            refs_dir.mkdir(parents=True, exist_ok=True)
            wf.setpos(start_frame)
            frames = wf.readframes(end_frame - start_frame)
    except (OSError, wave.Error, EOFError, ValueError):
        return None

    try:
        audio = AudioSegment(
            data=frames,
            sample_width=width,
            frame_rate=rate,
            channels=channels,
        ).set_channels(1).set_frame_rate(32000).set_sample_width(2)
        with tempfile.TemporaryDirectory(dir=refs_dir) as tmp_dir:
            tmp_file = Path(tmp_dir) / name
            with tmp_file.open("wb") as fp:
                audio.export(fp, format="wav")
            tmp_file.replace(out_path)
        return out_path
    except (OSError, ValueError):
        return None


def _collect_aux_ref_paths(
    script: ProjectScript,
    character: CharacterConfig | None,
    speaker: str,
    primary_ref_path: Path | None,
    *,
    acoustics: dict[int, dict] | None = None,
    max_aux: int = 3,
) -> list[Path]:
    """Gather up to `max_aux` distinct clean speaker clips for GPT-SoVITS timbre fusion."""
    if primary_ref_path is None or speaker == "UNKNOWN":
        return []
    primary_resolved = primary_ref_path.resolve()
    chosen: list[Path] = []
    seen: set[Path] = {primary_resolved}

    if character is not None:
        for ref in character.emotion_refs.values():
            if not ref or not ref.wav:
                continue
            try:
                candidate = config.resolve_media_path(ref.wav).resolve()
            except ValueError:
                continue
            if candidate not in seen and candidate.is_file():
                seen.add(candidate)
                chosen.append(candidate)
                if len(chosen) >= max_aux:
                    return chosen

    vocals_path = _resolve_project_vocals(script)
    if vocals_path is None:
        return chosen
    hints = acoustics if acoustics is not None else extract_segment_acoustics(script, use_ser=False, allow_gpu_ser=False)
    clean_ids = _non_overlapping_ids(script.segments)
    pool = [
        seg for seg in script.segments
        if (
            seg.speaker == speaker
            and seg.id in clean_ids
            and not seg.keep_original
            and seg.orig_text.strip()
            and not seg.speaker_needs_review
            and 3.0 <= (seg.end - seg.start) <= 10.0
        )
    ]
    pool.sort(
        key=lambda seg: (
            -(float((hints.get(seg.id) or {}).get("clarity_score") or 0.5)),
            abs((seg.end - seg.start) - 5.5),
            seg.id,
        )
    )
    for seg in pool:
        if len(chosen) >= max_aux:
            break
        sliced = _slice_aux_wav_cached(vocals_path, script.project_id, seg)
        if sliced is not None:
            resolved = sliced.resolve()
            if resolved not in seen and resolved.is_file():
                seen.add(resolved)
                chosen.append(resolved)
    return chosen


def wav_edge_activity_metrics(
    wav_path: Path, *, silence_thresh_db: float = -44.0
) -> tuple[float, float, float, float] | None:
    """Measure (lead_silence, tail_silence, active_ratio, longest_internal_silence) on a PCM16 WAV."""
    if not wav_path.is_file():
        return None
    try:
        with wave.open(str(wav_path), "rb") as wf:
            rate = wf.getframerate()
            channels = wf.getnchannels()
            width = wf.getsampwidth()
            nframes = wf.getnframes()
            if rate <= 0 or channels <= 0 or width != 2 or nframes <= 0:
                return None
            raw = wf.readframes(nframes)
    except (OSError, wave.Error, EOFError):
        return None

    hop = max(1, round(rate * 0.02))
    hop_sec = hop / float(rate)
    samples = array("h")
    samples.frombytes(raw)
    stride = hop * channels
    rms_list: list[float] = []
    for pos in range(0, len(samples) - stride + 1, stride):
        sq = 0.0
        for idx in range(pos, pos + stride, channels):
            v = sum(samples[idx + ch] for ch in range(channels)) / (channels * 32768.0)
            sq += v * v
        rms_list.append(math.sqrt(sq / hop))
    if not rms_list:
        return None
    peak = max(rms_list)
    total = round(len(rms_list) * hop_sec, 3)
    if peak <= 1e-4:
        return (total, 0.0, 0.0, total)
    gate = max(10 ** (silence_thresh_db / 20.0), peak * 0.06)
    active_indices = [idx for idx, val in enumerate(rms_list) if val >= gate]
    if not active_indices:
        return (total, 0.0, 0.0, total)
    lead = round(active_indices[0] * hop_sec, 3)
    tail = round((len(rms_list) - 1 - active_indices[-1]) * hop_sec, 3)
    active_ratio = round(len(active_indices) / float(len(rms_list)), 3)
    longest = current = 0
    for val in rms_list[active_indices[0]:active_indices[-1] + 1]:
        current = current + 1 if val < gate else 0
        longest = max(longest, current)
    return lead, tail, active_ratio, round(longest * hop_sec, 3)


def compress_internal_silence(
    wav_path: Path,
    *,
    max_silence_sec: float | None = None,
    keep_sec: float | None = None,
) -> float:
    """Deterministically shorten dead internal pauses (> max_silence_sec) to keep_sec.

    No re-synthesis or LLM rewrite: TTS engines insert long comma pauses that no
    duration check on edges can see. Returns seconds removed (0 when unchanged).
    """
    max_silence = config.SYNTH_INTERNAL_SILENCE_MAX_SECONDS if max_silence_sec is None else max_silence_sec
    keep = config.SYNTH_INTERNAL_SILENCE_KEEP_SECONDS if keep_sec is None else keep_sec
    try:
        with wav_path.open("rb") as fp:
            audio = AudioSegment.from_wav(fp)
    except Exception:
        return 0.0
    if len(audio) < 600 or audio.rms == 0:
        return 0.0
    chunk_ms = 20
    rms_list = [audio[pos:pos + chunk_ms].rms for pos in range(0, len(audio), chunk_ms)]
    peak = max(rms_list) if rms_list else 0
    # 与响度测量同口径：相对门限，避免低电平呼吸噪声把长静音「伪装」成有声。
    thresh = max(audio.max_possible_amplitude * (10 ** (-44.0 / 20.0)), peak * 0.06)
    active = [pos for pos, rms in zip(range(0, len(audio), chunk_ms), rms_list) if rms >= thresh]
    if not active:
        return 0.0
    first, last = active[0], min(len(audio), active[-1] + chunk_ms)
    runs: list[tuple[int, int]] = []
    run_start: int | None = None
    for pos, rms in zip(range(first, last, chunk_ms), rms_list[first // chunk_ms:last // chunk_ms + 1]):
        silent = rms < thresh
        if silent and run_start is None:
            run_start = pos
        elif not silent and run_start is not None:
            runs.append((run_start, pos))
            run_start = None
    removed_ms = 0
    pieces: list[AudioSegment] = []
    cursor = 0
    for start, end in runs:
        run_ms = end - start
        if run_ms / 1000.0 <= max_silence:
            continue
        cut_from = start + round(keep * 1000 / 2)
        cut_to = end - round(keep * 1000 / 2)
        if cut_to <= cut_from:
            continue
        pieces.append(audio[cursor:cut_from])
        removed_ms += cut_to - cut_from
        cursor = cut_to
    if removed_ms < 200:
        return 0.0
    pieces.append(audio[cursor:])
    out = pieces[0]
    for piece in pieces[1:]:
        out = out.append(piece, crossfade=8)
    tmp = wav_path.with_name(wav_path.stem + "_sil.wav")
    try:
        with tmp.open("wb") as fp:
            out.export(fp, format="wav")
        tmp.replace(wav_path)
    except (OSError, ValueError):
        tmp.unlink(missing_ok=True)
        return 0.0
    return round(removed_ms / 1000.0, 3)


def _leading_silence_seconds(wav_bytes: bytes, *, silence_thresh_db: float = -46.0) -> float:
    try:
        audio = AudioSegment.from_wav(io.BytesIO(wav_bytes))
    except Exception:
        return 0.0
    if len(audio) <= 100 or audio.rms == 0:
        return 0.0
    thresh = audio.max_possible_amplitude * (10.0 ** (silence_thresh_db / 20.0))
    for pos in range(0, len(audio), 20):
        if audio[pos:pos + 20].rms >= thresh:
            return pos / 1000.0
    return len(audio) / 1000.0


def _wav_duration_bytes(wav_bytes: bytes) -> float:
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            rate = wf.getframerate()
            return (wf.getnframes() / float(rate)) if rate > 0 else 0.0
    except Exception:
        return 0.0


_LATIN_RUN_RE = re.compile(r"[A-Za-z0-9]+")


def _latin_run_units(run: str) -> int:
    # 全大写短词逐字母念（GPU 三拍），其余按音节估算：Anthropic 不该占 9 个汉字的时长。
    if run.isupper() and len(run) <= 5:
        return len(run)
    return max(1, round(len(run) / 3))


def _spoken_unit_count(text: str, text_lang: str) -> int:
    """Count spoken CJK characters or whitespace-separated words without punctuation."""
    base_lang = normalize_tts_lang(text_lang).removeprefix("all_").split("-")[0]
    cjk = base_lang in {"zh", "ja", "yue", "ko"}
    cleaned = re.sub(r"[\s，。！？；…,.!?;\"'“”‘’（）()]+", "", text or "")
    if not cjk:
        return len(cleaned.split()) if cleaned else 0
    latin_units = sum(_latin_run_units(run) for run in _LATIN_RUN_RE.findall(cleaned))
    return len(_LATIN_RUN_RE.sub("", cleaned)) + latin_units


def _spoken_glossary(script: ProjectScript, seg: Segment, engine: str) -> dict[str, str]:
    """GPT-SoVITS 中文模式读不了拉丁字母，配音时才换成中文读法；CosyVoice3 多语混读，保留原文。"""
    glossary = dict(script.glossary or {})
    lang = normalize_tts_lang(seg.target_lang)
    if config.is_gpt_sovits_engine(engine) and lang in {"zh", "yue", "all_zh", "all_yue"}:
        glossary.update(script.glossary_zh or {})
    return glossary


def _expected_max_speech_seconds(text: str, text_lang: str) -> float:
    base_lang = normalize_tts_lang(text_lang).removeprefix("all_").split("-")[0]
    cjk = base_lang in {"zh", "ja", "yue", "ko"}
    units = max(0 if cjk else 1, _spoken_unit_count(text, text_lang))
    return max(5.0, units * (0.48 if cjk else 0.75) + 2.5)


def _trim_runaway_edge_silence(wav_bytes: bytes, *, silence_thresh_db: float = -46.0) -> bytes:
    """Trim >350ms dead leading/trailing silence emitted by TTS while keeping 30ms breath cushion."""
    try:
        audio = AudioSegment.from_wav(io.BytesIO(wav_bytes))
    except Exception:
        return wav_bytes
    if len(audio) <= 150 or audio.rms == 0:
        return wav_bytes
    return _export_wav(trim_audio_edges(audio, silence_thresh_db=silence_thresh_db))


def trim_audio_edges(audio: "AudioSegment", *, silence_thresh_db: float = -46.0) -> "AudioSegment":
    """Deterministic edge trim shared by raw synthesis and final post-processing.

    Uses a relative gate (max(-46dBFS, peak_rms*0.06)) so low-volume breath noise
    at clip edges cannot masquerade as speech (absolute-only gates missed those).
    """
    if len(audio) <= 150 or audio.rms == 0:
        return audio
    chunk_ms = 20
    rms_list = [audio[pos:pos + chunk_ms].rms for pos in range(0, len(audio), chunk_ms)]
    peak = max(rms_list) if rms_list else 0
    if peak <= 0:
        return audio
    thresh = max(
        audio.max_possible_amplitude * (10.0 ** (silence_thresh_db / 20.0)),
        peak * 0.06,
    )
    first_idx = next((i for i, v in enumerate(rms_list) if v >= thresh), None)
    if first_idx is None:
        return audio
    last_idx = len(rms_list) - 1 - next(i for i, v in enumerate(reversed(rms_list)) if v >= thresh)
    first_ms = first_idx * chunk_ms
    last_ms = min(len(audio), (last_idx + 1) * chunk_ms)
    if first_ms <= 160 and (len(audio) - last_ms) <= 160:
        return audio
    return audio[max(0, first_ms - 30):min(len(audio), last_ms + 45)]


def _export_wav(audio: "AudioSegment") -> bytes:
    buf = io.BytesIO()
    audio.export(buf, format="wav")
    return buf.getvalue()


def _evaluate_tts_candidate(
    wav_bytes: bytes,
    *,
    text_units: int,
    max_reasonable: float,
    emotion: str = "neutral",
) -> tuple[bool, float, bytes]:
    """Trim runaway edges and score synthesis stability across retries."""
    trimmed_bytes = _trim_runaway_edge_silence(wav_bytes)
    raw_dur = _wav_duration_bytes(wav_bytes)
    lead_silence = _leading_silence_seconds(wav_bytes)
    try:
        audio = AudioSegment.from_wav(io.BytesIO(trimmed_bytes))
    except Exception:
        acceptable = 0 < raw_dur <= max_reasonable and lead_silence < 1.2
        score = (100.0 if acceptable else 0.0) - max(0.0, raw_dur - max_reasonable) * 10.0
        return acceptable, score, trimmed_bytes

    dur = len(audio) / 1000.0
    if dur <= 0 or audio.rms == 0:
        return False, -1000.0, trimmed_bytes

    chunk_ms = 20
    rms_list = [audio[pos:pos + chunk_ms].rms for pos in range(0, len(audio), chunk_ms)]
    peak = max(rms_list) if rms_list else 0
    if peak <= 0:
        return False, -1000.0, trimmed_bytes

    thresh = max(audio.max_possible_amplitude * (10.0 ** (-45.0 / 20.0)), peak * 0.06)
    active_sq = [float(r) ** 2 for r in rms_list if r >= thresh]
    active_ratio = len(active_sq) / float(max(1, len(rms_list)))
    active_dbfs = (
        20.0 * math.log10(math.sqrt(sum(active_sq) / len(active_sq)) / audio.max_possible_amplitude)
        if active_sq
        else -99.0
    )
    min_sane_dur = 0.30 if text_units >= 2 else 0.16
    min_active_db = -42.0 if emotion == "whisper" else -38.0
    duration_ok = min_sane_dur <= raw_dur <= max_reasonable and dur >= min_sane_dur
    energy_ok = active_ratio >= 0.30 and active_dbfs >= min_active_db and audio.max_dBFS >= -34.0
    acceptable = duration_ok and lead_silence < 1.2 and energy_ok

    score = 100.0 if acceptable else 0.0
    if raw_dur > max_reasonable:
        score -= (raw_dur - max_reasonable) * 15.0
    if dur < min_sane_dur:
        score -= (min_sane_dur - dur) * 40.0
    if lead_silence >= 1.2:
        score -= (lead_silence - 1.2) * 12.0
    score += active_ratio * 20.0
    score += max(-15.0, min(5.0, (active_dbfs + 30.0) * 0.5))
    return acceptable, score, trimmed_bytes


def _finalize_synthesized_wav(
    wav_bytes: bytes,
    *,
    target_dbfs: float = _DEFAULT_SYNTH_TARGET_DBFS,
) -> bytes:
    """Align per-line active loudness and soften clip edges for preview and mixing."""
    try:
        audio = AudioSegment.from_wav(io.BytesIO(wav_bytes))
    except Exception:
        return wav_bytes
    if len(audio) == 0 or audio.rms == 0:
        return wav_bytes
    aligned = normalize_clip_loudness(
        audio,
        target_dbfs=target_dbfs,
        max_gain_db=16.0,
        min_gain_db=-12.0,
        peak_ceiling_dbfs=-1.5,
    )
    if 40 <= len(aligned) < 80:
        aligned = aligned.fade_in(6).fade_out(6)
    return _export_wav(aligned)


def _synthesize_single_line(
    client: httpx.Client,
    seg: Segment,
    ref: EmotionRef,
    ref_path: Path,
    out_wav: Path,
    glossary: dict[str, str] | None = None,
    *,
    api_url: str | None = None,
    engine: str = "gpt_sovits",
    aux_ref_paths: list[Path] | None = None,
    target_dbfs: float = _DEFAULT_SYNTH_TARGET_DBFS,
    final_sampling: dict[str, int | float] | None = None,
) -> None:
    text_lang = normalize_tts_lang(seg.target_lang)
    prompt_lang = normalize_tts_lang(ref.lang)
    base_url = (api_url or _tts_base_url(engine)).rstrip("/")
    label = "CosyVoice 3" if engine == "cosyvoice3" else "GPT-SoVITS"
    is_gpt = config.is_gpt_sovits_engine(engine)
    sampling = dict(_EMOTION_SAMPLING.get(seg.emotion, _EMOTION_SAMPLING["neutral"]))
    prepare_text = prepare_final_tts_text if final_sampling is not None and is_gpt else prepare_tts_text
    prepared_text = prepare_text(seg.target_text, text_lang, glossary)
    text_units = _spoken_unit_count(prepared_text, text_lang)
    if text_units <= _SHORT_UTTERANCE_UNITS and is_gpt:
        # Tame sampling variance on ultra-short utterances so onset/ending energy stays steady.
        sampling["top_k"] = min(int(sampling["top_k"]), 12)
        sampling["top_p"] = min(float(sampling["top_p"]), 0.85)
        sampling["temperature"] = min(float(sampling["temperature"]), 0.78)
    if final_sampling is not None and is_gpt:
        sampling.update(final_sampling)
    base_seed = deterministic_seed(seg.id, seg.target_text, ref.text, ref_path.name)
    base_payload = {
        "text": prepared_text,
        "text_lang": text_lang,
        "ref_audio_path": str(ref_path),
        "prompt_text": prepare_text(ref.text, prompt_lang),
        "prompt_lang": prompt_lang,
        "speed_factor": 1.0,
        "media_type": "wav",
        "text_split_method": "cut0",
        "fragment_interval": 0.0,
        "batch_size": 1,
        "parallel_infer": True,
        "repetition_penalty": 1.35,
        **sampling,
    }
    if _supports_aux_ref_audio(engine) and aux_ref_paths:
        primary_resolved = ref_path.resolve()
        aux_list = [str(p) for p in aux_ref_paths if p.resolve() != primary_resolved and p.is_file()]
        if aux_list:
            base_payload["aux_ref_audio_paths"] = aux_list
    if engine == "cosyvoice3" and seg.emotion != "neutral":
        instruct = {
            "angry": "用生气、愤怒的语气说这句话。",
            "happy": "用开心、愉悦的语气说这句话。",
            "sad": "用悲伤、低落的语气说这句话。",
            "whisper": "用很轻的低语、耳语的语气说这句话。",
        }.get(seg.emotion)
        if instruct:
            base_payload["instruct_text"] = instruct

    if final_sampling is not None and is_gpt:
        try:
            response = client.post(f"{base_url}/tts", json={**base_payload, "seed": base_seed},
                                   timeout=config.TTS_TIMEOUT_SEC)
        except httpx.HTTPError as exc:
            raise TTSServiceUnavailableError(f"无法连接 {label} 服务 ({base_url})：{exc}") from exc
        if response.status_code != 200 or not response.content:
            raise RuntimeError(f"片段 #{seg.id} TTS 推理失败 ({response.status_code}): {response.text[:300]}")
        out_wav.write_bytes(response.content)
        return

    max_reasonable = _expected_max_speech_seconds(prepared_text, text_lang)
    best_bytes: bytes | None = None
    best_score = float("-inf")

    for attempt in range(3):
        payload = {**base_payload, "seed": (base_seed + attempt) % (2**31 - 1)}
        try:
            resp = client.post(
                f"{base_url}/tts",
                json=payload,
                timeout=config.TTS_TIMEOUT_SEC,
            )
        except httpx.HTTPError as exc:
            raise TTSServiceUnavailableError(
                f"无法连接 {label} 服务 ({base_url})，请确认推理服务已启动: {exc}"
            ) from exc

        if resp.status_code != 200:
            raise RuntimeError(
                f"片段 #{seg.id} TTS 推理失败 ({resp.status_code}): {resp.text[:300]}"
            )
        if not resp.content:
            raise RuntimeError(f"片段 #{seg.id} TTS 返回空音频流")

        acceptable, score, candidate_bytes = _evaluate_tts_candidate(
            resp.content,
            text_units=text_units,
            max_reasonable=max_reasonable,
            emotion=seg.emotion,
        )
        if best_bytes is None or score > best_score:
            best_bytes = candidate_bytes
            best_score = score
        if acceptable:
            break

    assert best_bytes is not None
    out_wav.write_bytes(_finalize_synthesized_wav(best_bytes, target_dbfs=target_dbfs))


def _is_abnormally_short_output(seg: Segment, actual_duration: float) -> bool:
    if actual_duration < 0.25:
        return True
    text_units = sum(1 for ch in (seg.target_text or "") if ch.isalnum())
    slot_seconds = max(0.2, float(seg.end) - float(seg.start))
    return text_units >= 6 and actual_duration < min(0.8, slot_seconds * 0.25)


def synthesize_segments_grouped(
    script: ProjectScript,
    segment_ids: Optional[List[int]] = None,
    *,
    require_shorter: bool = False,
    require_longer: bool = False,
) -> Tuple[List[int], List[str]]:
    """按 speaker 分组批量调用 GPT-SoVITS (api_v2.py) 合成单句 WAV。

    严格遵守 ARCHITECTURE.md 铁律：
    1. 过滤 keep_original == True 的片段；segment_ids 为 None 时合成全部非 ready 片段。
    2. 先按 speaker 分组，每个角色最多切换一次 GPT/SoVITS 权重。
    3. 动态情绪参考音频路由 + 缺失时零样本截取 vocals.wav 兜底。
    4. 测量调速后的成品，成功后替换试听 WAV。
    """
    target_set = set(segment_ids) if segment_ids is not None else None
    grouped: Dict[str, List[Segment]] = defaultdict(list)

    for seg in script.segments:
        if seg.keep_original:
            continue
        if target_set is not None and seg.id not in target_set:
            continue
        if target_set is None and seg.status == "ready":
            continue
        grouped[seg.speaker].append(seg)

    if not grouped:
        return [], []

    tts_dir = config.WORKSPACE_DIR / script.project_id / "tts"
    tts_dir.mkdir(parents=True, exist_ok=True)
    synthesized_ids: List[int] = []
    errors: List[str] = []

    # Validate references before loading GPU models. Missing references are
    # actionable project errors, not failures of the inference service.
    fixed_reference = script.parse_backend == "whisperx_diarizen"
    resolved_refs = {}
    eligible_groups = defaultdict(list)
    for speaker, segments in grouped.items():
        character = script.characters.get(speaker)
        for seg in segments:
            if not seg.target_text.strip():
                seg.status = "error"
                errors.append(f"片段 #{seg.id} 目标台词为空，跳过合成")
                continue
            key = (speaker, seg.emotion)
            try:
                if key not in resolved_refs:
                    resolved_refs[key] = _resolve_ref_for_segment(script, character, seg)
                if resolved_refs[key] is None:
                    raise ValueError(reference_unavailable_reason(script, speaker))
            except Exception as exc:
                seg.status = "error"
                errors.append(f"片段 #{seg.id} 合成前检查失败：{exc}")
                continue
            eligible_groups[speaker].append(seg)
    if not eligible_groups:
        return [], errors

    # Persist automatic references for characters that have none, so every line of
    # the same speaker clones one stable timbre instead of ad-hoc per-line clips.
    missing_ref_speakers = [
        spk for spk in eligible_groups
        if spk != "UNKNOWN"
        and spk in script.characters
        and not any(
            ref and ref.wav and ref.text.strip()
            for ref in (script.characters[spk].emotion_refs or {}).values()
        )
    ]
    if missing_ref_speakers and not fixed_reference:
        try:
            from backend.services.emotion_routing import build_character_emotion_refs

            populated = build_character_emotion_refs(script, overwrite=False)
            for spk in missing_ref_speakers:
                if not populated.get(spk):
                    continue
                character = script.characters[spk]
                for seg in eligible_groups[spk]:
                    key = (spk, seg.emotion)
                    try:
                        resolved_refs[key] = _resolve_ref_for_segment(script, character, seg)
                    except Exception:
                        resolved_refs[key] = None
        except Exception:
            pass

    engine = _active_tts_engine()
    api_url = _tts_base_url(engine)
    is_gpt = config.is_gpt_sovits_engine(engine)
    signature = inspect.signature(_synthesize_single_line).parameters
    accepts_extended_args = "aux_ref_paths" in signature
    final_gpt = fixed_reference and is_gpt
    final_options = {}
    if final_gpt and "final_sampling" in signature:
        parameters = script.model_parameters
        final_options["final_sampling"] = {
            name: value for name in ("temperature", "top_k", "top_p", "repetition_penalty")
            if parameters is not None and (value := getattr(parameters, f"tts_{name}")) is not None
        }
    synth_target_dbfs, _ = _measure_source_dialogue_profile(script) if accepts_extended_args else (_DEFAULT_SYNTH_TARGET_DBFS, 0.10)
    acoustics = (
        extract_segment_acoustics(script, use_ser=False, allow_gpu_ser=False)
        if accepts_extended_args and _resolve_project_vocals(script) is not None
        else {}
    )
    aux_cache: dict[tuple[str, Path | None], list[Path]] = {}

    with gpu_task_guard():
        try:
            ensure_tts_running(engine=engine)
        except RuntimeError as exc:
            raise TTSServiceUnavailableError(str(exc)) from exc
        with (
            httpx.Client() as session,
            tempfile.TemporaryDirectory(dir=tts_dir) as tmp_name,
            (_weight_scope(session, errors, engine) if is_gpt else nullcontext({})) as default_weights,
        ):
            tmp_dir = Path(tmp_name)
            from backend.services.activity_log import log_activity

            total_planned = sum(len(group) for group in eligible_groups.values())
            done_count = 0
            for speaker, segs in eligible_groups.items():
                character = script.characters.get(speaker)
                speaker_name = character.display_name if character else speaker
                gpt_weights = sovits_weights = None
                if character is not None and engine == "gpt_sovits_v5":
                    gpt_weights, sovits_weights = character.gpt_v5_weights, character.sovits_v5_weights
                elif character is not None and is_gpt:
                    gpt_weights, sovits_weights = character.gpt_weights, character.sovits_weights
                log_activity(
                    script.project_id, "synthesize",
                    f"开始合成角色「{speaker_name}」{len(segs)} 句"
                    f"{'（微调权重）' if gpt_weights or sovits_weights else ''}",
                )
                if is_gpt:
                    try:
                        _switch_weights(
                            session, default_weights, gpt_weights, sovits_weights, engine=engine,
                        )
                    except TTSServiceUnavailableError:
                        for seg in segs:
                            seg.status = "error"
                        raise
                    except RuntimeError as exc:
                        for seg in segs:
                            seg.status = "error"
                            errors.append(f"片段 #{seg.id} 加载角色权重失败：{exc}")
                        continue

                for seg in segs:
                    if not seg.target_text.strip():
                        seg.status = "error"
                        errors.append(f"片段 #{seg.id} 目标台词为空，跳过合成")
                        continue

                    out_name = f"seg_{seg.id:04d}.wav"
                    try:
                        ref_obj, ref_path = resolved_refs[(speaker, seg.emotion)]
                        raw_wav = tmp_dir / out_name
                        aux_paths: list[Path] = []
                        if accepts_extended_args and not fixed_reference:
                            aux_key = (speaker, ref_path)
                            if aux_key not in aux_cache:
                                aux_cache[aux_key] = (
                                    _collect_aux_ref_paths(
                                        script,
                                        character,
                                        speaker,
                                        ref_path,
                                        acoustics=acoustics,
                                    )
                                    if _supports_aux_ref_audio(engine)
                                    else []
                                )
                            aux_paths = aux_cache[aux_key]

                        def _run_tts(target_seg: Segment, r_obj: EmotionRef, r_path: Path, dest: Path) -> None:
                            line_glossary = _spoken_glossary(script, target_seg, engine)
                            if accepts_extended_args:
                                _synthesize_single_line(
                                    session,
                                    target_seg,
                                    r_obj,
                                    r_path,
                                    dest,
                                    line_glossary,
                                    api_url=api_url,
                                    engine=engine,
                                    aux_ref_paths=aux_paths,
                                    target_dbfs=synth_target_dbfs,
                                    **final_options,
                                )
                            else:
                                _synthesize_single_line(
                                    session,
                                    target_seg,
                                    r_obj,
                                    r_path,
                                    dest,
                                    line_glossary,
                                )

                        if not accepts_extended_args or fixed_reference:
                            _run_tts(seg, ref_obj, ref_path, raw_wav)
                        else:
                            planned_clauses = (
                                plan_segment_pause_synthesis(script, seg)
                                if ref_path is not None
                                else None
                            )
                            if planned_clauses and len(planned_clauses) >= 2:
                                try:
                                    clause_wavs: list[Path] = []
                                    for c_idx, clause in enumerate(planned_clauses):
                                        clause_wav = tmp_dir / f"seg_{seg.id:04d}_part{c_idx}.wav"
                                        clause_seg = seg.model_copy(update={"target_text": clause.text})
                                        _run_tts(clause_seg, ref_obj, ref_path, clause_wav)
                                        clause_wavs.append(clause_wav)
                                    assemble_island_wavs(
                                        clause_wavs,
                                        planned_clauses,
                                        seg.end - seg.start,
                                        raw_wav,
                                        tmp_dir,
                                    )
                                except TTSServiceUnavailableError:
                                    raise
                                except Exception:
                                    _run_tts(seg, ref_obj, ref_path, raw_wav)
                            else:
                                _run_tts(seg, ref_obj, ref_path, raw_wav)
                        finished_wav = apply_gentle_tempo(raw_wav, seg.speed_factor, tmp_dir)
                        if not final_gpt:
                            compress_internal_silence(finished_wav)
                        # 成品级边缘补剪与终版响度/微淡入淡出对齐。
                        try:
                            with finished_wav.open("rb") as fp:
                                final_audio = AudioSegment.from_wav(fp)
                            trimmed_audio = final_audio if final_gpt else trim_audio_edges(final_audio)
                            updated = trimmed_audio if len(trimmed_audio) < len(final_audio) - 40 else final_audio
                            if accepts_extended_args and not (seg.speech_cue and seg.speech_cue.rms_dbfs is not None):
                                updated = normalize_clip_loudness(
                                    updated,
                                    target_dbfs=synth_target_dbfs,
                                    max_gain_db=16.0,
                                    min_gain_db=-12.0,
                                    peak_ceiling_dbfs=-1.5,
                                )
                            if updated is not final_audio:
                                with finished_wav.open("wb") as fp:
                                    updated.export(fp, format="wav")
                        except Exception:
                            pass
                        actual_duration = measure_wav_duration(finished_wav)
                        if actual_duration <= 0:
                            raise RuntimeError("合成音频没有有效时长")
                        # Auto-retry: result abnormally short — swap to neutral ref once.
                        if not final_gpt and _is_abnormally_short_output(seg, actual_duration):
                            retry_ref = None
                            retry_path = None
                            neutral = (character.emotion_refs or {}).get("neutral") if character else None
                            if neutral is not None and not fixed_reference:
                                try:
                                    candidate = config.resolve_media_path(neutral.wav)
                                    if _is_valid_reference(neutral, candidate, min_sec=0.5, max_sec=None):
                                        retry_ref, retry_path = neutral, candidate
                                except (ValueError, OSError):
                                    pass
                            if retry_ref is not None and retry_path is not None and retry_path.resolve() != ref_path.resolve():
                                log_activity(
                                    script.project_id, "synthesize",
                                    f"#{seg.id} 结果过短（{actual_duration:.2f}s），换 neutral 参考重试",
                                )
                                try:
                                    _run_tts(seg, retry_ref, retry_path, raw_wav)
                                    finished_wav = apply_gentle_tempo(raw_wav, seg.speed_factor, tmp_dir)
                                    compress_internal_silence(finished_wav)
                                    actual_duration = measure_wav_duration(finished_wav)
                                except Exception:
                                    pass
                            if actual_duration < 0.25:
                                raise RuntimeError(f"合成音频异常过短（{actual_duration:.2f}s），请检查参考音或重合成")
                        if require_shorter and seg.actual_duration is not None and actual_duration >= seg.actual_duration:
                            raise RuntimeError("改写后的配音未缩短，保留上一版")
                        if require_longer and seg.actual_duration is not None and actual_duration <= seg.actual_duration:
                            raise RuntimeError("改写后的配音未变长，保留上一版")
                        source_rms = seg.speech_cue.rms_dbfs if seg.speech_cue else None
                        if source_rms is not None:
                            match_wav_to_source_rms(finished_wav, source_rms)
                        finished_wav.replace(tts_dir / out_name)
                    except TTSServiceUnavailableError:
                        seg.status = "error"
                        raise
                    except Exception as exc:
                        seg.status = "error"
                        errors.append(f"片段 #{seg.id} 合成失败：{exc}")
                        continue

                    seg.tts_wav = f"/workspace/{script.project_id}/tts/{out_name}"
                    seg.actual_duration = actual_duration
                    seg.applied_speed_factor = seg.speed_factor
                    seg.tts_source_rms_dbfs = source_rms
                    seg.status = "ready"
                    synthesized_ids.append(seg.id)
                    done_count += 1
                    log_activity(
                        script.project_id, "synthesize",
                        f"[{done_count}/{total_planned}] #{seg.id} 完成（{actual_duration:.1f}s）",
                    )

    return synthesized_ids, errors
