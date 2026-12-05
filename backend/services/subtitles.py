"""ASS 字幕生成与写盘工具（支持单语译文与双语对照布局）。

排版口径：字号随输出分辨率缩放；单行不超过 20 个全角字当量；每种风格最多两行；
超出高度预算的长句按时间拆成多条字幕，使一次导出即不溢出、不出现三行以上的字幕块。
"""

from __future__ import annotations

import functools
import math
import os
import re
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

from backend.schemas import ProjectScript, SubtitleLayout

_NEWLINE_RE = re.compile(r"\r\n|\r|\n")
_SPACE_RE = re.compile(r"[ \t]+")

_BASE_WIDTH = 1920
_BASE_HEIGHT = 1080
_MAX_LINE_FULLWIDTH = 20.0
_MAX_LINES_PER_STYLE = 2
_BLOCK_HEIGHT_RATIO = 0.24
_LINE_HEIGHT_FACTOR = 1.22
_MIN_CHUNK_SECONDS = 0.3
# 行首禁则（含日语长音/促音/拗音）与行尾禁则。
_NO_LINE_START = "。，、；：！？…·．）］｝〉》」』】”’ー々っゃゅょゎぁぃぅぇぉ,.;:!?)]}"
_NO_LINE_END = "（［｛〈《「『【“‘([{"
# 优先在这些标点后断行，避免把词或语法结构劈成两半。
_BREAK_AFTER = "，、。！？；：,.;!?…"
_MIN_LINE_FILL = 0.55


def _format_ass_time(seconds: float) -> str:
    """将秒数格式化为 ASS 时间戳 H:MM:SS.cc（百分之一秒四舍五入，防止 .100 溢出）。"""
    total_cs = max(0, round(float(seconds) * 100))
    hours, rem = divmod(total_cs, 360_000)
    minutes, rem = divmod(rem, 6_000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def _escape_ass_lines(text: str) -> list[str]:
    """转义 ASS 控制字符，按原始硬换行切成待排版的行。"""
    cleaned = text.strip()
    if not cleaned:
        return []
    cleaned = cleaned.replace("{", "｛").replace("}", "｝")
    cleaned = re.sub(r"\\([Nnh])", r"＼\1", cleaned)
    return [line for line in (_SPACE_RE.sub(" ", part).strip() for part in _NEWLINE_RE.split(cleaned)) if line]


def _char_width(ch: str) -> float:
    if unicodedata.combining(ch):
        return 0.0
    return 1.0 if unicodedata.east_asian_width(ch) in ("W", "F", "A") else 0.5


def _display_width(text: str) -> float:
    """全角当量宽度：CJK/全角标点记 1，半角记 0.5。"""
    return sum(_char_width(ch) for ch in text)


def _split_units(text: str) -> list[str]:
    """切成不可拆散的排版单元：拉丁词整体保留，CJK 逐字，禁则标点附着前字。"""
    units: list[str] = []
    latin = ""
    for ch in text:
        if ch.isspace():
            if latin:
                units.append(latin)
                latin = ""
            if units:
                units[-1] += " "
            continue
        if ch in _NO_LINE_START:
            if latin:
                units.append(latin)
                latin = ""
            if units:
                units[-1] += ch
            else:
                units.append(ch)
            continue
        if _char_width(ch) >= 1.0:
            if latin:
                units.append(latin)
                latin = ""
            units.append(ch)
            continue
        latin += ch
    if latin:
        units.append(latin)
    return units


def _preferred_cut(units: list[str], max_width: float) -> int:
    """在不低于最小填充率的前提下，选最后一个标点/词尾作为断点。"""
    floor = max_width * _MIN_LINE_FILL
    acc = 0.0
    cut = len(units)
    for i, unit in enumerate(units):
        acc += _display_width(unit.rstrip())
        if acc < floor:
            continue
        stripped = unit.rstrip()
        if (stripped and stripped[-1] in _BREAK_AFTER) or unit.endswith(" "):
            cut = i + 1
    return cut


def _tidy_lines(lines: list[str]) -> list[str]:
    """消除孤字行，并把行尾的开括号挪到下一行。"""
    while len(lines) > 1 and _display_width(lines[-1]) < 3.0 and _display_width(lines[-2]) > 4.0:
        lines[-1] = lines[-2][-1] + lines[-1]
        lines[-2] = lines[-2][:-1]
    for i in range(len(lines) - 1):
        while lines[i] and lines[i][-1] in _NO_LINE_END:
            lines[i + 1] = lines[i][-1] + lines[i + 1]
            lines[i] = lines[i][:-1]
    return [line for line in (part.strip() for part in lines) if line]


def _wrap_lines(raw_lines: list[str], max_width: float) -> list[str]:
    """按全角当量上限贪心断行，保留原有硬换行。"""
    wrapped: list[str] = []
    for raw in raw_lines:
        units = _split_units(raw)
        if not units:
            continue
        groups: list[list[str]] = []
        current: list[str] = []
        width = 0.0
        for unit in units:
            unit_width = _display_width(unit.rstrip())
            if current and width + unit_width > max_width + 1e-6:
                cut = _preferred_cut(current, max_width)
                groups.append(current[:cut])
                current = current[cut:] + [unit]
                width = sum(_display_width(part.rstrip()) for part in current)
            else:
                current.append(unit)
                width += unit_width
        if current:
            groups.append(current)
        wrapped.extend(_tidy_lines(["".join(group).strip() for group in groups]))
    return wrapped


def _slice_lines(lines: list[str], index: int, chunks: int) -> list[str]:
    n = len(lines)
    return lines[index * n // chunks:(index + 1) * n // chunks]


def _chunk_lines(
    primary: list[str],
    secondary: list[str],
    primary_fs: int,
    secondary_fs: int,
    height_budget: float,
    span: float,
) -> list[tuple[list[str], list[str]]]:
    """行数或块高超出预算时，把整句切成若干段，每段都能独立放进画面。"""
    block_height = (
        len(primary) * primary_fs * _LINE_HEIGHT_FACTOR
        + len(secondary) * secondary_fs * _LINE_HEIGHT_FACTOR
    )
    chunks = max(
        1,
        math.ceil(len(primary) / _MAX_LINES_PER_STYLE),
        math.ceil(len(secondary) / _MAX_LINES_PER_STYLE),
        math.ceil(block_height / height_budget) if height_budget > 0 else 1,
    )
    chunks = min(chunks, max(1, int(span // _MIN_CHUNK_SECONDS)))
    if chunks <= 1:
        return [(primary, secondary)]
    return [(_slice_lines(primary, i, chunks), _slice_lines(secondary, i, chunks)) for i in range(chunks)]


@functools.lru_cache(maxsize=1)
def _pick_ass_font_name() -> str:
    """按跨平台优先顺序探测清晰无衬线 CJK 字体。"""
    if os.name == "nt":
        return "Microsoft YaHei"
    if sys.platform == "darwin":
        return "PingFang SC"

    preferred = (
        "Noto Sans CJK SC",
        "Noto Sans CJK HK",
        "Noto Sans CJK JP",
        "WenQuanYi Micro Hei",
        "Droid Sans Fallback",
    )
    fc_list = shutil.which("fc-list")
    if fc_list:
        try:
            proc = subprocess.run(
                [fc_list, ":", "family"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
            )
            if proc.returncode == 0:
                installed = {
                    part.strip()
                    for line in proc.stdout.splitlines()
                    for part in line.split(",")
                    if part.strip()
                }
                for candidate in preferred:
                    if candidate in installed:
                        return candidate
        except (OSError, subprocess.SubprocessError):
            pass
    return "Sans"


def generate_ass_subtitles(
    script: ProjectScript,
    layout: SubtitleLayout = "target",
    *,
    range_start: float | None = None,
    range_end: float | None = None,
    width: int | None = None,
    height: int | None = None,
) -> str:
    """生成 ASS v4+ 字幕；PlayRes 与字号跟随实际输出分辨率，避免非 16:9 画面被拉伸。"""
    font_name = _pick_ass_font_name()
    title = (script.project_id or "StageTTS").replace("\n", " ").strip()
    clip_start = max(0.0, float(range_start or 0.0)) if (range_start is not None or range_end is not None) else 0.0
    clip_end = float(range_end) if range_end is not None else None
    is_ranged = range_start is not None or range_end is not None

    out_w = max(320, int(width or _BASE_WIDTH))
    out_h = max(180, int(height or _BASE_HEIGHT))
    out_w -= out_w % 2
    out_h -= out_h % 2
    # 竖屏/超宽画面按短边缩放字号，否则字会大到占满宽度。
    fs_scale = min(out_w / _BASE_WIDTH, out_h / _BASE_HEIGHT)
    primary_fs = max(16, round(58 * fs_scale))
    secondary_fs = max(12, round(38 * fs_scale))
    margin_lr = max(8, round(48 * out_w / _BASE_WIDTH))
    margin_v = max(8, round(44 * out_h / _BASE_HEIGHT))
    usable = max(4.0, (out_w - 2 * margin_lr) / primary_fs)
    primary_max = min(_MAX_LINE_FULLWIDTH, usable)
    secondary_max = min(
        primary_max * primary_fs / secondary_fs,
        max(4.0, (out_w - 2 * margin_lr) / secondary_fs),
    )
    height_budget = out_h * _BLOCK_HEIGHT_RATIO

    header = [
        "[Script Info]",
        f"Title: {title}",
        "ScriptType: v4.00+",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "YCbCr Matrix: TV.709",
        f"PlayResX: {out_w}",
        f"PlayResY: {out_h}",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Primary,{font_name},{primary_fs},&H00FFFFFF,&H000000FF,&H00141414,&H64000000,"
        f"0,0,0,0,100,100,0,0,1,{round(2.6 * fs_scale, 2)},{round(1.2 * fs_scale, 2)},2,"
        f"{margin_lr},{margin_lr},{margin_v},1",
        f"Style: Secondary,{font_name},{secondary_fs},&H00D0D0D0,&H000000FF,&H00141414,&H64000000,"
        f"0,0,0,0,100,100,0,0,1,{round(2.0 * fs_scale, 2)},{round(1.0 * fs_scale, 2)},2,"
        f"{margin_lr},{margin_lr},{margin_v},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    events: list[str] = []
    for seg in sorted(script.segments, key=lambda item: (item.start, item.id)):
        if layout == "source":
            primary_raw = seg.orig_text.strip() or seg.target_text.strip()
        else:
            primary_raw = seg.target_text.strip() or seg.orig_text.strip()
        if not primary_raw:
            continue

        start_sec = max(0.0, float(seg.dub_start))
        if seg.speech_cue is not None:
            audio_end = start_sec + (seg.actual_duration or 0.0)
            end_sec = max(start_sec + 0.05, seg.speech_cue.speech_end, min(seg.dub_end, audio_end))
        else:
            end_sec = max(start_sec + 0.05, float(seg.end))
        if is_ranged:
            if end_sec <= clip_start + 0.01:
                continue
            if clip_end is not None and start_sec >= clip_end - 0.01:
                continue
            rel_start = max(0.0, start_sec - clip_start)
            rel_end = (min(clip_end, end_sec) if clip_end is not None else end_sec) - clip_start
            if rel_end <= rel_start + 0.02:
                continue
            start_sec, end_sec = rel_start, rel_end

        char = script.characters.get(seg.speaker)
        speaker_name = re.sub(
            r"[\r\n,]+",
            " ",
            (char.display_name if char else seg.speaker),
        ).strip() or seg.speaker

        primary_lines = _wrap_lines(_escape_ass_lines(primary_raw), primary_max)
        if not primary_lines:
            continue
        orig_raw = seg.orig_text.strip()
        secondary_lines: list[str] = []
        if layout == "bilingual" and orig_raw and orig_raw != primary_raw:
            secondary_lines = _wrap_lines(_escape_ass_lines(orig_raw), secondary_max)

        span = end_sec - start_sec
        chunks = _chunk_lines(
            primary_lines, secondary_lines, primary_fs, secondary_fs, height_budget, span,
        )
        weights = [
            sum(_display_width(line) for line in p) + sum(_display_width(line) for line in s) or 1.0
            for p, s in chunks
        ]
        total_weight = sum(weights)
        cursor = start_sec
        for index, (p_lines, s_lines) in enumerate(chunks):
            if not p_lines and not s_lines:
                continue
            if index == len(chunks) - 1:
                chunk_end = end_sec
            else:
                chunk_end = min(end_sec, start_sec + span * sum(weights[:index + 1]) / total_weight)
            body = r"\N".join(p_lines)
            if s_lines:
                secondary_body = r"\N".join(s_lines)
                body = f"{body}\\N{{\\rSecondary}}{secondary_body}" if body else f"{{\\rSecondary}}{secondary_body}"
            events.append(
                f"Dialogue: 0,{_format_ass_time(cursor)},{_format_ass_time(chunk_end)},Primary,"
                f"{speaker_name},0,0,0,,{body}"
            )
            cursor = chunk_end

    return "\n".join([*header, *events, ""])


def write_ass_file(
    script: ProjectScript,
    layout: SubtitleLayout,
    dest_path: Path,
    *,
    range_start: float | None = None,
    range_end: float | None = None,
    width: int | None = None,
    height: int | None = None,
) -> Path:
    """将生成的 ASS 字幕以 UTF-8 BOM 编码写入目标路径。"""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_text(
        generate_ass_subtitles(
            script,
            layout=layout,
            range_start=range_start,
            range_end=range_end,
            width=width,
            height=height,
        ),
        encoding="utf-8-sig",
    )
    return dest_path