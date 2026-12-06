"""Dialogue context shared by parse-time translation and duration rewrites."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable

from openai import OpenAI, OpenAIError

from backend import config
from backend.agent.final_prompts import DIRECTOR_TRANSLATE_PROMPT, TRANSLATION_REPAIR_PROMPT
from backend.schemas import ProjectScript, Segment

EMOTIONS = {"neutral", "angry", "happy", "sad", "whisper"}
CONTEXT_INSTRUCTIONS = (
    "以音频听写为主，仅用当前时间戳匹配的 reference_ja、reference_zh 辅助校对。"
    "不得从 OCR、未匹配的字幕或影视剧情记忆补写台词。"
    "先通读完整对白理解剧情、角色关系和前后语气，再按原句 id 还原译文。"
    "参照相邻台词、角色语气和术语表；术语出现时使用固定译法。"
    "忠实优先：不得摘要、概括、省略、删词或改成名词短语；min_units/max_units 只是软预算。"
    "只处理 lines 中的片段 ID。"
)

# Only an explicit non-language event marker is enough evidence to keep source audio.
# Short spoken answers ("Yes", "Go", "你好", "はい", "네") and bare laughter-like
# strings ("ha ha ha") are still dialogue and must be translated/dubbed.
_NON_SPEECH_EVENT_RE = re.compile(
    r"^\s*"
    r"(?:"
    r"[\[\(（【][^\]\)）】]{0,24}"
    r"(?:laughs?|laughter|sighs?|gasp|groans?|cry|crying|sobs?|applause|cheers?|breathing|"
    r"笑声|笑|叹气|叹息|抽泣|哭声|哭泣|掌声|喘气|呼吸|惊呼)"
    r"[^\]\)）】]{0,24}[\]\)）】]"
    r")"
    r"[\s!！.?。，,]*$",
    re.IGNORECASE,
)


def complete_dialogue(client: OpenAI, system: str, payload: dict) -> list[dict]:
    from backend.services.translation import client_model
    response = client.chat.completions.create(
        model=client_model(client),
        messages=[
            {"role": "system", "content": system + "\n" + CONTEXT_INSTRUCTIONS},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        temperature=0.3,
    )
    content = (response.choices[0].message.content or "").strip()
    fences = re.findall(r"```(json)?\s*([\s\S]*?)```", content, flags=re.IGNORECASE)
    if fences:
        content = (
            next((body.strip() for lang, body in fences if lang and "[" in body and "]" in body), None)
            or next((body.strip() for _, body in fences if "[" in body and "]" in body), None)
            or fences[0][1].strip()
        )
    left, right = content.find("["), content.rfind("]")
    if left == -1 or right <= left:
        raise ValueError("LLM 未返回 JSON 数组")
    entries = json.loads(content[left:right + 1])
    if not isinstance(entries, list):
        raise ValueError("LLM 未返回 JSON 数组")
    return [entry for entry in entries if isinstance(entry, dict)]


class DialogueContext:
    def __init__(self, script: ProjectScript):
        self.script = script
        self.ordered = sorted(script.segments, key=lambda seg: (seg.start, seg.id))
        self.positions = {seg.id: index for index, seg in enumerate(self.ordered)}

    def _line(self, seg: Segment) -> dict:
        character = self.script.characters.get(seg.speaker)
        cue = seg.speech_cue
        return {
            "id": seg.id,
            "speaker": seg.speaker,
            "speaker_name": character.display_name if character else seg.speaker,
            "speaking_style": character.speaking_style if character else "",
            "orig_text": seg.orig_text,
            **({
                "speech_start": cue.speech_start, "speech_end": cue.speech_end,
                "latest_end": cue.latest_end, "rms_dbfs": cue.rms_dbfs,
                "reference_ja": cue.reference_ja, "reference_zh": cue.reference_zh,
                "corrected_source_text": cue.corrected_source_text,
            } if cue else {}),
            "target_text": seg.target_text if seg.target_text != seg.orig_text else "",
        }

    def entry(self, seg: Segment, *, actual_duration: float | None = None) -> dict:
        index = self.positions[seg.id]
        slot = seg.dub_end - seg.dub_start
        cjk = seg.target_lang.removeprefix("all_").split("-")[0] in {"zh", "ja", "yue", "ko"}
        budget = max(1, int(slot * (5.0 if cjk else 2.8)))
        if actual_duration is not None:
            units = len(re.sub(r"\s+", "", seg.target_text)) if cjk else len(seg.target_text.split())
            budget = min(budget, max(1, int(units * slot / actual_duration * 0.95)))
        return {
            **self._line(seg),
            "target_lang": seg.target_lang,
            "emotion": seg.emotion,
            "slot_sec": round(slot, 3),
            "unit": "characters" if cjk else "words",
            "min_units": max(1, int(budget * 0.55)),
            "max_units": budget,
            "before": [self._line(other) for other in self.ordered[max(0, index - 2):index]],
            "after": [self._line(other) for other in self.ordered[index + 1:index + 3]],
        }

    def payload(self, entries: Iterable[dict]) -> dict:
        lines = list(entries)
        return {
            "source_lang": self.script.source_lang,
            "glossary": self.script.glossary,
            "constraints": {
                "fidelity": "逐句完整翻译，不得摘要、概括、省略或改成名词短语",
                "glossary": "术语按固定译法，不得同义改写",
                "spoken_form": "中文输出中的英文缩写/单字母必须是可朗读形式",
                "budget": "min_units/max_units 是软预算，语义完整优先",
            },
            "batch_ids": [line.get("id") for line in lines],
            "lines": lines,
        }

    def whole_dialogue_payload(
        self,
        segments: Iterable[Segment],
        *,
        full_segments: Iterable[Segment] | None = None,
    ) -> dict:
        """构造带全文上下文的分批翻译请求，并保留原句 id 供结果还原。"""
        ordered = sorted(segments, key=lambda seg: (seg.start, seg.id))
        dialogue_source = sorted(full_segments or segments, key=lambda seg: (seg.start, seg.id))
        lines = [self.entry(seg) for seg in ordered]
        dialogue_lines = []
        for seg in dialogue_source:
            character = self.script.characters.get(seg.speaker)
            speaker_name = character.display_name if character else seg.speaker
            dialogue_lines.append(f"[{seg.id}] {speaker_name}: {seg.orig_text.strip()}")
        target_lang = next((seg.target_lang for seg in ordered if seg.target_lang), "zh")
        payload = self.payload(lines)
        payload.update({
            "target_lang": target_lang,
            "dialogue": "\n".join(dialogue_lines),
            "output_requirements": (
                "dialogue 仅作完整上下文，不翻译其中未列入 lines 的 id；"
                "先理解整段对白，再逐条还原到 lines 中的 id；"
                "只输出 JSON 数组，不输出完整译文正文；"
                "每项必须包含 id、corrected_source_text、target_text、emotion、action、keep_original、self_check；"
                "self_check.omitted_info 为空且 semantic_complete=true，否则会被判为漏译。"
            ),
        })
        return payload


def _self_check_flags(entry: dict, *, require: bool = False) -> tuple[bool, str]:
    check = entry.get("self_check")
    if not isinstance(check, dict):
        return (False if require else True), ""
    complete = check.get("semantic_complete")
    omitted = str(check.get("omitted_info") or "").strip()
    ok = complete is True if require else complete is not False
    return ok, omitted


def _term_in_text(text: str, term: str) -> bool:
    """Apply alphanumeric boundaries only on alphanumeric edges; CJK edges match directly."""
    if not term:
        return False
    pat = _term_pattern(term)
    if pat is not None:
        return pat.search(text) is not None
    return term in text


_CJK_DIGITS = ("零", "一", "二", "三", "四", "五", "六", "七", "八", "九")
_EN_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_EN_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def _digits_to_cjk_variants(digits: str) -> set[str]:
    """Generate digit-by-digit CJK readings (handles years/codes and 0->零/〇)."""
    variants = [""]
    for ch in digits:
        d = int(ch)
        choices = ("零", "〇") if d == 0 else (_CJK_DIGITS[d],)
        variants = [prefix + c for prefix in variants for c in choices]
        if len(variants) > 32:
            break
    return set(variants)


def _section_to_cjk(section: int) -> set[str]:
    """Convert 1..9999 into natural Mandarin readings (including 一十/十 and 二/两)."""
    if section == 0:
        return {"零"}
    results = [""]
    units = ("千", "百", "十", "")
    vals = (section // 1000, (section // 100) % 10, (section // 10) % 10, section % 10)
    need_zero = False
    for idx, digit in enumerate(vals):
        if digit == 0:
            if any(vals[:idx]):
                need_zero = True
            continue
        unit = units[idx]
        if idx == 2 and digit == 1 and section < 20:
            digit_choices = ("", "一")
        elif digit == 2 and unit in {"千", "百"}:
            digit_choices = ("二", "两", "兩")
        elif section == 2:
            digit_choices = ("二", "两", "兩")
        else:
            digit_choices = (_CJK_DIGITS[digit],)
        prefix_zero = "零" if need_zero else ""
        results = [r + prefix_zero + dc + unit for r in results for dc in digit_choices]
        need_zero = False
    return {r for r in results if r}


def _int_to_cjk_variants(n: int) -> set[str]:
    if n == 0:
        return {"零", "〇"}
    if n >= 10**12:
        return set()
    groups = ((10**8, ("亿", "億")), (10**4, ("万", "萬")), (1, ("",)))
    variants: set[str] = {""}
    rem = n
    has_higher = False
    for divisor, unit_choices in groups:
        part, rem = divmod(rem, divisor)
        if part == 0:
            continue
        sec_forms = _section_to_cjk(part)
        if part == 2 and unit_choices[0]:
            sec_forms |= {"二", "两", "兩"}
        zero_bridge = ("零", "") if has_higher and part < 1000 else ("",)
        variants = {
            prev + zb + sec + u
            for prev in variants
            for zb in zero_bridge
            for sec in sec_forms
            for u in unit_choices
        }
        has_higher = True
        if len(variants) > 64:
            break
    return variants


def _int_to_en_variants(n: int) -> set[str]:
    if 0 <= n < 20:
        return {_EN_ONES[n]}
    if n < 100:
        tens, ones = divmod(n, 10)
        base = _EN_TENS[tens]
        return {base} if ones == 0 else {f"{base} {_EN_ONES[ones]}", f"{base}-{_EN_ONES[ones]}"}
    if n < 1000 and n % 100 == 0:
        return {f"{_EN_ONES[n // 100]} hundred"}
    if n < 20000 and n % 1000 == 0:
        return {f"{_EN_ONES[n // 1000]} thousand"}
    return set()


def number_preserved(number: str, candidate: str) -> bool:
    """Return True if an Arabic numeral appears verbatim or via natural CJK/English number words."""
    if number in candidate:
        return True
    plain = number.replace(",", "")
    if plain != number and plain in candidate:
        return True

    if "." in plain and plain.count(".") == 1:
        int_part, frac_part = plain.split(".")
        if int_part.isdigit() and frac_part.isdigit():
            int_forms = _int_to_cjk_variants(int(int_part))
            frac_forms = _digits_to_cjk_variants(frac_part)
            for dot in ("点", "點"):
                if any(f"{iv}{dot}{fv}" in candidate for iv in int_forms for fv in frac_forms):
                    return True
        return False

    if not plain.isdigit():
        return False

    value = int(plain)
    if len(plain) >= 2 and plain.startswith("0"):
        cjk_forms = _digits_to_cjk_variants(plain)
    else:
        cjk_forms = _int_to_cjk_variants(value) | _digits_to_cjk_variants(plain)
    if any(form and form in candidate for form in cjk_forms):
        return True

    lowered = candidate.casefold()
    return any(
        re.search(rf"\b{re.escape(word)}\b", lowered)
        for word in _int_to_en_variants(value)
    )


_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")


def _term_pattern(term: str) -> re.Pattern[str] | None:
    if not term:
        return None
    if re.search(r"[A-Za-z0-9]", term):
        prefix = r"(?<![A-Za-z0-9])" if re.match(r"^[A-Za-z0-9]", term) else ""
        suffix = r"(?![A-Za-z0-9])" if re.search(r"[A-Za-z0-9]$", term) else ""
        return re.compile(f"{prefix}{re.escape(term)}{suffix}", re.IGNORECASE)
    return None


def _term_spans(text: str, term: str) -> list[tuple[int, int]]:
    pat = _term_pattern(term)
    if pat is not None:
        return [(m.start(), m.end()) for m in pat.finditer(text)]
    spans: list[tuple[int, int]] = []
    start = 0
    while term:
        idx = text.find(term, start)
        if idx < 0:
            break
        spans.append((idx, idx + len(term)))
        start = idx + len(term)
    return spans


def _glossary_target_preserved(candidate: str, target: str) -> bool:
    if _term_in_text(candidate, target):
        return True
    if len(target) >= 3 and target.endswith("的"):
        return _term_in_text(candidate, target[:-1])
    return False


def check_fidelity_issues(
    source: str,
    candidate: str,
    glossary: dict[str, str] | None = None,
    *,
    include_length: bool = True,
) -> list[str]:
    """Flag fidelity problems with English->CJK ratio, longest-match glossary, numerals, and compound acronyms."""
    source = source.strip()
    candidate = candidate.strip()
    issues: list[str] = []
    if include_length and len(source) >= 12:
        latin_to_cjk = (
            len(re.findall(r"[A-Za-z]", source)) >= len(source) * 0.4
            and _CJK_CHAR_RE.search(candidate) is not None
        )
        ratio = 0.15 if latin_to_cjk else 0.25
        if len(candidate) <= max(2, int(len(source) * ratio)):
            issues.append("译文过短，疑似摘要或名词短语")

    glossary = glossary or {}
    pairs = sorted(
        [
            (term.strip(), target.strip())
            for term, target in glossary.items()
            if isinstance(term, str) and isinstance(target, str) and term.strip() and target.strip()
        ],
        key=lambda item: len(item[0]),
        reverse=True,
    )
    covered_spans: list[tuple[int, int]] = []
    matched_glossary: list[tuple[str, str]] = []
    for term, target in pairs:
        spans = _term_spans(source, term)
        uncovered = [
            span
            for span in spans
            if not any(cs <= span[0] and span[1] <= ce for cs, ce in covered_spans)
        ]
        if not uncovered:
            continue
        covered_spans.extend(uncovered)
        matched_glossary.append((term, target))
        if not _glossary_target_preserved(candidate, target):
            issues.append(f"术语“{term}”未使用固定译法“{target}”")

    for number in re.findall(r"\d+(?:[.,]\d+)*", source):
        if not number_preserved(number, candidate):
            issues.append(f"数字“{number}”未保留")

    for acronym in re.findall(r"\b[A-Z]{2,}(?:[-/][A-Z]{2,})*\b", source):
        if _term_in_text(candidate, acronym):
            continue
        exact = next(
            (target for term, target in pairs if term.casefold() == acronym.casefold()),
            "",
        )
        if exact and _glossary_target_preserved(candidate, exact):
            continue
        if any(
            _term_in_text(term, acronym) and _glossary_target_preserved(candidate, target)
            for term, target in matched_glossary
        ):
            continue
        issues.append(f"缩写“{acronym}”未保留或未按术语表改写")
    return issues


def _fidelity_issues(
    seg: Segment,
    text: str,
    glossary: dict[str, str] | None = None,
    *,
    include_length: bool = True,
    corrected_source: str | None = None,
) -> list[str]:
    """Flag fidelity problems; length is a soft heuristic and can be disabled after repair."""
    source = (corrected_source or seg.orig_text).strip()
    return check_fidelity_issues(source, text, glossary, include_length=include_length)


def _is_suspicious(seg: Segment, text: str, glossary: dict[str, str] | None = None) -> bool:
    """Heuristic only: triggers one repair, never a hard rejection by itself."""
    return bool(_fidelity_issues(seg, text, glossary))


def _corrected_source(seg: Segment, entry: dict) -> str | None:
    value = entry.get("corrected_source_text")
    if seg.speech_cue and isinstance(value, str) and 0 < len(value.strip()) <= max(256, 3 * len(seg.orig_text)):
        return value.strip()
    return None


def _repair_entries(
    client: OpenAI,
    context: DialogueContext,
    suspicious: list[tuple[Segment, dict]],
    errors: list[str] | None,
) -> dict[int, dict]:
    if not suspicious:
        return {}
    allowed_ids = {seg.id for seg, _ in suspicious}
    payload = context.payload([
        {
            **context.entry(seg),
            "previous_target_text": str(previous.get("target_text") or ""),
            "repair_reason": "、".join(_fidelity_issues(seg, str(previous.get("target_text") or ""), context.script.glossary))
            or "疑似摘要化或漏译",
        }
        for seg, previous in suspicious
    ])
    try:
        entries = complete_dialogue(client, TRANSLATION_REPAIR_PROMPT, payload)
    except (OpenAIError, ValueError, IndexError, json.JSONDecodeError):
        return {}
    repaired: dict[int, dict] = {}
    seen: set[int] = set()
    for entry in entries:
        seg_id, text = entry.get("id"), entry.get("target_text")
        if type(seg_id) is not int or seg_id not in allowed_ids:
            if errors is not None:
                errors.append(f"片段 #{seg_id} 不在修复白名单，忽略")
            continue
        if seg_id in seen:
            if errors is not None:
                errors.append(f"片段 #{seg_id} 修复结果重复，忽略后一次")
            continue
        seen.add(seg_id)
        if not isinstance(text, str) or not text.strip():
            if errors is not None:
                errors.append(f"片段 #{seg_id} 修复结果为空，保留上一版")
            continue
        repaired[seg_id] = {
            "id": seg_id,
            "target_text": text.strip(),
            "corrected_source_text": entry.get("corrected_source_text"),
            # Keep the repair's self-check so a false/incomplete result cannot
            # bypass validation when it is applied.
            "self_check": entry.get("self_check"),
        }
    for seg_id in sorted(allowed_ids - seen):
        if errors is not None:
            errors.append(f"片段 #{seg_id} 未返回修复结果，保留上一版")
    return repaired


def _is_non_speech(text: str) -> bool:
    """Conservative evidence check for keeping the original source audio.

    Only an explicit bracketed/parenthesized event marker is evidence. Language
    content and bare onomatopoeia are never treated as events by length alone.
    """
    return bool(_NON_SPEECH_EVENT_RE.search(text or ""))


def _apply_translation(
    seg: Segment,
    text: str,
    entry: dict,
    *,
    preserve_metadata: bool = False,
) -> bool:
    text = text.strip()
    complete, omitted = _self_check_flags(entry, require=preserve_metadata)
    if complete is False or omitted or not text:
        return False

    if preserve_metadata:
        # Repair only supplies replacement text; never reset emotion/action/keep_original.
        emotion = seg.emotion
        action = seg.action
        keep_original = seg.keep_original
    else:
        requested_emotion = entry.get("emotion")
        emotion = requested_emotion if isinstance(requested_emotion, str) and requested_emotion in EMOTIONS else seg.emotion
        requested_action = entry.get("action")
        action = requested_action.strip() if isinstance(requested_action, str) and requested_action.strip() else (seg.action or "idle")
        requested_keep = entry.get("keep_original") is True
        # A human-set keep_original is never cancelled by translation/repair.
        # The model alone cannot turn ordinary dialogue into "keep source audio".
        keep_original = seg.keep_original or (requested_keep and _is_non_speech(seg.orig_text))

    needs_resynth = (text, emotion, keep_original) != (seg.target_text, seg.emotion, seg.keep_original)
    seg.target_text = text
    if corrected := _corrected_source(seg, entry):
        seg.speech_cue.corrected_source_text = corrected
    seg.emotion = emotion
    seg.action = action
    seg.keep_original = keep_original
    if needs_resynth:
        seg.invalidate_audio()
    return True


def _batch_error(errors: list[str] | None, message: str) -> None:
    if errors is not None:
        errors.append(message)


def translate_script(
    script: ProjectScript,
    client: OpenAI,
    log: Callable[[str], None] | None = None,
    errors: list[str] | None = None,
    *,
    only_ids: set[int] | None = None,
) -> list[int]:
    context = DialogueContext(script)
    segments = [seg for seg in context.ordered if seg.orig_text.strip()]
    pending = segments if only_ids is None else [seg for seg in segments if seg.id in only_ids]
    if not pending:
        return []

    chunk_size = max(1, config.TRANSLATION_CHUNK_SIZE)
    batch_count = (len(pending) + chunk_size - 1) // chunk_size
    if log:
        log(f"使用完整 {len(segments)} 条对白作为上下文，按 {chunk_size} 条分批翻译（共 {batch_count} 批）")

    translated: list[int] = []
    completed_ids: set[int] = set()
    previous_ids: set[int] = set()
    all_ids = {seg.id for seg in pending}
    future_ids = set(all_ids)

    for offset in range(0, len(pending), chunk_size):
        batch = pending[offset:offset + chunk_size]
        batch_ids = {seg.id for seg in batch}
        future_ids -= batch_ids
        batch_payload = context.whole_dialogue_payload(batch, full_segments=segments)
        if log:
            log(f"调用导演 LLM 通读全文并翻译片段 #{batch[0].id}..#{batch[-1].id}（{len(batch)} 条）")
        try:
            entries = complete_dialogue(client, DIRECTOR_TRANSLATE_PROMPT, batch_payload)
        except (OpenAIError, ValueError, IndexError, json.JSONDecodeError) as exc:
            _batch_error(errors, f"片段 #{batch[0].id}..#{batch[-1].id} 翻译失败：{exc}")
            if log:
                log("本批翻译失败，保留当前台词")
            previous_ids |= batch_ids
            continue

        responded: set[int] = set()
        suspicious: list[tuple[Segment, dict]] = []
        for entry in entries:
            seg_id = entry.get("id")
            text = entry.get("target_text")
            if type(seg_id) is not int:
                _batch_error(errors, f"批次 #{batch[0].id}..#{batch[-1].id} 返回非法 id，忽略")
                continue
            if seg_id not in batch_ids:
                if seg_id in previous_ids:
                    kind = "属于已处理批次（重复/越批返回）"
                elif seg_id in future_ids:
                    kind = "属于后续批次（提前返回）"
                else:
                    kind = "不在本次任务片段内"
                _batch_error(errors, f"片段 #{seg_id} {kind}，忽略")
                continue
            if seg_id in responded:
                _batch_error(errors, f"片段 #{seg_id} 在当前批次重复返回，忽略后一次")
                continue
            responded.add(seg_id)
            if not isinstance(text, str) or not text.strip():
                _batch_error(errors, f"片段 #{seg_id} 译文为空或类型错误，保留上一版")
                continue

            seg = next(segment for segment in batch if segment.id == seg_id)
            complete, omitted = _self_check_flags(entry)
            if not complete or omitted or _fidelity_issues(
                seg, text, script.glossary, corrected_source=_corrected_source(seg, entry),
            ):
                suspicious.append((seg, entry))
                continue
            if _apply_translation(seg, text, entry):
                completed_ids.add(seg.id)
                translated.append(seg.id)

        for seg_id in sorted(batch_ids - responded):
            _batch_error(errors, f"片段 #{seg_id} 未在本批次返回，保留上一版")

        previous_ids |= batch_ids
        if not suspicious:
            continue

        repaired = _repair_entries(client, context, suspicious, errors)
        for seg, entry in suspicious:
            repair_entry = repaired.get(seg.id)
            text = repair_entry.get("target_text") if repair_entry else None
            issues = _fidelity_issues(
                seg, text or "", script.glossary, include_length=False,
                corrected_source=_corrected_source(seg, repair_entry or {}),
            )
            reasons = "、".join(issues) if text else "未返回修复结果"
            hard_issues = [issue for issue in issues if not issue.startswith("译文过短")]
            self_ok, self_note = _self_check_flags(repair_entry or {}, require=bool(repair_entry))
            if self_note:
                hard_issues.append(f"self_check 标注遗漏：{self_note}")
            if not self_ok:
                hard_issues.append("self_check.semantic_complete 非 true")
            if not text or hard_issues:
                _batch_error(errors, f"片段 #{seg.id} 修复后仍存在明确漏译或未通过自检（{reasons}），保留上一版")
                continue
            # Repair output is validated and applied without changing any metadata.
            if seg.id not in completed_ids and _apply_translation(seg, text, repair_entry, preserve_metadata=True):
                completed_ids.add(seg.id)
                translated.append(seg.id)

    return sorted(set(translated))
