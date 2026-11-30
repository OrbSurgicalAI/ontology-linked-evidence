"""Source-location, numeric-value, and checkbox-polarity verification for extracted assertions."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, replace
from typing import Callable, Literal

from ontology_linked_evidence.normalize import (
    CHECKED_TOKEN,
    DocumentPages,
    UNCHECKED_TOKEN,
    normalize_alias,
    normalize_page_text,
    strip_synthetic_line_prefixes,
)
from ontology_linked_evidence.schemas import (
    ExtractAnchor,
    ExtractedAssertion,
    FailReason,
    LocationFailKind,
)

CHECKED_MARKS = frozenset({CHECKED_TOKEN.lower(), "[checked]"})
UNCHECKED_MARKS = frozenset({UNCHECKED_TOKEN.lower(), "[unchecked]"})
ALL_MARKS = CHECKED_MARKS | UNCHECKED_MARKS
MARK_SPLIT_RE = re.compile(
    "(" + "|".join(re.escape(m) for m in sorted(ALL_MARKS, key=len, reverse=True)) + ")"
)
_FORM_TOKEN_RE = re.compile(r"\[x\]|\[ \]|[^\s]+")

_UNITS = ("cm", "kg", "mm", "ml", "mg", "db", "%")
_UNIT_LABELS = frozenset(_UNITS)
_VALUE_TEXT_UNIT_RE = re.compile(
    r"^(?P<num>\d+(?:\.\d+)?)\s+(?P<unit>" + "|".join(re.escape(u) for u in _UNITS) + r")$"
)
_UNIT_ONLY_RE = re.compile(r"^(?:" + "|".join(re.escape(u) for u in _UNITS) + r")$")
_OPTION_LEAD_RE = re.compile(r"^[\s|]*")

_WORD_NUMBERS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}
_ROMAN_NUMBERS = {
    2: ("ii",),
    3: ("iii",),
    4: ("iv",),
    6: ("vi",),
    7: ("vii",),
    8: ("viii",),
    9: ("ix",),
    10: ("x",),
}

TERM_FLAG_OK = ""
TERM_FLAG_EXPANSION_SUSPECT = "expansion_suspect"
SHORT_MIN_LETTERS = 2
SHORT_MAX_LETTERS = 6
LONG_TERM_LETTERS = 5
MAX_SNIPPET_TOKENS = 8
_STOPWORDS = frozenset(
    {
        "no", "on", "to", "of", "and", "the", "for", "with", "from", "all",
        "or", "as", "at", "by", "an", "is", "it", "in", "vs", "via",
        "are", "was", "were", "been", "has", "have", "had", "not", "but",
        "today", "daily",
    }
)

_FAIL_REASON_CODE: dict[FailReason, str] = {
    "location": "grounding_location",
    "support": "grounding_support",
    "polarity": "grounding_polarity",
}

RepairFn = Callable[[ExtractAnchor, list[str]], ExtractAnchor | None]


@dataclass(frozen=True)
class GroundingDecision:
    assertion_id: str
    document_id: str
    page: int
    line_start: int
    line_end: int
    snippet: str
    decision: Literal["retained", "retained_unverified", "rescued"]
    reason_code: str
    location_kind: LocationFailKind | None = None


@dataclass(frozen=True)
class GroundingResult:
    assertions: list[ExtractedAssertion]
    warnings: list[str]
    decisions: tuple[GroundingDecision, ...] = ()


def anchor_exists_on_page(snippet: str, page_lines: list[str]) -> bool:
    if not snippet:
        return False
    haystack = normalize_page_text("\n".join(page_lines), lowercase=True)
    if not haystack:
        return False
    normalized_snippet = normalize_page_text(snippet, lowercase=True)
    if normalized_snippet in haystack:
        return True
    fragments = [frag.strip() for frag in snippet.split("\n") if frag.strip()]
    if len(fragments) <= 1:
        return False
    return all(normalize_page_text(frag, lowercase=True) in haystack for frag in fragments)


def claimed_window_lines(anchor: ExtractAnchor, page_lines: list[str], *, slack: int = 0) -> list[str]:
    window_start = max(1, anchor.line_start - slack)
    window_end = anchor.line_end + slack
    return page_lines[window_start - 1 : window_end]


def anchor_within_claimed_lines(anchor: ExtractAnchor, page_lines: list[str], *, slack: int = 0) -> bool:
    return anchor_exists_on_page(anchor.snippet, claimed_window_lines(anchor, page_lines, slack=slack))


def _snippet_has_form_mark(snippet: str) -> bool:
    haystack = normalize_page_text(snippet, lowercase=True)
    return any(mark in haystack for mark in ALL_MARKS)


def _snippet_has_checked_mark(snippet: str) -> bool:
    haystack = normalize_page_text(snippet, lowercase=True)
    return any(mark in haystack for mark in CHECKED_MARKS)


def location_fail_kind(
    anchor: ExtractAnchor,
    page_lines: list[str],
    *,
    document_pages: dict[int, list[str]] | None = None,
) -> LocationFailKind:
    pages = document_pages if document_pages is not None else {anchor.page: page_lines}
    on_document = any(anchor_exists_on_page(anchor.snippet, lines) for lines in pages.values())
    if _snippet_has_checked_mark(anchor.snippet) and not on_document:
        return "invented_mark"
    if anchor_within_claimed_lines(anchor, page_lines, slack=1):
        return "off_by_1"
    if anchor_within_claimed_lines(anchor, page_lines, slack=2):
        return "off_by_2"
    if not on_document:
        return "absent"
    return "farther"


def _occurrences(haystack: str, needle: str) -> list[int]:
    hits: list[int] = []
    start = 0
    while needle:
        found = haystack.find(needle, start)
        if found < 0:
            break
        hits.append(found)
        start = found + 1
    return hits


def _offsets_to_lines(norms: list[str], start: int, end: int) -> tuple[int, int] | None:
    offset = 0
    line_start: int | None = None
    line_end: int | None = None
    for index, norm in enumerate(norms, start=1):
        lo = offset
        hi = offset + len(norm)
        if hi > start and lo < end:
            if line_start is None:
                line_start = index
            line_end = index
        offset = hi + 1
    if line_start is None or line_end is None:
        return None
    return line_start, line_end


def line_spans(page_lines: list[str], snippet: str) -> tuple[tuple[int, int], ...]:
    needle = normalize_page_text(snippet, lowercase=True)
    if not needle or not page_lines:
        return ()
    norms = [normalize_page_text(line, lowercase=True) for line in page_lines]
    haystack = " ".join(norms)
    return tuple(
        span
        for hit in _occurrences(haystack, needle)
        if (span := _offsets_to_lines(norms, hit, hit + len(needle))) is not None
    )


def unique_line_span(page_lines: list[str], snippet: str) -> tuple[int, int] | None:
    spans = line_spans(page_lines, snippet)
    if len(spans) != 1:
        return None
    return spans[0]


def claimed_contains_form_row_subsequence(snippet: str, window_lines: list[str]) -> bool:
    """Match pipe-delimited form snippets whose tokens appear in order on the claimed lines."""
    if "|" not in snippet or not _snippet_has_form_mark(snippet):
        return False
    needle = _FORM_TOKEN_RE.findall(normalize_page_text(snippet, lowercase=True))
    haystack = _FORM_TOKEN_RE.findall(normalize_page_text("\n".join(window_lines), lowercase=True))
    if not needle or not haystack:
        return False
    index = 0
    for token in haystack:
        if token == needle[index]:
            index += 1
            if index == len(needle):
                return True
    return False


def relocated_anchor(anchor: ExtractAnchor, line_start: int, line_end: int) -> ExtractAnchor:
    return replace(
        anchor,
        line_start=line_start,
        line_end=line_end,
        source_line_start=anchor.source_line_start or anchor.line_start,
        source_line_end=anchor.source_line_end or anchor.line_end,
    )


def relocate_distinctive_snippet(anchor: ExtractAnchor, page_lines: list[str]) -> ExtractAnchor | None:
    span = unique_line_span(page_lines, anchor.snippet)
    if span is None:
        return None
    span_start, span_end = span
    if span_start == anchor.line_start and span_end == anchor.line_end:
        return None
    return relocated_anchor(anchor, span_start, span_end)


def _numeric_form(value: float) -> str:
    return str(int(value)) if value == int(value) else str(value)


def _numeric_forms(value: float) -> tuple[str, ...]:
    forms = {_numeric_form(value)}
    if value == int(value):
        whole = int(value)
        forms.update({f"{whole}.0", f"{whole}.00"})
        grouped = f"{abs(whole):,}"
        if whole < 0:
            grouped = f"-{grouped}"
        if "," in grouped:
            forms.add(grouped)
        return tuple(forms)
    text = str(value)
    if "." not in text:
        return tuple(forms)
    whole, frac = text.split(".", 1)
    forms.update({f"{whole}.{frac}0", f"{whole}.{frac}00"})
    if whole == "0":
        forms.update({f".{frac}", f".{frac}0"})
    return tuple(forms)


def _numeric_in(haystack: str, form: str) -> bool:
    return re.search(rf"(?<!\d){re.escape(form)}(?!\d)", haystack) is not None


def _any_numeric_in(haystack: str, value: float) -> str | None:
    for form in _numeric_forms(value):
        if _numeric_in(haystack, form):
            return form
    return None


def _word_number_in(haystack: str, value: float) -> bool:
    if value != int(value):
        return False
    target = int(value)
    if target < 0 or target > 10:
        return False
    for word, number in _WORD_NUMBERS.items():
        if number == target and re.search(rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])", haystack):
            return True
    return False


def _roman_in(haystack: str, value: float) -> bool:
    if value != int(value):
        return False
    for word in _ROMAN_NUMBERS.get(int(value), ()):
        if re.search(rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])", haystack):
            return True
    return False


def window_supports_numeric_value(window: str, value: float) -> bool:
    haystack = normalize_page_text(window, lowercase=True)
    if not haystack:
        return False
    return (
        _any_numeric_in(haystack, value) is not None
        or _word_number_in(haystack, value)
        or _roman_in(haystack, value)
    )


def _normalized_value_text(value_text: str) -> str:
    return normalize_page_text(strip_synthetic_line_prefixes(value_text), lowercase=True)


def _value_text_supported(
    assertion: ExtractedAssertion, window: str
) -> tuple[bool, tuple[str, bool] | None]:
    if not assertion.value_text:
        return False, None
    value_text = _normalized_value_text(assertion.value_text)
    if not value_text:
        return False, None
    if value_text in window:
        return True, (value_text, False)
    match = _VALUE_TEXT_UNIT_RE.fullmatch(value_text)
    if match is not None:
        num = match.group("num")
        unit = match.group("unit")
        unit_ok = re.search(rf"(?<![a-z0-9]){re.escape(unit)}(?![a-z0-9])", window) is not None
        if (assertion.value is None or num in _numeric_forms(assertion.value)) and _numeric_in(window, num) and unit_ok:
            return True, (num, True)
    if _UNIT_ONLY_RE.fullmatch(value_text) and assertion.value is not None:
        if _any_numeric_in(window, assertion.value) is not None:
            return True, (value_text, False)
    return False, None


def _support_labels(
    assertion: ExtractedAssertion, window: str
) -> tuple[bool, list[tuple[str, bool]], bool]:
    found: list[tuple[str, bool]] = []
    value_text_ok, value_text_label = _value_text_supported(assertion, window)
    if value_text_label is not None:
        found.append(value_text_label)

    if assertion.value is not None:
        form = _any_numeric_in(window, assertion.value)
        if form is None and _word_number_in(window, assertion.value):
            form = _numeric_form(assertion.value)
        if form is None and _roman_in(window, assertion.value):
            form = _numeric_form(assertion.value)
        if form is None and not value_text_ok:
            return False, found, False
        if form is not None:
            found.append((form, True))

    for term in assertion.concept_terms:
        normalized_term = normalize_page_text(term, lowercase=True)
        if normalized_term and normalized_term in window:
            found.append((normalized_term, False))

    drop_value_text = bool(assertion.value_text) and not value_text_ok
    return True, found, drop_value_text


def _label_at_option_start(option_text: str, label: str, *, numeric: bool) -> bool:
    remainder = _OPTION_LEAD_RE.sub("", option_text)
    if not remainder or not remainder.startswith(label):
        return False
    if not numeric:
        return True
    rest = remainder[len(label) :]
    return not rest[:1].isdigit()


def _polarity_fails(window: str, labels: list[tuple[str, bool]]) -> bool:
    targets = (
        [(lbl, num) for lbl, num in labels if num or lbl not in _UNIT_LABELS]
        if any(num for _, num in labels)
        else labels
    )
    if not targets or not any(mark in window for mark in ALL_MARKS):
        return False

    parts = MARK_SPLIT_RE.split(window)
    checked_options: list[str] = []
    unchecked_options: list[str] = []
    idx = 1
    while idx < len(parts):
        mark = parts[idx]
        following = parts[idx + 1] if idx + 1 < len(parts) else ""
        if mark in CHECKED_MARKS:
            checked_options.append(following)
        elif mark in UNCHECKED_MARKS:
            unchecked_options.append(following)
        idx += 2

    for label, numeric in targets:
        in_checked = any(_label_at_option_start(opt, label, numeric=numeric) for opt in checked_options)
        in_unchecked = any(_label_at_option_start(opt, label, numeric=numeric) for opt in unchecked_options)
        if in_unchecked and not in_checked:
            return True
    return False


def anchor_supports_claim(assertion: ExtractedAssertion, window_text: str) -> FailReason | None:
    window = normalize_page_text(window_text, lowercase=True)
    required_ok, found_labels, _drop = _support_labels(assertion, window)
    if not required_ok:
        return "support"
    if assertion.status == "asserted" and _polarity_fails(window, found_labels):
        return "polarity"
    return None


def _location_window(
    anchor: ExtractAnchor, page_lines: list[str]
) -> tuple[list[str], int, int] | None:
    claimed = claimed_window_lines(anchor, page_lines)
    if anchor_exists_on_page(anchor.snippet, claimed) or claimed_contains_form_row_subsequence(
        anchor.snippet, claimed
    ):
        return claimed, anchor.line_start, anchor.line_end
    span = unique_line_span(page_lines, anchor.snippet)
    if span is None:
        return None
    span_start, span_end = span
    return page_lines[span_start - 1 : span_end], span_start, span_end


def _extend_window_for_value_text(
    assertion: ExtractedAssertion,
    anchor: ExtractAnchor,
    page_lines: list[str],
    window_lines: list[str],
    window_start: int,
    window_end: int,
) -> tuple[list[str], ExtractAnchor]:
    working = (
        anchor
        if window_start == anchor.line_start and window_end == anchor.line_end
        else relocated_anchor(anchor, window_start, window_end)
    )
    if not assertion.value_text:
        return window_lines, working
    value_text = _normalized_value_text(assertion.value_text)
    if not value_text:
        return window_lines, working
    if value_text in normalize_page_text("\n".join(window_lines), lowercase=True):
        return window_lines, working
    next_end = window_end + 1
    if next_end > len(page_lines):
        return window_lines, working
    extended = page_lines[window_start - 1 : next_end]
    if value_text not in normalize_page_text("\n".join(extended), lowercase=True):
        return window_lines, working
    return extended, relocated_anchor(anchor, window_start, next_end)


def _make_decision(
    assertion: ExtractedAssertion,
    anchor: ExtractAnchor,
    decision: Literal["retained", "retained_unverified", "rescued"],
    reason_code: str,
    location_kind: LocationFailKind | None = None,
) -> GroundingDecision:
    return GroundingDecision(
        assertion_id=assertion.assertion_id,
        document_id=anchor.document_id,
        page=anchor.page,
        line_start=anchor.line_start,
        line_end=anchor.line_end,
        snippet=anchor.snippet,
        decision=decision,
        reason_code=reason_code,
        location_kind=location_kind,
    )


def _ground_one_anchor(
    anchor: ExtractAnchor,
    assertion: ExtractedAssertion,
    page_map: dict[int, list[str]],
    repair_fn: RepairFn | None,
) -> tuple[ExtractAnchor, FailReason | None, GroundingDecision | None, bool]:
    page_lines = page_map.get(anchor.page, [])
    window = _location_window(anchor, page_lines)
    if window is None:
        reason: FailReason | None = "location"
        working = anchor
        drop_vt = False
    else:
        w_lines, w_start, w_end = window
        w_lines, working = _extend_window_for_value_text(
            assertion, anchor, page_lines, w_lines, w_start, w_end
        )
        w_norm = normalize_page_text("\n".join(w_lines), lowercase=True)
        req_ok, found_lbls, drop_vt = _support_labels(assertion, w_norm)
        if not req_ok:
            reason = "support"
            drop_vt = False
        elif assertion.status == "asserted" and _polarity_fails(w_norm, found_lbls):
            reason = "polarity"
            drop_vt = False
        else:
            reason = None

    if reason is None:
        grounded = replace(working, grounded=True)
        rescued = working.line_start != anchor.line_start or working.line_end != anchor.line_end
        if rescued and repair_fn is None:
            return grounded, None, _make_decision(assertion, grounded, "rescued", "repair_rescued"), drop_vt
        return grounded, None, None, drop_vt

    if repair_fn is not None:
        candidate = repair_fn(anchor, page_lines)
        if candidate is not None:
            rep_win = _location_window(candidate, page_lines)
            if rep_win is not None and anchor_supports_claim(assertion, "\n".join(rep_win[0])) is None:
                grounded = replace(candidate, grounded=True)
                return grounded, None, _make_decision(assertion, grounded, "rescued", "repair_rescued"), False

    kind = location_fail_kind(anchor, page_lines, document_pages=page_map) if reason == "location" else None
    failed = replace(anchor, grounded=False, grounding_fail=reason, location_fail_kind=kind)
    return (
        failed,
        reason,
        _make_decision(assertion, failed, "retained_unverified", _FAIL_REASON_CODE[reason], kind),
        False,
    )


def flag_suspect_terms(
    concept_terms: tuple[str, ...] | list[str],
    snippet: str,
    doc_tokens: set[str],
    *,
    statement: str = "",
) -> tuple[str, ...]:
    raw_tokens = [
        chunk.strip(" \t\n\r.,;:!?()[]{}'\"+-*/\\|=")
        for chunk in re.split(r"\s+", snippet or "")
        if chunk.strip(" \t\n\r.,;:!?()[]{}'\"+-*/\\|=")
    ]
    short_acronyms: list[str] = []
    for raw in raw_tokens:
        letters = re.sub(r"[^A-Za-z]", "", raw)
        if SHORT_MIN_LETTERS <= len(letters) <= SHORT_MAX_LETTERS and sum(c.isupper() for c in letters) >= 2:
            key = normalize_alias(raw)
            if key and key not in _STOPWORDS and len(key.split()) == 1:
                short_acronyms.append(key)

    snippet_tokens = set(normalize_alias(snippet).split())
    statement_tokens = set(normalize_alias(statement).split())
    flags: list[str] = []
    for term in concept_terms:
        term_tokens = set(normalize_alias(term or "").split())
        if term_tokens and term_tokens <= doc_tokens:
            flags.append(TERM_FLAG_OK)
            continue
        has_abbrev_ctx = (
            bool(term_tokens)
            and bool(snippet_tokens)
            and len(snippet_tokens) <= MAX_SNIPPET_TOKENS
            and not (term_tokens & snippet_tokens)
            and bool(short_acronyms)
        )
        is_long = len(term_tokens) > 1 or len(re.sub(r"[^a-z]", "", normalize_alias(term))) > LONG_TERM_LETTERS
        is_echoed = bool(statement) and bool(term_tokens) and (term_tokens <= statement_tokens)
        flags.append(TERM_FLAG_EXPANSION_SUSPECT if (has_abbrev_ctx and (is_long or is_echoed)) else TERM_FLAG_OK)
    return tuple(flags)


def ground_assertions(
    assertions: list[ExtractedAssertion],
    document_pages: DocumentPages,
    *,
    repair_fn: RepairFn | None = None,
) -> GroundingResult:
    warnings: list[str] = []
    grounded_assertions: list[ExtractedAssertion] = []
    decisions: list[GroundingDecision] = []

    for assertion in assertions:
        new_document_anchors = []
        any_grounded = False
        fail_reasons: list[FailReason] = []
        drop_value_text = False
        value_text_verified = False

        for doc_anchors in assertion.document_anchors:
            page_map = document_pages.get(doc_anchors.document_id, {})
            new_anchors = []
            for anchor in doc_anchors.anchors:
                grounded_anchor, reason, decision, drop_vt = _ground_one_anchor(
                    anchor, assertion, page_map, repair_fn
                )
                new_anchors.append(grounded_anchor)
                if decision is not None:
                    decisions.append(decision)
                if reason is not None:
                    fail_reasons.append(reason)
                elif drop_vt:
                    drop_value_text = True
                else:
                    value_text_verified = True

            new_document_anchors.append(replace(doc_anchors, anchors=tuple(new_anchors)))
            if any(a.grounded for a in new_anchors):
                any_grounded = True

        if fail_reasons:
            counts = Counter(fail_reasons)
            detail = ", ".join(f"{k}={counts[k]}" for k in ("location", "support", "polarity") if counts[k])
            warnings.append(
                f"assertion {assertion.assertion_id[:12]}: {len(fail_reasons)} anchor(s) failed ({detail})"
            )

        grounding_failed = not any_grounded
        cleared_value_text = drop_value_text and not value_text_verified and not grounding_failed

        pooled_tokens: set[str] = set()
        first_snippet = ""
        for da in new_document_anchors:
            if not first_snippet and da.anchors:
                first_snippet = da.anchors[0].snippet
            for lines in (document_pages.get(da.document_id) or {}).values():
                pooled_tokens.update(normalize_alias("\n".join(lines)).split())

        term_flags = flag_suspect_terms(
            assertion.concept_terms,
            first_snippet,
            pooled_tokens,
            statement=assertion.statement,
        )

        grounded_assertions.append(
            replace(
                assertion,
                document_anchors=tuple(new_document_anchors),
                grounding_failed=grounding_failed,
                value_text=None if cleared_value_text else assertion.value_text,
                concept_term_flags=term_flags,
            )
        )

    return GroundingResult(grounded_assertions, warnings, tuple(decisions))
