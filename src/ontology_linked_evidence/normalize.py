"""Text, checkbox, and page-line normalization helpers."""
from __future__ import annotations

import re
import unicodedata

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCTUATION_RE = re.compile(r"[^\w\s]")
PAGE_HEADER_RE = re.compile(r"^=== PAGE (\d+) ===$")
LINE_RE = re.compile(r"^L(\d+): (.*)$")
SYNTHETIC_LINE_PREFIX_RE = re.compile(r"(?m)^L\d+:[ \t]+")

CHECKED_TOKEN = "[x]"
UNCHECKED_TOKEN = "[ ]"

_RAW_CHECKED_MARKERS = (
    "☑",
    "☒",
    "✓",
    "✔",
    "[x]",
    "[X]",
    "(x)",
    "(X)",
    "⊗",
    "✖",
    "✗",
    "✘",
    "◉",
    "●",
    "⦿",
)
_RAW_UNCHECKED_MARKERS = (
    "☐",
    "□",
    "[ ]",
    "( )",
    "◯",
    "⭘",
    "○",
)

_CHECKED_PATTERN = re.compile(
    "|".join(map(re.escape, sorted(_RAW_CHECKED_MARKERS, key=len, reverse=True)))
)
_UNCHECKED_PATTERN = re.compile(
    "|".join(map(re.escape, sorted(_RAW_UNCHECKED_MARKERS, key=len, reverse=True)))
)

_VARIANTS = {
    "tumour": "tumor",
    "colour": "color",
    "haemorrhage": "hemorrhage",
    "oedema": "edema",
    "anaemia": "anemia",
    "leukaemia": "leukemia",
    "×": "x",
    "−": "-",
}

PageLines = dict[int, list[str]]
DocumentPages = dict[str, PageLines]


def normalize_for_linking(text: str, *, strip_punctuation: bool = False) -> str:
    if not text:
        return ""

    value = text.lower().strip()
    value = _WHITESPACE_RE.sub(" ", value)
    value = unicodedata.normalize("NFKD", value)
    value = "".join(c for c in value if not unicodedata.combining(c))

    for source, target in _VARIANTS.items():
        value = value.replace(source, target)

    if strip_punctuation:
        value = _PUNCTUATION_RE.sub(" ", value)
        value = _WHITESPACE_RE.sub(" ", value)

    return value.strip()


def normalize_alias(text: str) -> str:
    return normalize_for_linking(text, strip_punctuation=True)


def normalize_checkboxes(text: str) -> str:
    if not text:
        return text
    text = _CHECKED_PATTERN.sub(CHECKED_TOKEN, text)
    text = _UNCHECKED_PATTERN.sub(UNCHECKED_TOKEN, text)
    return text


def normalize_page_text(text: str, *, lowercase: bool = False) -> str:
    normalized = _WHITESPACE_RE.sub(" ", text or "").strip()
    return normalized.lower() if lowercase else normalized


def strip_synthetic_line_prefixes(text: str) -> str:
    return SYNTHETIC_LINE_PREFIX_RE.sub("", text or "")


def render_pages(pages: list[tuple[int, list[str]]]) -> str:
    blocks: list[str] = []
    for page_num, lines in pages:
        header = f"=== PAGE {page_num} ==="
        body = "\n".join(f"L{idx}: {line}" for idx, line in enumerate(lines, start=1))
        blocks.append(f"{header}\n{body}" if body else header)
    return "\n\n".join(blocks)


def parse_rendered_text(text: str) -> PageLines:
    pages: PageLines = {}
    current_page: int | None = None
    for raw_line in (text or "").splitlines():
        header_match = PAGE_HEADER_RE.match(raw_line)
        if header_match:
            current_page = int(header_match.group(1))
            pages.setdefault(current_page, [])
            continue
        if current_page is None:
            continue
        line_match = LINE_RE.match(raw_line)
        if line_match:
            pages[current_page].append(line_match.group(2))
    return pages


__all__ = [
    "CHECKED_TOKEN",
    "DocumentPages",
    "PageLines",
    "UNCHECKED_TOKEN",
    "normalize_alias",
    "normalize_checkboxes",
    "normalize_for_linking",
    "normalize_page_text",
    "parse_rendered_text",
    "render_pages",
    "strip_synthetic_line_prefixes",
]
