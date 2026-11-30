"""Exact-synonym lookup with short-word and statement-support acceptance gates."""
from __future__ import annotations

import re
from dataclasses import dataclass

from ontology_linked_evidence.normalize import normalize_alias
from ontology_linked_evidence.schemas import (
    LINK_METHOD_LEXICON,
    REASON_LINKED,
    MentionOutcome,
    ResolvedConcept,
    TermMention,
    VocabCandidate,
    candidate_fingerprint,
)

CONTESTED_LEXICON_REASONS = frozenset(
    {"not_unique", "non_lexical_alias", "needs_statement_support", "expansion_suspect"}
)

LEXICON_REASON_NON_LEXICAL = "non_lexical_alias"
LEXICON_REASON_NEEDS_STATEMENT = "needs_statement_support"
LEXICON_REASON_EXPANSION_SUSPECT = "expansion_suspect"

DEFAULT_LEXICAL_DEFER_MAX_LETTERS = 6


@dataclass(frozen=True)
class LexiconDecision:
    concept: VocabCandidate | None
    reason: str
    exact_hits: tuple[VocabCandidate, ...]


def alias_key(raw_term: str, normalized_term: str = "") -> str:
    return normalize_alias(raw_term) or normalize_alias(normalized_term)


def _singular(token: str) -> str:
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokens(text: str) -> set[str]:
    return {_singular(token) for token in normalize_alias(text or "").split()}


def has_lexical_support(chart_term: str, preferred_name: str) -> bool:
    chart_tokens = tokens(chart_term)
    return bool(chart_tokens) and chart_tokens <= tokens(preferred_name)


def statement_supports_name(evidence: str, preferred_name: str, alias_norm: str) -> bool:
    """True when ``evidence`` covers every token ``preferred_name`` adds beyond ``alias_norm``."""
    added = tokens(preferred_name) - tokens(alias_norm)
    if not added:
        return True
    if not evidence:
        return False
    return added <= tokens(evidence)


def is_short_single_token(
    alias_norm: str, *, max_letters: int = DEFAULT_LEXICAL_DEFER_MAX_LETTERS
) -> bool:
    if not alias_norm or len(alias_norm.split()) != 1:
        return False
    letters = re.sub(r"[^A-Za-z]", "", alias_norm)
    return len(letters) <= max_letters


def surviving_exact_hits(
    hits: list[VocabCandidate] | tuple[VocabCandidate, ...],
) -> list[VocabCandidate]:
    return [hit for hit in hits if hit.concept_id]


def select_lexicon_concept(
    alias_norm: str,
    hits: list[VocabCandidate],
    *,
    short_word_check: bool = True,
    lexical_defer_max_letters: int = DEFAULT_LEXICAL_DEFER_MAX_LETTERS,
    statement_gate_enabled: bool = True,
    statement_evidence: str = "",
) -> LexiconDecision:
    exact_hits = tuple(hit for hit in hits if hit.concept_id)
    if not alias_norm:
        return LexiconDecision(None, "empty_alias", exact_hits)
    surviving = surviving_exact_hits(exact_hits)
    if len(surviving) == 1:
        sole = surviving[0]
        if (
            short_word_check
            and is_short_single_token(alias_norm, max_letters=lexical_defer_max_letters)
            and not has_lexical_support(alias_norm, sole.preferred_name or "")
        ):
            return LexiconDecision(None, LEXICON_REASON_NON_LEXICAL, exact_hits)
        if statement_gate_enabled and not statement_supports_name(
            statement_evidence, sole.preferred_name or "", alias_norm
        ):
            return LexiconDecision(None, LEXICON_REASON_NEEDS_STATEMENT, exact_hits)
        return LexiconDecision(sole, "unique_exact_alias", exact_hits)
    if not surviving:
        return LexiconDecision(None, "no_exact_alias", exact_hits)
    return LexiconDecision(None, "not_unique", exact_hits)


def lexicon_linked_outcome(
    mention: TermMention,
    decision: LexiconDecision,
    *,
    vocab_version: str = "26.07d",
) -> MentionOutcome:
    if decision.concept is None:
        raise ValueError("lexicon_linked_outcome requires a selected concept")
    chosen = decision.concept
    candidates = list(decision.exact_hits) or [chosen]
    resolved = ResolvedConcept(
        concept_id=chosen.concept_id,
        system=chosen.system,
        vocab_version=vocab_version,
        preferred_name=chosen.preferred_name or None,
        definition=chosen.definition,
        score=chosen.score,
    )
    return MentionOutcome(
        mention=mention,
        resolved=resolved,
        reason=REASON_LINKED,
        candidate_ids=tuple(c.concept_id for c in candidates),
        candidate_fingerprint=candidate_fingerprint(candidates),
        confidence=1.0,
        link_method=LINK_METHOD_LEXICON,
    )
