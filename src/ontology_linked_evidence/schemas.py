"""Data models and selection interfaces for statement grounding and concept linking."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

KindLiteral = Literal["intervention", "observation"]
StatusLiteral = Literal["asserted", "negated", "hypothetical", "historical"]
ExperiencerLiteral = Literal["patient", "family"]
FailReason = Literal["location", "support", "polarity"]
LocationFailKind = Literal["off_by_1", "off_by_2", "farther", "absent", "invented_mark"]

VALID_KINDS = frozenset({"intervention", "observation"})
VALID_STATUSES = frozenset({"asserted", "negated", "hypothetical", "historical"})
VALID_EXPERIENCERS = frozenset({"patient", "family"})

EXTRACTION_WIRE_FIELD_ALIASES: dict[str, str] = {
    "s": "statement",
    "ct": "concept_terms",
    "k": "kind",
    "st": "status",
    "ex": "experiencer",
    "v": "value",
    "vt": "value_text",
    "ts": "time_start",
    "te": "time_end",
    "an": "anchors",
}

EXTRACTION_WIRE_ENUM_ALIASES: dict[str, dict[str, str]] = {
    "kind": {"i": "intervention", "o": "observation"},
    "status": {
        "a": "asserted",
        "n": "negated",
        "p": "hypothetical",
        "h": "historical",
    },
    "experiencer": {"p": "patient", "f": "family"},
}

LINK_METHOD_LEXICON = "lexicon"
LINK_METHOD_MODEL = "model_selection"

REASON_LINKED = "linked"
REASON_SEMANTIC_ABSTENTION = "semantic_abstention"
REASON_NO_CANDIDATES = "no_candidates"
REASON_AMBIGUITY = "ambiguity"
REASON_CONTESTED = "contested"
REASON_INVALID_RESPONSE = "invalid_response"
REASON_PROVIDER_FAILURE = "provider_failure"
REASON_NON_LEXICAL = "non_lexical_alias"
REASON_NEEDS_STATEMENT_SUPPORT = "needs_statement_support"
REASON_EXPANSION_SUSPECT = "expansion_suspect"


@dataclass(frozen=True)
class ExtractAnchor:
    document_id: str
    page: int
    line_start: int
    line_end: int
    snippet: str
    grounded: bool | None = None
    source_line_start: int | None = None
    source_line_end: int | None = None
    grounding_fail: FailReason | None = None
    location_fail_kind: LocationFailKind | None = None


@dataclass(frozen=True)
class DocumentAnchors:
    document_id: str
    anchors: tuple[ExtractAnchor, ...]


@dataclass(frozen=True)
class ExtractedAssertion:
    statement: str
    concept_terms: tuple[str, ...]
    kind: str
    status: str
    experiencer: str | None
    value: float | None
    value_text: str | None
    time_start: str | None
    time_end: str | None
    document_anchors: tuple[DocumentAnchors, ...]
    grounding_failed: bool = False
    assertion_id: str = field(default="")
    concept_term_flags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.assertion_id:
            object.__setattr__(self, "assertion_id", assertion_id_from_parts(self))

    @property
    def document_ids(self) -> tuple[str, ...]:
        return tuple(da.document_id for da in self.document_anchors)


def assertion_id_from_parts(assertion: ExtractedAssertion) -> str:
    parts = "|".join(
        [
            assertion.statement,
            ",".join(sorted(assertion.concept_terms)),
            assertion.kind,
            assertion.status,
            assertion.time_start or "",
            assertion.time_end or "",
            ",".join(sorted(assertion.document_ids)),
        ]
    )
    return hashlib.sha1(parts.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class VocabCandidate:
    concept_id: str
    preferred_name: str
    system: str = "ncit"
    version: str = "26.07d"
    definition: str | None = None
    semantic_types: tuple[str, ...] = ()
    alias_text: str = ""
    alias_norm: str = ""
    score: float = 0.0


@dataclass(frozen=True)
class TermMention:
    mention_id: str
    assertion_id: str
    patient_id: str
    document_ids: tuple[str, ...]
    occurrence_index: int
    raw_term: str
    normalized_term: str
    sibling_terms: tuple[str, ...]
    statement: str
    snippet: str
    term_flag: str = ""
    surrounding_context: str = ""


@dataclass(frozen=True)
class ResolvedConcept:
    concept_id: str
    system: str
    vocab_version: str
    preferred_name: str | None
    definition: str | None
    score: float


@dataclass(frozen=True)
class MentionOutcome:
    mention: TermMention
    resolved: ResolvedConcept | None
    reason: str
    candidate_ids: tuple[str, ...]
    candidate_fingerprint: str
    confidence: float | None = None
    link_method: str | None = None

    @property
    def mention_id(self) -> str:
        return self.mention.mention_id


@dataclass(frozen=True)
class ModelSelectionResult:
    selected_concept_id: str | None
    confidence: float


class ConceptSelector(Protocol):
    """Interface for model-based candidate selection with abstention (min_confidence = 0.55)."""

    def select_batch(
        self,
        items: list[tuple[TermMention, list[VocabCandidate]]],
    ) -> list[ModelSelectionResult]: ...


def candidate_fingerprint(candidates: list[VocabCandidate]) -> str:
    payload = ",".join(f"{c.concept_id}:{c.score:.4f}" for c in candidates)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def build_selection_request_payload(
    items: list[tuple[TermMention, list[VocabCandidate]]],
) -> dict[str, Any]:
    if not items:
        return {"statement": "", "terms": []}
    statement = items[0][0].statement
    surrounding = next(
        (m.surrounding_context for m, _ in items if m.surrounding_context),
        "",
    )
    payload: dict[str, Any] = {
        "statement": statement,
        "terms": [
            {
                "question_id": f"t{idx}",
                "mention_id": mention.mention_id,
                "raw_term": mention.raw_term,
                "snippet": mention.snippet,
                "sibling_terms": list(mention.sibling_terms),
                "candidates": [
                    {
                        "concept_id": c.concept_id,
                        "preferred_name": c.preferred_name,
                        "semantic_types": list(c.semantic_types),
                        "definition": (c.definition or "")[:400],
                    }
                    for c in candidates
                ],
            }
            for idx, (mention, candidates) in enumerate(items)
        ],
    }
    if surrounding:
        payload["surrounding_chart_context"] = surrounding
    return payload
