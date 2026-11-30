"""Combined BM25 + BioLORD candidate retrieval, reciprocal rank fusion, and linking cascade."""
from __future__ import annotations

from dataclasses import dataclass

from ontology_linked_evidence.grounding import TERM_FLAG_EXPANSION_SUSPECT
from ontology_linked_evidence.lexicon import (
    CONTESTED_LEXICON_REASONS,
    DEFAULT_LEXICAL_DEFER_MAX_LETTERS,
    LEXICON_REASON_EXPANSION_SUSPECT,
    LexiconDecision,
    alias_key,
    lexicon_linked_outcome,
    select_lexicon_concept,
    surviving_exact_hits,
)
from ontology_linked_evidence.schemas import (
    LINK_METHOD_MODEL,
    REASON_CONTESTED,
    REASON_EXPANSION_SUSPECT,
    REASON_LINKED,
    REASON_NEEDS_STATEMENT_SUPPORT,
    REASON_NON_LEXICAL,
    REASON_NO_CANDIDATES,
    REASON_SEMANTIC_ABSTENTION,
    ConceptSelector,
    MentionOutcome,
    ResolvedConcept,
    TermMention,
    VocabCandidate,
    candidate_fingerprint,
)

ARM_BM25 = "bm25"
ARM_SEMANTIC = "semantic"
ARM_UNION = "union"
ARM_RRF = "rrf"
ARMS: tuple[str, ...] = (ARM_BM25, ARM_SEMANTIC, ARM_UNION, ARM_RRF)


@dataclass(frozen=True)
class OperatingPoint:
    floor: float = 45.0
    source_depth: int = 15
    cap: int = 25
    rrf_k: int = 10
    w_bm25: float = 1.0
    w_vec: float = 1.0

    def key(self) -> str:
        return (
            f"floor={self.floor:g}|depth={self.source_depth}|cap={self.cap}"
            f"|rrf_k={self.rrf_k}|w={self.w_bm25:g}/{self.w_vec:g}"
        )


def _dedupe(ids: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for concept_id in ids:
        if not concept_id or concept_id in seen:
            continue
        seen.add(concept_id)
        out.append(concept_id)
    return out


def lexical_order(scored: list[tuple[str, float]], *, floor: float, depth: int) -> list[str]:
    survivors = [(cid, score) for cid, score in scored if cid and score >= floor]
    survivors.sort(key=lambda item: (-item[1], item[0]))
    ordered = _dedupe([cid for cid, _ in survivors])
    return ordered[:depth] if depth > 0 else ordered


def semantic_order(ids: list[str], *, depth: int) -> list[str]:
    ordered = _dedupe(list(ids))
    return ordered[:depth] if depth > 0 else ordered


def union_order(lexical: list[str], semantic: list[str]) -> list[str]:
    return lexical + [cid for cid in semantic if cid not in set(lexical)]


def rrf_order(
    lexical: list[str],
    semantic: list[str],
    *,
    rrf_k: int = 10,
    w_bm25: float = 1.0,
    w_vec: float = 1.0,
) -> list[str]:
    scores: dict[str, float] = {}
    for rank, cid in enumerate(lexical, start=1):
        scores[cid] = scores.get(cid, 0.0) + w_bm25 / (rrf_k + rank)
    for rank, cid in enumerate(semantic, start=1):
        scores[cid] = scores.get(cid, 0.0) + w_vec / (rrf_k + rank)
    return sorted(scores, key=lambda cid: (-scores[cid], cid))


def apply_cap(ids: list[str], cap: int) -> list[str]:
    return list(ids[:cap]) if cap > 0 else list(ids)


def build_arms(
    lexical_scored: list[tuple[str, float]],
    semantic_ids: list[str],
    point: OperatingPoint | None = None,
) -> dict[str, list[str]]:
    op = point or OperatingPoint()
    lexical = lexical_order(lexical_scored, floor=op.floor, depth=op.source_depth)
    semantic = semantic_order(semantic_ids, depth=op.source_depth)
    uncapped = {
        ARM_BM25: lexical,
        ARM_SEMANTIC: semantic,
        ARM_UNION: union_order(lexical, semantic),
        ARM_RRF: rrf_order(
            lexical,
            semantic,
            rrf_k=op.rrf_k,
            w_bm25=op.w_bm25,
            w_vec=op.w_vec,
        ),
    }
    return {name: apply_cap(ids, op.cap) for name, ids in uncapped.items()}


_FALLBACK_REASON_MAP = {
    "non_lexical_alias": REASON_NON_LEXICAL,
    "needs_statement_support": REASON_NEEDS_STATEMENT_SUPPORT,
    "expansion_suspect": REASON_EXPANSION_SUSPECT,
}


def resolve_mentions_reference(
    mentions: list[TermMention],
    *,
    exact_aliases_by_key: dict[str, list[VocabCandidate]],
    combined_candidates_by_norm: dict[str, list[VocabCandidate]],
    selector: ConceptSelector | None = None,
    min_confidence: float = 0.55,
    short_word_check: bool = True,
    statement_support_check: bool = True,
    vocab_version: str = "26.07d",
) -> list[MentionOutcome]:
    pending: list[tuple[TermMention, list[VocabCandidate]]] = []
    outcomes_by_id: dict[str, MentionOutcome] = {}

    for mention in mentions:
        key = alias_key(mention.raw_term, mention.normalized_term)
        decision = select_lexicon_concept(
            key,
            exact_aliases_by_key.get(key) or [],
            short_word_check=short_word_check,
            lexical_defer_max_letters=DEFAULT_LEXICAL_DEFER_MAX_LETTERS,
            statement_gate_enabled=statement_support_check,
            statement_evidence=" ".join([mention.statement, *mention.sibling_terms]),
        )
        if decision.concept is not None and mention.term_flag == TERM_FLAG_EXPANSION_SUSPECT:
            decision = LexiconDecision(None, LEXICON_REASON_EXPANSION_SUSPECT, decision.exact_hits)

        if decision.concept is not None:
            outcomes_by_id[mention.mention_id] = lexicon_linked_outcome(
                mention, decision, vocab_version=vocab_version
            )
            continue

        contest = surviving_exact_hits(decision.exact_hits)
        if decision.reason in CONTESTED_LEXICON_REASONS and contest:
            if selector is not None:
                pending.append((mention, contest))
            else:
                outcomes_by_id[mention.mention_id] = MentionOutcome(
                    mention=mention,
                    resolved=None,
                    reason=_FALLBACK_REASON_MAP.get(decision.reason, REASON_CONTESTED),
                    candidate_ids=tuple(c.concept_id for c in contest),
                    candidate_fingerprint=candidate_fingerprint(contest),
                )
            continue

        combined = combined_candidates_by_norm.get(mention.normalized_term) or []
        if combined:
            if selector is not None:
                pending.append((mention, combined))
            else:
                outcomes_by_id[mention.mention_id] = MentionOutcome(
                    mention=mention,
                    resolved=None,
                    reason=REASON_SEMANTIC_ABSTENTION,
                    candidate_ids=tuple(c.concept_id for c in combined),
                    candidate_fingerprint=candidate_fingerprint(combined),
                )
            continue

        outcomes_by_id[mention.mention_id] = MentionOutcome(
            mention=mention,
            resolved=None,
            reason=REASON_NO_CANDIDATES,
            candidate_ids=(),
            candidate_fingerprint=candidate_fingerprint([]),
        )

    if pending and selector is not None:
        selections = selector.select_batch(pending)
        for (mention, candidates), result in zip(pending, selections, strict=True):
            by_cid = {c.concept_id: c for c in candidates}
            chosen = (
                by_cid.get(result.selected_concept_id)
                if result.selected_concept_id is not None and result.confidence >= min_confidence
                else None
            )
            if chosen is not None:
                outcomes_by_id[mention.mention_id] = MentionOutcome(
                    mention=mention,
                    resolved=ResolvedConcept(
                        concept_id=chosen.concept_id,
                        system=chosen.system,
                        vocab_version=vocab_version,
                        preferred_name=chosen.preferred_name or None,
                        definition=chosen.definition,
                        score=chosen.score,
                    ),
                    reason=REASON_LINKED,
                    candidate_ids=tuple(c.concept_id for c in candidates),
                    candidate_fingerprint=candidate_fingerprint(candidates),
                    confidence=float(result.confidence),
                    link_method=LINK_METHOD_MODEL,
                )
            else:
                outcomes_by_id[mention.mention_id] = MentionOutcome(
                    mention=mention,
                    resolved=None,
                    reason=REASON_SEMANTIC_ABSTENTION,
                    candidate_ids=tuple(c.concept_id for c in candidates),
                    candidate_fingerprint=candidate_fingerprint(candidates),
                )

    return [outcomes_by_id[m.mention_id] for m in mentions]
