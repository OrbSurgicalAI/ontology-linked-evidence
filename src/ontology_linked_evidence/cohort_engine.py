"""Scoped cohort query evaluation and shared cohort operations."""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from math import comb
from typing import Any, Literal

from ontology_linked_evidence.normalize import normalize_alias
from ontology_linked_evidence.predicate import (
    AndNode,
    CohortPredicate,
    ConceptFilters,
    ConceptNode,
    ExistsNode,
    ExistsScope,
    NotNode,
    OrNode,
    PredicateDefaults,
    PredicateNode,
)

ScopedPair = tuple[str, str]

MEMGRAPH_CONCEPT_ROUTE_CYPHER = """
MATCH (c:Concept)
WHERE c.concept_id = $query OR toLower(c.preferred_name) = toLower($query)
WITH c AS qc
MATCH (leaf:Concept)-[:IS_A*0..]->(qc)
MATCH (p:Patient)-[:HAS_ASSERTION]->(a:Assertion)-[ab:ABOUT]->(leaf)
WHERE coalesce(a.grounding_failed, false) = false
  AND ($min_confidence IS NULL OR coalesce(ab.confidence, 1.0) >= $min_confidence)
OPTIONAL MATCH (a)-[:FROM]->(d:Document)
RETURN DISTINCT p.patient_id AS patient_id,
       a.assertion_id AS assertion_id,
       a.status AS status,
       a.experiencer AS experiencer,
       collect(DISTINCT d.document_id) AS document_ids,
       [dt IN collect(DISTINCT d.date) WHERE dt IS NOT NULL] AS document_dates,
       qc.concept_id AS concept_id,
       qc.preferred_name AS preferred_name
"""


@dataclass(frozen=True)
class GraphConcept:
    concept_id: str
    preferred_name: str
    synonyms: tuple[str, ...] = ()
    ncit_release: str = "26.07d"


@dataclass(frozen=True)
class GraphDocument:
    document_id: str
    patient_id: str
    doc_type: str
    date: str | None = None
    text: str = ""


@dataclass(frozen=True)
class SourcePassageAnchor:
    document_id: str
    page: int
    line_start: int
    line_end: int
    snippet: str


@dataclass(frozen=True)
class GraphAssertion:
    assertion_id: str
    patient_id: str
    statement: str
    status: Literal["asserted", "negated", "hypothetical", "historical"] = "asserted"
    experiencer: Literal["patient", "family"] = "patient"
    concept_links: tuple[str, ...] = ()
    anchors: tuple[SourcePassageAnchor, ...] = ()
    grounding_failed: bool = False
    value: float | None = None
    value_text: str | None = None
    date: str | None = None


@dataclass
class InMemoryEvidenceGraph:
    graph_version: str = "demo-v1"
    patients: dict[str, dict[str, Any]] = field(default_factory=dict)
    documents: dict[str, GraphDocument] = field(default_factory=dict)
    assertions: dict[str, GraphAssertion] = field(default_factory=dict)
    concepts: dict[str, GraphConcept] = field(default_factory=dict)
    is_a_parents: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))

    def add_concept(self, concept: GraphConcept, *, parents: list[str] | None = None) -> None:
        self.concepts[concept.concept_id] = concept
        for parent_id in parents or []:
            self.is_a_parents[concept.concept_id].add(parent_id)

    def add_patient(self, patient_id: str, **attributes: Any) -> None:
        self.patients[patient_id] = dict(attributes)

    def add_document(self, document: GraphDocument) -> None:
        self.documents[document.document_id] = document
        self.patients.setdefault(document.patient_id, {})

    def add_assertion(self, assertion: GraphAssertion) -> None:
        self.assertions[assertion.assertion_id] = assertion
        self.patients.setdefault(assertion.patient_id, {})

    def descendants_and_self(self, root_concept_id: str) -> set[str]:
        children_by_parent: dict[str, set[str]] = defaultdict(set)
        for child, parents in self.is_a_parents.items():
            for parent in parents:
                children_by_parent[parent].add(child)
        visited: set[str] = {root_concept_id}
        stack = [root_concept_id]
        while stack:
            curr = stack.pop()
            for child in children_by_parent.get(curr, ()):
                if child not in visited:
                    visited.add(child)
                    stack.append(child)
        return visited

    def resolve_phrase_to_concepts(self, phrase: str) -> list[str]:
        clean = phrase.strip()
        if clean in self.concepts:
            return [clean]
        norm = normalize_alias(clean)
        exact_pref = [
            c.concept_id
            for c in self.concepts.values()
            if normalize_alias(c.preferred_name) == norm
        ]
        if exact_pref:
            return sorted(exact_pref)
        return sorted(
            c.concept_id
            for c in self.concepts.values()
            if any(normalize_alias(syn) == norm for syn in c.synonyms)
        )


def _merge_filters(defaults: PredicateDefaults, local: ConceptFilters | None) -> ConceptFilters:
    base = ConceptFilters(
        status=list(defaults.status) if defaults.status is not None else None,
        experiencer=list(defaults.experiencer) if defaults.experiencer is not None else None,
        date_from=defaults.date_from,
        date_to=defaults.date_to,
    )
    if local is None:
        return base
    return ConceptFilters(
        status=local.status if local.status is not None else base.status,
        experiencer=local.experiencer if local.experiencer is not None else base.experiencer,
        date_from=local.date_from if local.date_from is not None else base.date_from,
        date_to=local.date_to if local.date_to is not None else base.date_to,
    )


def _date_passes(dates: list[str], date_from: str | None, date_to: str | None) -> bool:
    if not date_from and not date_to:
        return True
    valid = [d for d in dates if d]
    if not valid:
        return False
    if date_from and all(d < date_from for d in valid):
        return False
    if date_to and all(d > date_to for d in valid):
        return False
    return True


@dataclass(frozen=True)
class CohortExecutionResult:
    graph_version: str
    resolved_predicate: dict[str, Any]
    patient_ids: tuple[str, ...]
    supporting_assertions_by_patient: dict[str, tuple[GraphAssertion, ...]]


def execute_predicate(
    graph: InMemoryEvidenceGraph,
    predicate: CohortPredicate,
) -> CohortExecutionResult:
    supporting_ids_by_patient: dict[str, set[str]] = defaultdict(set)

    def matching_assertions(node: ConceptNode) -> list[GraphAssertion]:
        filters = _merge_filters(predicate.defaults, node.filters)
        seed_ids = list(node.concept_ids or graph.resolve_phrase_to_concepts(node.phrase))
        node.concept_ids = seed_ids
        if not seed_ids:
            return []
        qualifying: set[str] = set()
        for seed in seed_ids:
            qualifying |= graph.descendants_and_self(seed)

        matched: list[GraphAssertion] = []
        for assertion in graph.assertions.values():
            if assertion.grounding_failed:
                continue
            if not (set(assertion.concept_links) & qualifying):
                continue
            if filters.status is not None and assertion.status not in filters.status:
                continue
            if filters.experiencer is not None and assertion.experiencer not in filters.experiencer:
                continue
            doc_ids = [a.document_id for a in assertion.anchors if a.document_id]
            doc_dates = [
                d
                for d in (
                    [assertion.date]
                    + [graph.documents[did].date for did in doc_ids if did in graph.documents]
                )
                if d is not None
            ]
            if not _date_passes(doc_dates, filters.date_from, filters.date_to):
                continue
            matched.append(assertion)
        return matched

    def eval_scoped_pairs(node: PredicateNode, scope: ExistsScope) -> set[ScopedPair]:
        if isinstance(node, ConceptNode):
            pairs: set[ScopedPair] = set()
            for assertion in matching_assertions(node):
                if scope == "assertion":
                    pairs.add((assertion.patient_id, assertion.assertion_id))
                else:
                    for anc in assertion.anchors:
                        if anc.document_id:
                            pairs.add((assertion.patient_id, anc.document_id))
            return pairs
        if isinstance(node, OrNode):
            out: set[ScopedPair] = set()
            for child in node.args:
                out |= eval_scoped_pairs(child, scope)
            return out
        if isinstance(node, AndNode):
            positives = [eval_scoped_pairs(c, scope) for c in node.args if not isinstance(c, NotNode)]
            negatives = [eval_scoped_pairs(c.arg, scope) for c in node.args if isinstance(c, NotNode)]
            selected = set.intersection(*positives) if positives else set()
            if negatives:
                selected -= set.union(*negatives)
            return selected
        raise TypeError(f"Unsupported node inside {scope} scope: {type(node)!r}")

    def eval_patients(node: PredicateNode) -> set[str]:
        if isinstance(node, ConceptNode):
            patients: set[str] = set()
            for assertion in matching_assertions(node):
                patients.add(assertion.patient_id)
                supporting_ids_by_patient[assertion.patient_id].add(assertion.assertion_id)
            return patients
        if isinstance(node, ExistsNode):
            pairs = eval_scoped_pairs(node.where, node.scope)
            if node.scope == "assertion":
                for pid, aid in pairs:
                    supporting_ids_by_patient[pid].add(aid)
            else:
                matched_docs = pairs
                for assertion in graph.assertions.values():
                    if any((assertion.patient_id, anc.document_id) in matched_docs for anc in assertion.anchors):
                        supporting_ids_by_patient[assertion.patient_id].add(assertion.assertion_id)
            return {pid for pid, _ in pairs}
        if isinstance(node, OrNode):
            out: set[str] = set()
            for child in node.args:
                out |= eval_patients(child)
            return out
        if isinstance(node, AndNode):
            positives = [eval_patients(c) for c in node.args if not isinstance(c, NotNode)]
            negatives = [eval_patients(c.arg) for c in node.args if isinstance(c, NotNode)]
            selected = set.intersection(*positives) if positives else set()
            if negatives:
                selected -= set.union(*negatives)
            return selected
        raise TypeError(f"Unsupported node at patient scope: {type(node)!r}")

    matched_patients = sorted(eval_patients(predicate.where))
    supporting = {
        pid: tuple(
            graph.assertions[aid]
            for aid in sorted(supporting_ids_by_patient.get(pid, set()))
            if aid in graph.assertions
        )
        for pid in matched_patients
    }

    return CohortExecutionResult(
        graph_version=graph.graph_version,
        resolved_predicate=predicate.model_dump(mode="json"),
        patient_ids=tuple(matched_patients),
        supporting_assertions_by_patient=supporting,
    )


def characterize_cohort(
    graph: InMemoryEvidenceGraph,
    cohort: CohortExecutionResult,
    *,
    numeric_attribute: str,
    valid_min: float | None = None,
    valid_max: float | None = None,
) -> dict[str, Any]:
    included_values: list[float] = []
    missing_patients: list[str] = []
    excluded_invalid_patients: list[str] = []

    for pid in cohort.patient_ids:
        raw_val = graph.patients.get(pid, {}).get(numeric_attribute)
        if raw_val is None:
            missing_patients.append(pid)
            continue
        val = float(raw_val)
        if (valid_min is not None and val < valid_min) or (valid_max is not None and val > valid_max):
            excluded_invalid_patients.append(pid)
            continue
        included_values.append(val)

    included_values.sort()
    n_inc = len(included_values)
    median = None
    if n_inc > 0:
        mid = n_inc // 2
        median = (
            included_values[mid]
            if n_inc % 2 == 1
            else (included_values[mid - 1] + included_values[mid]) / 2.0
        )

    return {
        "graph_version": cohort.graph_version,
        "selected_cohort_n": len(cohort.patient_ids),
        "included_in_analysis_n": n_inc,
        "missing_measurement_n": len(missing_patients),
        "excluded_invalid_value_n": len(excluded_invalid_patients),
        "attribute": numeric_attribute,
        "median": median,
        "min": included_values[0] if n_inc else None,
        "max": included_values[-1] if n_inc else None,
    }


def fisher_exact_2x2(a: int, b: int, c: int, d: int) -> float:
    total = a + b + c + d
    drawn = a + b
    successes = a + c
    if total <= 0 or drawn <= 0 or successes <= 0:
        return 1.0

    def pmf(k: int) -> float:
        if k < 0 or k > successes or (drawn - k) < 0 or (drawn - k) > (total - successes):
            return 0.0
        return comb(successes, k) * comb(total - successes, drawn - k) / comb(total, drawn)

    observed = pmf(a)
    low = max(0, drawn + successes - total)
    high = min(drawn, successes)
    p_val = sum(p for k in range(low, high + 1) if (p := pmf(k)) <= observed + 1e-12)
    return min(1.0, max(0.0, p_val))


def compare_cohorts(
    graph: InMemoryEvidenceGraph,
    cohort_a: CohortExecutionResult,
    cohort_b: CohortExecutionResult,
    *,
    min_patients: int = 1,
) -> dict[str, Any]:
    set_a = set(cohort_a.patient_ids)
    set_b = set(cohort_b.patient_ids)
    overlap = set_a & set_b
    only_a = set_a - set_b
    only_b = set_b - set_a
    union_n = len(set_a | set_b)

    patients_by_concept: dict[str, set[str]] = defaultdict(set)
    for assertion in graph.assertions.values():
        if assertion.grounding_failed or assertion.status != "asserted" or assertion.experiencer != "patient":
            continue
        for cid in assertion.concept_links:
            for anc in [cid, *graph.is_a_parents.get(cid, set())]:
                patients_by_concept[anc].add(assertion.patient_id)

    rows: list[dict[str, Any]] = []
    for cid, c_patients in patients_by_concept.items():
        if cid not in graph.concepts:
            continue
        a_n = len(c_patients & only_a)
        b_n = len(c_patients & only_b)
        if max(a_n, b_n) < min_patients:
            continue
        a_rate = (a_n / len(only_a)) if only_a else 0.0
        b_rate = (b_n / len(only_b)) if only_b else 0.0
        rr = round(a_rate / b_rate, 4) if b_rate > 0 else None
        p_val = fisher_exact_2x2(a_n, len(only_a) - a_n, b_n, len(only_b) - b_n)
        rows.append(
            {
                "concept_id": cid,
                "preferred_name": graph.concepts[cid].preferred_name,
                "arm_a_n": a_n,
                "arm_b_n": b_n,
                "arm_a_rate": round(a_rate, 4),
                "arm_b_rate": round(b_rate, 4),
                "risk_ratio": rr,
                "fisher_p": round(p_val, 6),
            }
        )

    rows.sort(
        key=lambda r: (
            -abs(math.log(r["risk_ratio"])) if r["risk_ratio"] and r["risk_ratio"] > 0 else 0.0,
            r["fisher_p"],
            r["concept_id"],
        )
    )
    return {
        "graph_version": graph.graph_version,
        "arm_a_size": len(set_a),
        "arm_b_size": len(set_b),
        "overlap_excluded_n": len(overlap),
        "arm_a_only_size": len(only_a),
        "arm_b_only_size": len(only_b),
        "jaccard_overlap": round(len(overlap) / union_n, 4) if union_n else 0.0,
        "concept_comparisons": rows,
    }


def inspect_supporting_passages(cohort: CohortExecutionResult) -> list[dict[str, Any]]:
    traces: list[dict[str, Any]] = []
    for pid in cohort.patient_ids:
        for assertion in cohort.supporting_assertions_by_patient.get(pid, ()):
            traces.append(
                {
                    "patient_id": pid,
                    "assertion_id": assertion.assertion_id,
                    "statement": assertion.statement,
                    "status": assertion.status,
                    "experiencer": assertion.experiencer,
                    "concept_ids": list(assertion.concept_links),
                    "passages": [
                        {
                            "document_id": anc.document_id,
                            "page": anc.page,
                            "line_start": anc.line_start,
                            "line_end": anc.line_end,
                            "snippet": anc.snippet,
                        }
                        for anc in assertion.anchors
                    ],
                }
            )
    return traces
