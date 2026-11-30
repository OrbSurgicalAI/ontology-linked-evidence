"""Synthetic neuro-oncology walkthrough of grounding, concept linking, and scoped cohort queries."""
from __future__ import annotations

from pathlib import Path

import yaml

from ontology_linked_evidence.cohort_engine import (
    GraphAssertion,
    GraphConcept,
    GraphDocument,
    InMemoryEvidenceGraph,
    SourcePassageAnchor,
    characterize_cohort,
    compare_cohorts,
    execute_predicate,
    inspect_supporting_passages,
)
from ontology_linked_evidence.grounding import ground_assertions
from ontology_linked_evidence.normalize import normalize_for_linking, parse_rendered_text, render_pages
from ontology_linked_evidence.predicate import parse_cohort_predicate
from ontology_linked_evidence.retrieval import OperatingPoint, build_arms, resolve_mentions_reference
from ontology_linked_evidence.schemas import (
    DocumentAnchors,
    ExtractAnchor,
    ExtractedAssertion,
    ModelSelectionResult,
    TermMention,
    VocabCandidate,
)


class DemoContextualSelector:
    def select_batch(
        self, items: list[tuple[TermMention, list[VocabCandidate]]]
    ) -> list[ModelSelectionResult]:
        results: list[ModelSelectionResult] = []
        for mention, candidates in items:
            ctx = f"{mention.statement} {mention.surrounding_context}".lower()
            if mention.raw_term.lower() == "bw" and "blood work" in ctx:
                results.append(ModelSelectionResult(selected_concept_id=None, confidence=0.91))
                continue
            ids = {c.concept_id for c in candidates}
            if "C129255" in ids:
                results.append(ModelSelectionResult(selected_concept_id="C129255", confidence=0.94))
            else:
                results.append(ModelSelectionResult(selected_concept_id=None, confidence=0.40))
        return results


def demo_grounding() -> None:
    print("Stage 1: Source-location and value verification")
    rendered_op_note = render_pages(
        [
            (
                1,
                [
                    "PREOPERATIVE DIAGNOSIS: Right temporal mass.",
                    "PROCEDURE PERFORMED: Right frontotemporal craniotomy for tumor resection.",
                    "ESTIMATED BLOOD LOSS: 150 ml.",
                ],
            )
        ]
    )
    doc_pages = {"DOC-SYNTH-OP1": parse_rendered_text(rendered_op_note)}

    valid_statement = ExtractedAssertion(
        statement="Right frontotemporal craniotomy performed.",
        concept_terms=("craniotomy", "right", "frontotemporal"),
        kind="intervention",
        status="asserted",
        experiencer="patient",
        value=None,
        value_text=None,
        time_start="2026-03-10",
        time_end=None,
        document_anchors=(
            DocumentAnchors(
                document_id="DOC-SYNTH-OP1",
                anchors=(
                    ExtractAnchor(
                        document_id="DOC-SYNTH-OP1",
                        page=1,
                        line_start=2,
                        line_end=2,
                        snippet="PROCEDURE PERFORMED: Right frontotemporal craniotomy for tumor resection.",
                    ),
                ),
            ),
        ),
    )

    unverified_value_statement = ExtractedAssertion(
        statement="Estimated blood loss was 450 ml.",
        concept_terms=("blood loss",),
        kind="observation",
        status="asserted",
        experiencer="patient",
        value=450.0,
        value_text="450 ml",
        time_start="2026-03-10",
        time_end=None,
        document_anchors=(
            DocumentAnchors(
                document_id="DOC-SYNTH-OP1",
                anchors=(
                    ExtractAnchor(
                        document_id="DOC-SYNTH-OP1",
                        page=1,
                        line_start=3,
                        line_end=3,
                        snippet="ESTIMATED BLOOD LOSS: 150 ml.",
                    ),
                ),
            ),
        ),
    )

    result = ground_assertions([valid_statement, unverified_value_statement], doc_pages)
    for item in result.assertions:
        label = "excluded (grounding_failed)" if item.grounding_failed else "verified"
        print(f"  [{label}] {item.statement}")
    print()


def demo_linking() -> None:
    print("Stage 2: Synonym acceptance checks, RRF candidate retrieval, and selection")
    point = OperatingPoint()
    arms = build_arms(
        lexical_scored=[("C131003", 62.5), ("C43431", 48.0), ("C99999", 31.0)],
        semantic_ids=["C129255", "C131003"],
        point=point,
    )
    print(f"  Operating point: {point.key()}")
    print(f"  RRF shortlist:   {arms['rrf']}")

    mentions = [
        TermMention(
            mention_id="M1",
            assertion_id="A1",
            patient_id="SYNTH-P1",
            document_ids=("D1",),
            occurrence_index=0,
            raw_term="craniotomy",
            normalized_term=normalize_for_linking("craniotomy"),
            sibling_terms=("left",),
            statement="Left parietal craniotomy performed.",
            snippet="Left parietal craniotomy",
        ),
        TermMention(
            mention_id="M2",
            assertion_id="A2",
            patient_id="SYNTH-P1",
            document_ids=("D2",),
            occurrence_index=0,
            raw_term="BW",
            normalized_term=normalize_for_linking("BW"),
            sibling_terms=(),
            statement="Routine morning BW scheduled.",
            snippet="Routine morning BW",
            surrounding_context="L4: Plan: Routine morning blood work (BW) scheduled for 06:00.",
        ),
        TermMention(
            mention_id="M3",
            assertion_id="A3",
            patient_id="SYNTH-P1",
            document_ids=("D3",),
            occurrence_index=0,
            raw_term="IDH-wildtype",
            normalized_term=normalize_for_linking("IDH-wildtype"),
            sibling_terms=("glioblastoma",),
            statement="Integrated diagnosis: Glioblastoma, IDH-wildtype.",
            snippet="Glioblastoma, IDH-wildtype",
        ),
    ]

    exact_aliases = {
        "craniotomy": [VocabCandidate(concept_id="C40445", preferred_name="Craniotomy")],
        "bw": [VocabCandidate(concept_id="C25208", preferred_name="Body Weight")],
    }
    combined_by_norm = {
        normalize_for_linking("IDH-wildtype"): [
            VocabCandidate(concept_id="C129255", preferred_name="IDH Gene Wild Type"),
            VocabCandidate(concept_id="C131003", preferred_name="IDH1 Gene Mutation"),
        ]
    }

    outcomes = resolve_mentions_reference(
        mentions,
        exact_aliases_by_key=exact_aliases,
        combined_candidates_by_norm=combined_by_norm,
        selector=DemoContextualSelector(),
    )
    for out in outcomes:
        summary = (
            f"{out.resolved.concept_id} ({out.resolved.preferred_name}) [{out.link_method}]"
            if out.resolved
            else f"unlinked ({out.reason})"
        )
        print(f"  {out.mention.raw_term!r:<16} -> {summary}")
    print()


def demo_scoped_cohorts() -> None:
    print("Stage 3: Scoped cohort selection and analysis (Fig. 1b)")
    graph = InMemoryEvidenceGraph(graph_version="synth-2026.11")

    graph.add_concept(GraphConcept("C3059", "Glioma", synonyms=("glioma",)))
    graph.add_concept(GraphConcept("C3058", "Glioblastoma", synonyms=("gbm",)), parents=["C3059"])
    graph.add_concept(GraphConcept("C3230", "Meningioma", synonyms=("meningioma",)))
    graph.add_concept(GraphConcept("C129255", "IDH Gene Wild Type", synonyms=("idh wildtype",)))
    graph.add_concept(GraphConcept("C40445", "Craniotomy", synonyms=("craniotomy",)))
    graph.add_concept(GraphConcept("C25229", "Left", synonyms=("left",)))
    graph.add_concept(GraphConcept("C25228", "Right", synonyms=("right",)))
    graph.add_concept(GraphConcept("C50794", "Weakness", synonyms=("weakness",)))

    graph.add_patient("SYNTH-P1", age_years=61)
    graph.add_patient("SYNTH-P2", age_years=54)
    graph.add_patient("SYNTH-P3", age_years=None)
    graph.add_patient("SYNTH-P4", age_years=67)

    for pid, did in [("SYNTH-P1", "D-P1"), ("SYNTH-P2", "D-P2"), ("SYNTH-P3", "D-P3"), ("SYNTH-P4", "D-P4")]:
        graph.add_document(GraphDocument(did, pid, "Operative/Pathology", date="2026-04-01"))

    graph.add_assertion(
        GraphAssertion(
            assertion_id="A-P1-1",
            patient_id="SYNTH-P1",
            statement="Right frontotemporal craniotomy performed.",
            concept_links=("C40445", "C25228"),
            anchors=(SourcePassageAnchor("D-P1", 1, 4, 4, "Performed right frontotemporal craniotomy."),),
        )
    )
    graph.add_assertion(
        GraphAssertion(
            assertion_id="A-P1-2",
            patient_id="SYNTH-P1",
            statement="Presented with left-sided weakness.",
            concept_links=("C50794", "C25229"),
            anchors=(SourcePassageAnchor("D-P1", 1, 2, 2, "Patient presented with left-sided weakness."),),
        )
    )
    graph.add_assertion(
        GraphAssertion(
            assertion_id="A-P1-3",
            patient_id="SYNTH-P1",
            statement="Pathology confirmed glioblastoma, IDH-wildtype.",
            concept_links=("C3058", "C129255"),
            anchors=(SourcePassageAnchor("D-P1", 2, 1, 1, "Diagnosis: Glioblastoma, IDH-wildtype."),),
        )
    )

    for pid, doc_id in [("SYNTH-P2", "D-P2"), ("SYNTH-P3", "D-P3")]:
        graph.add_assertion(
            GraphAssertion(
                assertion_id=f"A-{pid}-1",
                patient_id=pid,
                statement="Left parietal craniotomy for tumor resection.",
                concept_links=("C40445", "C25229"),
                anchors=(SourcePassageAnchor(doc_id, 1, 3, 3, "Left parietal craniotomy performed."),),
            )
        )
        graph.add_assertion(
            GraphAssertion(
                assertion_id=f"A-{pid}-2",
                patient_id=pid,
                statement="Glioblastoma, IDH-wildtype.",
                concept_links=("C3058", "C129255"),
                anchors=(SourcePassageAnchor(doc_id, 2, 1, 1, "Glioblastoma, IDH-wildtype."),),
            )
        )

    graph.add_assertion(
        GraphAssertion(
            assertion_id="A-P4-1",
            patient_id="SYNTH-P4",
            statement="WHO Grade 1 meningioma.",
            concept_links=("C3230",),
            anchors=(SourcePassageAnchor("D-P4", 1, 1, 1, "Diagnosis: WHO Grade 1 meningioma."),),
        )
    )

    patient_scope_query = parse_cohort_predicate(
        {"where": {"type": "and", "args": [{"type": "concept", "phrase": "craniotomy"}, {"type": "concept", "phrase": "left"}]}}
    )
    statement_scope_query = parse_cohort_predicate(
        {
            "where": {
                "type": "exists",
                "scope": "assertion",
                "where": {"type": "and", "args": [{"type": "concept", "phrase": "craniotomy"}, {"type": "concept", "phrase": "left"}]},
            }
        }
    )

    patient_scoped = execute_predicate(graph, patient_scope_query)
    statement_scoped = execute_predicate(graph, statement_scope_query)

    print(f"  Patient-record scope (craniotomy AND left): {list(patient_scoped.patient_ids)}")
    print(f"  Statement scope exists(assertion, ...):     {list(statement_scoped.patient_ids)}")

    glioma_cohort = execute_predicate(graph, parse_cohort_predicate({"where": {"type": "concept", "phrase": "glioma"}}))
    age_summary = characterize_cohort(graph, glioma_cohort, numeric_attribute="age_years")
    print(
        f"  Glioma cohort (via IS_A): selected={age_summary['selected_cohort_n']}, "
        f"with_age={age_summary['included_in_analysis_n']}, "
        f"missing_age={age_summary['missing_measurement_n']}, median_age={age_summary['median']}"
    )

    meningioma_cohort = execute_predicate(graph, parse_cohort_predicate({"where": {"type": "concept", "phrase": "meningioma"}}))
    comparison = compare_cohorts(graph, glioma_cohort, meningioma_cohort)
    print(
        f"  Comparison (glioma vs. meningioma): arm_a={comparison['arm_a_only_size']}, "
        f"arm_b={comparison['arm_b_only_size']}, overlap={comparison['overlap_excluded_n']}"
    )

    traces = inspect_supporting_passages(statement_scoped)
    print(f"  First supporting passage: {traces[0]['patient_id']} -> {traces[0]['passages'][0]}")

    benchmark_path = Path(__file__).resolve().parents[1] / "benchmarks" / "queries_42_ast.yaml"
    benchmark_spec = yaml.safe_load(benchmark_path.read_text(encoding="utf-8"))
    parsed_count = sum(
        len([parse_cohort_predicate(item["predicate"]) for item in rows])
        for rows in benchmark_spec.values()
    )
    print(f"  Parsed {parsed_count} benchmark CohortPredicate definitions from {benchmark_path.name}")


def main() -> int:
    demo_grounding()
    demo_linking()
    demo_scoped_cohorts()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
