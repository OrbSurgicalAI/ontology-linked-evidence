# Model Boundary Specifications

Wire formats, execution settings, and structured request/response schemas for the two language-model stages described in the Methods.

## 1. Clinical Statement Extraction

### Generation Settings
* Model: `gemini-3.5-flash-lite` (Vertex AI)
* Decoding: `temperature = 0.0`, `seed = 0`, `thinking_budget = 0` (off), `max_output_tokens = 65535` (requested `65536`, capped at `65535`); remaining parameters at provider defaults.
* Input formatting: each document is rendered independently into numbered pages (`=== PAGE n ===`) and 1-based lines (`Lk: <line>`), with checkbox glyphs normalized to `[x]` and `[ ]`.
* Continuation: documents exceeding one output budget use up to 6 turns; each turn receives the rendered document and the page/line ranges already covered, setting `c: true` when finished.

### Compact Output Format
Each turn returns JSON `{"a": [...], "c": <bool>}`. Entries in `"a"` expand to `ExtractedAssertion` (`src/ontology_linked_evidence/schemas.py`):

| Key | Field | Description |
| :--- | :--- | :--- |
| `s` | `statement` | Extracted clinical statement |
| `ct` | `concept_terms` | Clinical head, procedure, target, side (`left`/`right`/`bilateral`), site, or analyte+result phrase |
| `k` | `kind` | `"i"` (`intervention`) or `"o"` (`observation`) |
| `st` | `status` | `"a"` (`asserted`), `"n"` (`negated`), `"p"` (`hypothetical`), or `"h"` (`historical`) |
| `ex` | `experiencer` | `"p"` (`patient`), `"f"` (`family`), or `null` |
| `v` | `value` | Numeric value, score, or grade (`float` or `null`) |
| `vt` | `value_text` | Verbatim qualitative result or `{number} {unit}` string (`str` or `null`) |
| `ts`, `te` | `time_start`, `time_end` | ISO-8601 date or timestamp (`str` or `null`) |
| `an` | `anchors` | Supporting snippet(s) resolved to `(document_id, page, line_start, line_end)` |

Statements are checked by `ground_assertions()` (`src/ontology_linked_evidence/grounding.py`). Statements with no verified anchors are marked `grounding_failed = True` and excluded from default cohort queries.

## 2. Contextual Concept Selection and Query Phrase Resolution

### Pre-selection and Candidate Lists
Each `raw_term` is normalized (`normalize_for_linking`) and checked against exact NCIt `26.07d` synonyms (`select_lexicon_concept` in `src/ontology_linked_evidence/lexicon.py`):

1. Unique exact synonym matches that pass both the short-word check (single words up to 6 letters must appear in the preferred name) and the statement-support check (words added by the preferred name must appear in the statement or sibling terms) link directly without a model call.
2. Deferred terms with one or more exact synonym matches supply those exact-synonym concepts as candidates.
3. Terms without an exact synonym match use combined search (`build_arms` in `src/ontology_linked_evidence/retrieval.py`): BM25 (`floor = 45.0`, `depth = 15`) and BioLORD-2023 768-dimensional vector search over NCIt preferred names (`depth = 15`), combined via equally weighted reciprocal rank fusion with offset 10:
   $$\text{score}(c) = \sum_{m \in \{\text{BM25}, \text{BioLORD}\}} \mathbb{I}[c \in L_m] \cdot \frac{1}{10 + \text{rank}_m(c)}$$
   Deduplicated rankings are capped at 25 candidates.

### Model Request and Abstention
* Model: `Jev 1.13.0` (`jev-1.13.0`, TypeSafe System One), minimum confidence `0.55`.
* Request payload (`build_selection_request_payload` in `schemas.py`): `statement`, optional `surrounding_chart_context` (±4 lines around the grounded anchor, up to 2,500 characters, redacted with Presidio before egress), and `terms` containing `raw_term`, `snippet`, `sibling_terms`, candidate metadata `(concept_id, preferred_name, semantic_types, definition[:400])`, plus a `"none"` option.
* Outcomes selecting `"none"` or scoring below `0.55` leave the occurrence unlinked.
