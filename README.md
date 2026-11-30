# Ontology-linked Evidence for Precision Medicine

Reference implementation accompanying:

> Marshal W. Kalynchuk, Nigam Lad, Rahul Singh, Sanju Lama, and Garnette R. Sutherland. *Ontology-linked Evidence for Precision Medicine*. Project neuroArm, University of Calgary, and OrbSurgical Ltd.

## Contents

* `src/ontology_linked_evidence/normalize.py`, `grounding.py`: text normalization and source-location, numeric-value, and checkbox-polarity verification for extracted clinical statements.
* `src/ontology_linked_evidence/lexicon.py`, `retrieval.py`, `schemas.py`: exact-synonym lookup with short-word ($\le 6$ letters) and statement-support checks, BM25 + BioLORD-2023 reciprocal rank fusion (`floor = 45`, `depth = 15`, `offset = 10`, `cap = 25`), and the `ConceptSelector` interface.
* `src/ontology_linked_evidence/predicate.py`, `cohort_engine.py`: `CohortPredicate` abstract syntax tree (`concept`, `and`, `or`, restricted `not`, `exists`), query evaluation across `patient`, `document`, and `assertion` scopes with transitive NCIt `IS_A` subsumption, cohort characterization, cohort comparison, and source-passage lookup.
* `src/ontology_linked_evidence/evaluation.py`, `benchmarks/queries_42_ast.yaml`: statistical estimators (patient-cluster bootstrap, Wilson score intervals, exact McNemar test, multi-run agreement), validation scorers, and the 42 benchmark query predicates.
* `docs/SUPPLEMENTARY_ALGORITHMS.md`: wire formats and request/response schemas at the statement-extraction and concept-selection model boundaries.

Production ingestion services, deployment infrastructure, web interfaces, and production prompt configurations are proprietary to OrbSurgical Ltd. and are not included here. Source clinical records from Foothills Medical Centre (`HREBA.CC 25-0219`) contain protected health information and are not distributed.

## Requirements and Setup

Requires Python 3.11+ on Linux, macOS, or Windows, with `pydantic >= 2.6` and `PyYAML >= 6.0`

```bash
python -m venv .venv
source .venv/bin/activate      # Windows Git Bash: source .venv/Scripts/activate
pip install -e .
```

## Demo

Runs offline on a synthetic neuro-oncology dataset (statement verification, lexicon + RRF linking, and patient-record vs. statement scope on the left-sided craniotomy example from Fig. 1b):

```bash
python examples/run_synthetic_demo.py
```

## License

Available under the Non-Commercial Academic Research License in [`LICENSE`](LICENSE). Commercial use requires prior written permission from OrbSurgical Ltd.
