"""Validation metrics and statistical estimators for extraction, linking, and cohorts."""
from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any, Literal, Mapping, Sequence


def wilson_ci(successes: int, total: int, *, confidence: float = 0.95) -> tuple[float, float] | None:
    if total <= 0:
        return None
    if not (0 <= successes <= total):
        raise ValueError(f"Invalid binomial counts: {successes}/{total}")
    z = NormalDist().inv_cdf(1.0 - (1.0 - confidence) / 2.0)
    z2 = z * z
    p = successes / total
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half_width = (z / denom) * math.sqrt((p * (1.0 - p) / total) + (z2 / (4.0 * total * total)))
    return max(0.0, center - half_width), min(1.0, center + half_width)


def patient_cluster_bootstrap_ci(
    patient_statement_counts: Sequence[tuple[int, int]],
    *,
    n_boot: int = 10_000,
    seed: int = 20261126,
    confidence: float = 0.95,
) -> dict[str, float | int | None]:
    """Resample patients with replacement, keeping each patient's documents together."""
    clusters = [(int(acc), int(tot)) for acc, tot in patient_statement_counts if int(tot) > 0]
    if not clusters:
        return {"precision": None, "ci_lower": None, "ci_upper": None, "n_patients": 0}
    total_acc = sum(acc for acc, _ in clusters)
    total_n = sum(tot for _, tot in clusters)
    point = total_acc / total_n

    rng = random.Random(seed)
    k = len(clusters)
    draws: list[float] = []
    for _ in range(n_boot):
        sampled = [clusters[rng.randrange(k)] for _ in range(k)]
        s_acc = sum(acc for acc, _ in sampled)
        s_tot = sum(tot for _, tot in sampled)
        if s_tot > 0:
            draws.append(s_acc / s_tot)
    draws.sort()
    alpha = (1.0 - confidence) / 2.0
    lo_idx = int(alpha * (len(draws) - 1))
    hi_idx = int((1.0 - alpha) * (len(draws) - 1))
    return {
        "precision": point,
        "ci_lower": draws[lo_idx],
        "ci_upper": draws[hi_idx],
        "n_patients": k,
        "accepted": total_acc,
        "assessed": total_n,
    }


def score_extraction_categories(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out_rows: list[dict[str, Any]] = []
    tot_acc = tot_rej = tot_match = tot_miss = 0
    for row in rows:
        acc = int(row["accepted"])
        rej = int(row["rejected"])
        matched = int(row["reference_matched"])
        missed = int(row["reference_missed"])
        tot_acc += acc
        tot_rej += rej
        tot_match += matched
        tot_miss += missed
        prec = acc / (acc + rej) if (acc + rej) > 0 else None
        rec = matched / (matched + missed) if (matched + missed) > 0 else None
        out_rows.append(
            {
                "category": str(row["category"]),
                "precision_pct": round(prec * 100.0, 1) if prec is not None else None,
                "accepted": acc,
                "rejected": rej,
                "recall_pct": round(rec * 100.0, 1) if rec is not None else None,
                "reference_matched": matched,
                "reference_missed": missed,
            }
        )
    overall_prec = tot_acc / (tot_acc + tot_rej) if (tot_acc + tot_rej) > 0 else None
    overall_rec = tot_match / (tot_match + tot_miss) if (tot_match + tot_miss) > 0 else None
    return {
        "by_category": out_rows,
        "total": {
            "precision_pct": round(overall_prec * 100.0, 1) if overall_prec is not None else None,
            "accepted": tot_acc,
            "rejected": tot_rej,
            "assessed": tot_acc + tot_rej,
            "recall_pct": round(overall_rec * 100.0, 1) if overall_rec is not None else None,
            "reference_matched": tot_match,
            "reference_missed": tot_miss,
            "reference_total": tot_match + tot_miss,
        },
    }


@dataclass(frozen=True)
class DeidentifiedLinkingCase:
    case_id: str
    patient_idx: str
    designated_unlinked: bool
    acceptable_concept_ids: tuple[str, ...]
    retrieved_candidate_ids: tuple[str, ...]


def classify_linking_case(
    case: DeidentifiedLinkingCase,
    predicted_concept_id: str | None,
) -> str:
    if case.designated_unlinked:
        return "correctly_left_unlinked" if predicted_concept_id is None else "link_where_none_indicated"
    acceptable = set(case.acceptable_concept_ids)
    if predicted_concept_id is None:
        if any(cid in acceptable for cid in case.retrieved_candidate_ids):
            return "missed_link_false_abstention"
        return "missed_link_no_candidate"
    if predicted_concept_id in acceptable:
        return "correct_link"
    return "wrong_concept_assigned"


def score_linking_outcomes_from_counts(
    *,
    correct_link: int,
    wrong_concept_assigned: int,
    link_where_none_indicated: int,
    correctly_left_unlinked: int,
    missed_link: int,
) -> dict[str, Any]:
    total_occurrences = (
        correct_link
        + wrong_concept_assigned
        + link_where_none_indicated
        + correctly_left_unlinked
        + missed_link
    )
    links_made = correct_link + wrong_concept_assigned + link_where_none_indicated
    acceptable_ref_n = correct_link + wrong_concept_assigned + missed_link
    unlinked_ref_n = link_where_none_indicated + correctly_left_unlinked

    precision = (correct_link / links_made) if links_made > 0 else None
    recall = (correct_link / acceptable_ref_n) if acceptable_ref_n > 0 else None
    accuracy = (
        (correct_link + correctly_left_unlinked) / total_occurrences
        if total_occurrences > 0
        else None
    )
    false_link_rate = (
        link_where_none_indicated / unlinked_ref_n if unlinked_ref_n > 0 else None
    )
    return {
        "total_occurrences": total_occurrences,
        "links_made": links_made,
        "linking_precision_pct": round(precision * 100.0, 1) if precision is not None else None,
        "correct_link_recall_pct": round(recall * 100.0, 1) if recall is not None else None,
        "term_occurrence_accuracy_pct": round(accuracy * 100.0, 1) if accuracy is not None else None,
        "false_link_rate_pct": round(false_link_rate * 100.0, 1) if false_link_rate is not None else None,
        "correct_link": correct_link,
        "wrong_concept_assigned": wrong_concept_assigned,
        "link_where_none_indicated": link_where_none_indicated,
        "correctly_left_unlinked": correctly_left_unlinked,
        "missed_link": missed_link,
    }


def score_linking_cases(
    cases: Sequence[DeidentifiedLinkingCase],
    predictions: Mapping[str, str | None],
) -> dict[str, Any]:
    counts: dict[str, int] = defaultdict(int)
    for case in cases:
        outcome = classify_linking_case(case, predictions.get(case.case_id))
        counts[outcome] += 1
    missed_fa = counts["missed_link_false_abstention"]
    missed_nc = counts["missed_link_no_candidate"]
    summary = score_linking_outcomes_from_counts(
        correct_link=counts["correct_link"],
        wrong_concept_assigned=counts["wrong_concept_assigned"],
        link_where_none_indicated=counts["link_where_none_indicated"],
        correctly_left_unlinked=counts["correctly_left_unlinked"],
        missed_link=missed_fa + missed_nc,
    )
    summary["missed_link_false_abstention"] = missed_fa
    summary["missed_link_no_candidate"] = missed_nc
    return summary


def pairwise_decision_agreement(runs: Sequence[Mapping[str, str | None]]) -> float | None:
    if len(runs) < 2:
        return None
    common_ids = set.intersection(*(set(r.keys()) for r in runs))
    if not common_ids:
        return None
    agreements: list[float] = []
    for i, left in enumerate(runs):
        for right in runs[i + 1 :]:
            same = sum(1 for cid in common_ids if left[cid] == right[cid])
            agreements.append(same / len(common_ids))
    return sum(agreements) / len(agreements)


def mcnemar_exact(b_only: int, c_only: int) -> float | None:
    n_disc = b_only + c_only
    if n_disc <= 0:
        return None
    extreme = max(b_only, c_only)
    tail = sum(math.comb(n_disc, k) for k in range(extreme, n_disc + 1))
    return min(1.0, 2.0 * (tail / (2**n_disc)))


def score_cohort_counts(
    *,
    tp: int,
    known_returned: int,
    total_returned: int,
    reference_positive: int,
) -> dict[str, Any]:
    fp = known_returned - tp
    fn = reference_positive - tp
    prec = (tp / known_returned) if known_returned > 0 else None
    rec = (tp / reference_positive) if reference_positive > 0 else None
    cov = (known_returned / total_returned) if total_returned > 0 else None
    prec_ci = wilson_ci(tp, known_returned)
    rec_ci = wilson_ci(tp, reference_positive)

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "known_returned": known_returned,
        "total_returned": total_returned,
        "reference_positive": reference_positive,
        "coverage": round(cov, 4) if cov is not None else None,
        "precision_pct": round(prec * 100.0, 1) if prec is not None else None,
        "precision_ci_pct": (
            (round(prec_ci[0] * 100.0, 1), round(prec_ci[1] * 100.0, 1))
            if prec_ci is not None
            else None
        ),
        "recall_pct": round(rec * 100.0, 1) if rec is not None else None,
        "recall_ci_pct": (
            (round(rec_ci[0] * 100.0, 1), round(rec_ci[1] * 100.0, 1))
            if rec_ci is not None
            else None
        ),
    }


def score_cohort_ternary_labels(
    reference_labels: Mapping[str, Literal["positive", "negative", "unknown"]],
    returned_patient_ids: set[str],
) -> dict[str, Any]:
    ref_pos = {pid for pid, lbl in reference_labels.items() if lbl == "positive"}
    known_ids = {pid for pid, lbl in reference_labels.items() if lbl in ("positive", "negative")}
    returned_known = returned_patient_ids & known_ids
    tp = len(returned_patient_ids & ref_pos)
    return score_cohort_counts(
        tp=tp,
        known_returned=len(returned_known),
        total_returned=len(returned_patient_ids),
        reference_positive=len(ref_pos),
    )


def summarize_query_table(query_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    scored: list[dict[str, Any]] = []
    raw_precs: list[float] = []
    raw_recs: list[float] = []
    for row in query_rows:
        tp = int(row["tp"])
        known_ret = int(row["known_returned"])
        total_ret = int(row["total_returned"])
        ref_pos = int(row["reference_positive"])
        if known_ret > 0:
            raw_precs.append(tp / known_ret)
        if ref_pos > 0:
            raw_recs.append(tp / ref_pos)
        res = score_cohort_counts(
            tp=tp,
            known_returned=known_ret,
            total_returned=total_ret,
            reference_positive=ref_pos,
        )
        res["query"] = str(row["query"])
        scored.append(res)

    mean_prec = (sum(raw_precs) / len(raw_precs)) if raw_precs else None
    mean_rec = (sum(raw_recs) / len(raw_recs)) if raw_recs else None
    return {
        "n_queries": len(scored),
        "queries": scored,
        "mean_precision_pct": round(mean_prec * 100.0, 1) if mean_prec is not None else None,
        "mean_recall_pct": round(mean_rec * 100.0, 1) if mean_rec is not None else None,
    }
