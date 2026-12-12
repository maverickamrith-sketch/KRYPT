"""Reproducible ranking, skill and missing-field benchmark metrics."""
import math


def _dcg(relevances: list[float]) -> float:
    return sum((2 ** relevance - 1) / math.log2(index + 2) for index, relevance in enumerate(relevances))


def ndcg(predicted_ids: list[str], relevance_by_id: dict[str, float], k: int | None = None) -> float:
    k = k or len(predicted_ids)
    predicted = [float(relevance_by_id.get(cid, 0)) for cid in predicted_ids[:k]]
    ideal = sorted((float(value) for value in relevance_by_id.values()), reverse=True)[:k]
    ideal_dcg = _dcg(ideal)
    return round(_dcg(predicted) / ideal_dcg, 4) if ideal_dcg else 0.0


def _precision_recall(tp: int, fp: int, fn: int) -> tuple[float, float]:
    precision = tp / (tp + fp) if tp + fp else (1.0 if not fn else 0.0)
    recall = tp / (tp + fn) if tp + fn else 1.0
    return precision, recall


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def evaluate_results(results: list[dict], ground_truth: dict) -> dict:
    job_precisions = [item["match"]["precision"] for item in results]
    job_recalls = [item["match"]["recall"] for item in results]
    avg_job_precision = sum(job_precisions) / len(job_precisions) if job_precisions else 0.0
    avg_job_recall = sum(job_recalls) / len(job_recalls) if job_recalls else 0.0

    expected_skills = ground_truth.get("expected_skills_by_id", {})
    skill_tp = skill_fp = skill_fn = 0
    for item in results:
        cid = item["candidate_id"]
        if cid not in expected_skills:
            continue
        actual = set(item["profile"].skills)
        expected = set(expected_skills[cid])
        skill_tp += len(actual & expected)
        skill_fp += len(actual - expected)
        skill_fn += len(expected - actual)
    extraction_precision, extraction_recall = _precision_recall(skill_tp, skill_fp, skill_fn)

    # Pairwise required-skill classification against synthetic, human-authored labels.
    match_spec = ground_truth.get("match_benchmark", {})
    benchmark_required = list(match_spec.get("required_skills", []))
    match_tp = match_fp = match_fn = match_tn = 0
    for item in results:
        cid = item["candidate_id"]
        if cid not in expected_skills:
            continue
        expected_matches = set(expected_skills[cid]) & set(benchmark_required)
        actual_matches = set(item.get("match", {}).get("matched_required", []))
        for skill in benchmark_required:
            expected_positive = skill in expected_matches
            actual_positive = skill in actual_matches
            if expected_positive and actual_positive:
                match_tp += 1
            elif not expected_positive and actual_positive:
                match_fp += 1
            elif expected_positive and not actual_positive:
                match_fn += 1
            else:
                match_tn += 1
    match_precision, match_recall = _precision_recall(match_tp, match_fp, match_fn)
    match_total = match_tp + match_fp + match_fn + match_tn
    match_accuracy = (match_tp + match_tn) / match_total if match_total else None

    relevance = ground_truth.get("relevance_by_id", {})
    ranked_ids = [item["candidate_id"] for item in results]
    ranking_ndcg = ndcg(ranked_ids, relevance) if relevance else None

    expected_missing = ground_truth.get("expected_missing_fields", {})
    missing_tp = missing_fp = missing_fn = 0
    for item in results:
        cid = item["candidate_id"]
        actual = set(item["profile"].missing_fields)
        expected = set(expected_missing.get(cid, []))
        missing_tp += len(actual & expected)
        missing_fp += len(actual - expected)
        missing_fn += len(expected - actual)
    missing_precision, missing_recall = _precision_recall(missing_tp, missing_fp, missing_fn)

    report_checks = 0
    for item in results:
        report = item.get("report", {})
        profile = item["profile"]
        match = item["match"]
        valid = (
            report.get("candidate_id") == item["candidate_id"]
            and report.get("overall_score") == item["score"]
            and report.get("extracted_skills") == profile.skills
            and report.get("matched_required_skills") == match["matched_required"]
            and report.get("missing_required_skills") == match["missing_required"]
            and report.get("human_review_required") is True
        )
        report_checks += int(valid)
    report_consistency = report_checks / len(results) if results else 0.0

    return {
        "candidate_count": len(results),
        "mean_skill_precision": round(avg_job_precision, 4),
        "mean_skill_recall": round(avg_job_recall, 4),
        "extraction_skill_precision": round(extraction_precision, 4),
        "extraction_skill_recall": round(extraction_recall, 4),
        "match_accuracy": round(match_accuracy, 4) if match_accuracy is not None else None,
        "match_precision": round(match_precision, 4),
        "match_recall": round(match_recall, 4),
        "match_f1": round(_f1(match_precision, match_recall), 4),
        "match_confusion": {
            "true_positive": match_tp,
            "false_positive": match_fp,
            "false_negative": match_fn,
            "true_negative": match_tn,
            "total_pairs": match_total,
        },
        "ranking_ndcg": ranking_ndcg,
        "missing_field_precision": round(missing_precision, 4),
        "missing_field_recall": round(missing_recall, 4),
        "report_consistency": round(report_consistency, 4),
        "reference_label": ground_truth.get("label", "Reference dataset"),
        "match_benchmark_label": match_spec.get("warning", "No match benchmark disclaimer supplied."),
    }

def evaluate_single_resume_match(
    predicted_required_skills: list[str],
    expected_present_skills: list[str],
    required_skills: list[str],
) -> dict:
    """Evaluate one resume against human-labelled skills for the active job.

    Accuracy is only meaningful when expected_present_skills contains an
    independently reviewed ground-truth label set for the uploaded resume.
    """
    from .skills import canonicalize_skills

    required = canonicalize_skills(required_skills)
    predicted = set(canonicalize_skills(predicted_required_skills)) & set(required)
    expected = set(canonicalize_skills(expected_present_skills)) & set(required)

    tp = fp = fn = tn = 0
    rows = []
    for skill in required:
        expected_yes = skill in expected
        predicted_yes = skill in predicted
        if expected_yes and predicted_yes:
            tp += 1
            status = "Correct match"
        elif not expected_yes and predicted_yes:
            fp += 1
            status = "False positive"
        elif expected_yes and not predicted_yes:
            fn += 1
            status = "False negative"
        else:
            tn += 1
            status = "Correct non-match"
        rows.append({
            "skill": skill,
            "expected_present": expected_yes,
            "model_matched": predicted_yes,
            "result": status,
        })

    precision, recall = _precision_recall(tp, fp, fn)
    total = tp + fp + fn + tn
    accuracy = (tp + tn) / total if total else None
    return {
        "accuracy": round(accuracy, 4) if accuracy is not None else None,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(_f1(precision, recall), 4),
        "confusion": {
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "true_negative": tn,
            "total_pairs": total,
        },
        "rows": rows,
        "labelled_required_skills": sorted(expected),
    }

