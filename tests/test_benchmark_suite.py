import json
from pathlib import Path

from src.agents.analyst import AnalystAgent
from src.agents.executor import ExecutorAgent
from src.evaluation import evaluate_results
from src.extraction_agent import ExtractionAgent
from src.models import JobDescription
from src.skills import extract_skills

ROOT = Path(__file__).parents[1]


def load_resumes():
    return json.loads((ROOT / "data/sample_resumes.json").read_text(encoding="utf-8"))


def load_baseline_job():
    return JobDescription.from_dict(
        json.loads((ROOT / "data/sample_job_description.json").read_text(encoding="utf-8"))
    )


def rank_for_job(resumes, job):
    profiles = ExtractionAgent().run(resumes)
    analysis = AnalystAgent().run(profiles, job)
    return ExecutorAgent().run(profiles, analysis, job)


def test_fifteen_resume_coverage_matrix_maps_every_demo_resume():
    resumes = load_resumes()
    coverage = json.loads((ROOT / "data/resume_test_coverage.json").read_text(encoding="utf-8"))
    resume_ids = {item["candidate_id"] for item in resumes}
    covered_ids = {item["candidate_id"] for item in coverage["candidate_cases"]}

    assert len(resumes) == 15
    assert covered_ids == resume_ids
    assert all(case["focus"] for case in coverage["candidate_cases"])


def test_alias_rich_resume_is_canonicalized_without_losing_evidence():
    profiles = ExtractionAgent().run(load_resumes())
    rohan = next(profile for profile in profiles if profile.candidate_id == "C002")

    assert {"Python", "Machine Learning", "NLP", "Statistics", "Scikit-learn", "Git", "AWS"} <= set(rohan.skills)
    assert rohan.skill_evidence["Scikit-learn"]
    assert any("sklearn" in line.casefold() for line in rohan.skill_evidence["Scikit-learn"])


def test_negative_ml_mentions_in_demo_resumes_are_not_positive_skill_matches():
    profiles = ExtractionAgent().run(load_resumes())
    by_id = {profile.candidate_id: profile for profile in profiles}

    for candidate_id in ["C006", "C010", "C012", "C015"]:
        assert "Machine Learning" not in by_id[candidate_id].skills


def test_baseline_match_accuracy_uses_all_candidate_required_skill_pairs():
    resumes = load_resumes()
    job = load_baseline_job()
    ranked = rank_for_job(resumes, job)
    truth = json.loads((ROOT / "data/ground_truth.json").read_text(encoding="utf-8"))
    metrics = evaluate_results(ranked, truth)

    assert metrics["candidate_count"] == 15
    assert metrics["match_confusion"]["total_pairs"] == 75
    if metrics["match_confusion"]["true_positive"] != 55:
        expected_by_id = truth["expected_skills_by_id"]
        required = set(truth["match_benchmark"]["required_skills"])
        actual_by_id = {item["candidate_id"]: set(item["match"]["matched_required"]) for item in ranked}
        misses = {cid: sorted((set(skills) & required) - actual_by_id.get(cid, set())) for cid, skills in expected_by_id.items() if (set(skills) & required) - actual_by_id.get(cid, set())}
        extras = {cid: sorted(actual_by_id.get(cid, set()) - (set(skills) & required)) for cid, skills in expected_by_id.items() if actual_by_id.get(cid, set()) - (set(skills) & required)}
        assert False, f"match confusion={metrics['match_confusion']}; missing={misses}; extra={extras}"
    assert metrics["match_confusion"]["true_positive"] == 55
    assert metrics["match_confusion"]["false_positive"] == 0
    assert metrics["match_confusion"]["false_negative"] == 0
    assert metrics["match_confusion"]["true_negative"] == 20
    assert metrics["match_accuracy"] == 1.0
    assert metrics["match_precision"] == 1.0
    assert metrics["match_recall"] == 1.0
    assert metrics["match_f1"] == 1.0


def test_sample_benchmark_supports_multiple_roles_and_expected_reranking():
    resumes = load_resumes()
    benchmark = json.loads((ROOT / "data/benchmark_job_descriptions.json").read_text(encoding="utf-8"))

    for scenario in benchmark["scenarios"]:
        job = JobDescription.from_dict(scenario)
        ranked = rank_for_job(resumes, job)
        assert ranked[0]["candidate_id"] == scenario["expected_top_candidate"], (
            scenario["scenario_id"],
            [(item["candidate_id"], item["score"]) for item in ranked[:5]],
        )


def test_alias_boundaries_and_negation_are_checked_separately():
    skills = extract_skills("Frontend: HTML and CSS. I have no Python or ML experience. SQL is used in reports.")
    assert "HTML" in skills
    assert "CSS" in skills
    assert "SQL" in skills
    assert "Python" not in skills
    assert "Machine Learning" not in skills
