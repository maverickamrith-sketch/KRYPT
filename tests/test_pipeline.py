import json
from pathlib import Path

from src.evaluation import evaluate_results, ndcg
from src.extraction_agent import extract_profile
from src.models import JobDescription
from src.orchestrator import run_pipeline
from src.skills import extract_skills

ROOT = Path(__file__).parents[1]


def load_demo():
    resumes = json.loads((ROOT / "data/sample_resumes.json").read_text(encoding="utf-8"))
    job = JobDescription.from_dict(json.loads((ROOT / "data/sample_job_description.json").read_text(encoding="utf-8")))
    return resumes, job


def test_skill_aliases_are_canonicalized():
    found = extract_skills("Used sklearn, ML, python3 and natural language processing.")
    assert "Scikit-learn" in found
    assert "Machine Learning" in found
    assert "Python" in found
    assert "NLP" in found


def test_extraction_flags_missing_information():
    profile = extract_profile("Dev Patel\nLocation: Ahmedabad\nExperience: 2 years\nEducation: B.Sc. in Data Science\nSkills: Python, SQL")
    assert "email" in profile.missing_fields
    assert "phone" in profile.missing_fields
    assert profile.name == "Dev Patel"
    assert profile.years_experience == 2.0


def test_dataset_contains_between_ten_and_twenty_resumes():
    resumes, _ = load_demo()
    assert 10 <= len(resumes) <= 20


def test_pipeline_produces_ranked_reports_and_reranks_when_requirements_change():
    resumes, job = load_demo()
    baseline = run_pipeline(resumes, job)
    assert len(baseline) == 15
    assert baseline[0]["report"]["rank"] == 1
    assert all("score" in item and "missing_required" in item["match"] for item in baseline)

    changed_job = JobDescription(
        title="Java Systems Engineer",
        required_skills=["Java", "C++"],
        preferred_skills=[],
        min_experience=0,
        education_keywords=[],
    )
    reranked = run_pipeline(resumes, changed_job)
    assert reranked[0]["candidate_id"] == "C010"
    assert [x["candidate_id"] for x in baseline] != [x["candidate_id"] for x in reranked]


def test_known_missing_fields_are_detected():
    resumes, job = load_demo()
    results = run_pipeline(resumes, job)
    by_id = {item["candidate_id"]: item["profile"].missing_fields for item in results}
    assert "email" in by_id["C004"]
    assert "phone" in by_id["C004"]
    assert "experience" in by_id["C009"]
    assert "education" in by_id["C013"]


def test_metrics_are_bounded():
    assert 0 <= ndcg(["A", "B"], {"A": 3, "B": 1}) <= 1
    resumes, job = load_demo()
    results = run_pipeline(resumes, job)
    ground_truth = json.loads((ROOT / "data/ground_truth.json").read_text(encoding="utf-8"))
    metrics = evaluate_results(results, ground_truth)
    assert metrics["candidate_count"] == 15
    assert 0 <= metrics["mean_skill_precision"] <= 1
    assert 0 <= metrics["mean_skill_recall"] <= 1


def test_negated_skill_mentions_are_not_counted():
    text = "Skills: Java, SQL\nProject notes: no ML project evidence listed; technical ML skills not listed."
    found = extract_skills(text)
    assert "Java" in found
    assert "SQL" in found
    assert "Machine Learning" not in found


def test_custom_job_skill_can_be_matched_without_alias_dictionary_entry():
    from src.skill_matching_agent import SkillMatchingAgent
    from src.models import ResumeProfile

    profile = ResumeProfile(
        candidate_id="CUSTOM-1", filename="custom.txt", name="A Candidate", email=None,
        phone=None, location=None, years_experience=2, education=None,
        skills=["Python"], certifications=[], raw_text="Skills: Python, Kubernetes",
    )
    job = JobDescription(title="Platform Engineer", required_skills=["Kubernetes", "Python"])
    match = SkillMatchingAgent().run(profile, job)
    assert match["matched_required"] == ["Kubernetes", "Python"]
    assert match["recall"] == 1.0


def test_optional_scoring_dimensions_do_not_penalize_candidates():
    from src.ranking_agent import RankingAgent
    from src.models import ResumeProfile

    profile = ResumeProfile(
        candidate_id="NEUTRAL-1", filename="candidate.txt", name="Candidate", email=None,
        phone=None, location=None, years_experience=None, education=None,
        skills=["Python"], certifications=[], raw_text="Python",
    )
    job = JobDescription(title="Python role", required_skills=["Python"])
    match = {"matched_required": ["Python"], "missing_required": [], "matched_preferred": [], "recall": 1.0}
    result = RankingAgent().run([profile], {profile.candidate_id: match}, job)[0]
    assert result["components"]["preferred_skills"] == 100.0
    assert result["components"]["experience"] == 100.0
    assert result["components"]["education"] == 100.0
    assert result["score"] == 100.0


def test_extraction_evidence_and_synthetic_skill_reference_are_consistent():
    resumes, job = load_demo()
    results = run_pipeline(resumes, job)
    ground_truth = json.loads((ROOT / "data/ground_truth.json").read_text(encoding="utf-8"))
    metrics = evaluate_results(results, ground_truth)
    assert metrics["extraction_skill_precision"] == 1.0
    assert metrics["extraction_skill_recall"] == 1.0
    assert metrics["report_consistency"] == 1.0
    assert results[0]["report"]["evidence"]["skills"]


def test_custom_java_role_still_reranks_java_candidate_first():
    resumes, _ = load_demo()
    job = JobDescription(title="Java Systems Engineer", required_skills=["Java", "C++"])
    results = run_pipeline(resumes, job)
    assert results[0]["candidate_id"] == "C010"

def test_screenshot_architecture_runs_and_task_board_records_each_stage():
    from src.orchestrator import ResumeScreeningOrchestrator

    resumes, job = load_demo()
    orchestrator = ResumeScreeningOrchestrator()
    results = orchestrator.run(resumes, job)
    snapshot = orchestrator.last_run["task_board"]
    statuses = {task["agent"]: task["status"] for task in snapshot["tasks"]}

    assert len(results) == 15
    assert statuses["Orchestrator Agent"] == "completed"
    assert statuses["Researcher Agent"] == "completed"
    assert statuses["Analyst Agent"] == "completed"
    assert statuses["Executor Agent"] == "completed"
    assert statuses["Validator Agent"] == "completed"
    assert statuses["Orchestrator Review"] == "completed"
    assert len(snapshot["evidence"]) > 0
    assert len(snapshot["history"]) >= 10
    assert orchestrator.last_run["status"] in {"verified", "verified_with_warnings"}


def test_four_agents_surface_irrelevant_experience_without_silently_hiding_it():
    from src.orchestrator import ResumeScreeningOrchestrator

    resumes, job = load_demo()
    results = ResumeScreeningOrchestrator().run(resumes, job)
    by_id = {item["candidate_id"]: item for item in results}

    assert by_id["C012"]["experience_analysis"]["potentially_unrelated_experience"]
    assert by_id["C010"]["experience_analysis"]["potentially_unrelated_experience"]
    assert by_id["C012"]["report"]["experience_analysis"]["relevance_label"]


def test_validator_flags_a_tampered_report():
    from src.orchestrator import ResumeScreeningOrchestrator
    from src.agents.validator import ValidatorAgent

    resumes, job = load_demo()
    results = ResumeScreeningOrchestrator().run(resumes, job)
    results[0]["report"]["overall_score"] = -1
    audit = ValidatorAgent().validate(results, job)
    assert audit["status"] == "needs_review"
    assert any(issue["type"] == "report_consistency" for issue in audit["issues"])
