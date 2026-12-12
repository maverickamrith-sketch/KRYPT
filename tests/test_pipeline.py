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


def test_gemini_service_uses_json_schema_and_tracks_success():
    from types import SimpleNamespace
    from src.gemini_client import GeminiService

    class FakeModels:
        def generate_content(self, **kwargs):
            assert kwargs["model"] == "gemini-3.8-flash"
            assert kwargs["config"]["response_mime_type"] == "application/json"
            assert kwargs["config"]["response_json_schema"]["type"] == "OBJECT"
            return SimpleNamespace(parsed={"ok": True})

    fake_client = SimpleNamespace(models=FakeModels())
    service = GeminiService(api_key="test-key", client=fake_client)
    result = service.generate_json("test_stage", "test prompt", {"type": "OBJECT"})
    assert result == {"ok": True}
    assert service.status()["requests_succeeded"] == 1
    assert service.status()["stage_status"]["test_stage"] == "success"


def test_researcher_accepts_only_gemini_extraction_with_verbatim_evidence():
    from src.agents.researcher import ResearcherAgent

    class FakeGemini:
        enabled = True

        def generate_json(self, stage, prompt, schema, max_output_tokens=4096):
            assert stage == "researcher_extraction"
            return {
                "candidates": [{
                    "candidate_id": "LLM-1",
                    "name": "", "name_evidence": "",
                    "email": "", "email_evidence": "",
                    "phone": "", "phone_evidence": "",
                    "location": "", "location_evidence": "",
                    "years_experience": -1, "experience_evidence": "",
                    "education": "", "education_evidence": "",
                    "skills": [
                        {"name": "Kubernetes", "evidence": "Tools: Kubernetes, Python"},
                        {"name": "UnicornDB", "evidence": "Tools: Kubernetes, Python"}
                    ],
                    "certifications": []
                }]
            }

    raw = "Riya Shah\nEmail: riya@example.com\nTools: Kubernetes, Python"
    profiles = ResearcherAgent(FakeGemini()).run([{
        "candidate_id": "LLM-1", "filename": "riya.txt", "raw_text": raw
    }])
    profile = profiles[0]
    assert "Kubernetes" in profile.skills
    assert "UnicornDB" not in profile.skills
    assert "email" not in profile.missing_fields
    assert profile.evidence["skills"] == ["Tools: Kubernetes, Python"]


def test_analyst_uses_gemini_only_with_exact_resume_quotes():
    from src.agents.analyst import AnalystAgent
    from src.extraction_agent import extract_profile

    class FakeGemini:
        enabled = True

        def generate_json(self, stage, prompt, schema, max_output_tokens=4096):
            assert stage == "analyst_contextual_fit"
            return {
                "candidates": [{
                    "candidate_id": "C012",
                    "relevance": "unrelated",
                    "relevant_experience_snippets": ["This sentence is not in the resume."],
                    "potentially_unrelated_experience": [
                        "Retail sales operations, territory management and marketing reporting; no ML engineering experience listed."
                    ],
                    "rationale": "The cited experience describes sales and marketing operations."
                }]
            }

    resumes, job = load_demo()
    raw = next(item["raw_text"] for item in resumes if item["candidate_id"] == "C012")
    profile = extract_profile(raw, "c012.txt", "C012")
    output = AnalystAgent(FakeGemini()).run([profile], job)
    insight = output["C012"]["experience_analysis"]
    assert insight["analysis_method"] == "gemini_with_source_verified_quotes"
    assert insight["relevant_experience_snippets"] == []
    assert insight["potentially_unrelated_experience"] == [
        "Retail sales operations, territory management and marketing reporting; no ML engineering experience listed."
    ]
    assert insight["relevance_label"].startswith("Potentially unrelated")


def test_evidence_passport_contains_only_exact_resume_quotes():
    from src.orchestrator import ResumeScreeningOrchestrator

    resumes, job = load_demo()
    orchestrator = ResumeScreeningOrchestrator()
    results = orchestrator.run(resumes, job)
    by_id = {item["candidate_id"]: item for item in results}

    asha = by_id["C001"]["report"]["evidence_passport"]
    python_entry = next(row for row in asha if row["skill"] == "Python")
    assert python_entry["status"] == "Verified match"
    assert python_entry["verified"] is True
    assert python_entry["evidence"]
    assert all(quote in by_id["C001"]["profile"].raw_text for quote in python_entry["evidence"])

    kiran = by_id["C015"]["report"]["evidence_passport"]
    ml_entry = next(row for row in kiran if row["skill"] == "Machine Learning")
    assert ml_entry["status"] == "Not evidenced in resume"
    assert ml_entry["verified"] is False
    assert orchestrator.last_run["validation"]["checks"]["skill_evidence_passport_supported"] == 15


def test_transferable_skill_suggestion_requires_exact_source_and_does_not_change_match():
    from src.agents.analyst import AnalystAgent
    from src.extraction_agent import extract_profile

    class FakeGemini:
        enabled = True

        def generate_json(self, stage, prompt, schema, max_output_tokens=4096):
            assert stage == "analyst_contextual_fit"
            return {
                "candidates": [{
                    "candidate_id": "C012",
                    "relevance": "unrelated",
                    "relevant_experience_snippets": [],
                    "potentially_unrelated_experience": [
                        "Retail sales operations, territory management and marketing reporting; no ML engineering experience listed."
                    ],
                    "rationale": "The work is primarily sales and marketing operations.",
                    "transferable_skill_insights": [
                        {
                            "target_skill": "Machine Learning",
                            "related_skill": "Power BI",
                            "evidence": "Skills: Excel, Power BI, Data Visualization, Communication, Project Management",
                            "explanation": "Dashboarding and analytical reporting may provide adjacent experience for interpreting model outputs."
                        },
                        {
                            "target_skill": "Machine Learning",
                            "related_skill": "UnlistedSkill",
                            "evidence": "This quote is invented.",
                            "explanation": "Unsupported suggestion."
                        }
                    ]
                }]
            }

    resumes, job = load_demo()
    raw = next(item["raw_text"] for item in resumes if item["candidate_id"] == "C012")
    profile = extract_profile(raw, "c012.txt", "C012")
    result = AnalystAgent(FakeGemini()).run([profile], job)["C012"]
    suggestions = result["experience_analysis"]["transferable_skill_insights"]

    assert len(suggestions) == 1
    assert suggestions[0]["target_skill"] == "Machine Learning"
    assert suggestions[0]["related_skill"] == "Power BI"
    assert suggestions[0]["evidence"] in raw
    assert suggestions[0]["affects_ranking"] is False
    assert "Machine Learning" in result["match"]["missing_required"]


def test_what_if_comparison_reports_rank_movement_and_score_delta():
    from src.what_if import compare_rankings

    current = [
        {"candidate_id": "A", "rank": 1, "score": 90},
        {"candidate_id": "B", "rank": 2, "score": 80},
        {"candidate_id": "C", "rank": 3, "score": 50},
    ]
    scenario = [
        {"candidate_id": "C", "rank": 1, "score": 95},
        {"candidate_id": "B", "rank": 2, "score": 82},
        {"candidate_id": "A", "rank": 3, "score": 40},
    ]
    comparison = {row["candidate_id"]: row for row in compare_rankings(current, scenario)}

    assert comparison["C"]["movement_label"] == "Moved up 2"
    assert comparison["A"]["movement_label"] == "Moved down 2"
    assert comparison["B"]["movement_label"] == "No rank change"
    assert comparison["A"]["score_delta"] == -50
