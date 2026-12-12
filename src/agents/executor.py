"""Agent 3 — Executor: rank candidates and perform evaluation-report generation."""
from __future__ import annotations

from ..models import JobDescription, ResumeProfile
from ..ranking_agent import RankingAgent
from ..report_agent import ReportAgent


class ExecutorAgent:
    name = "Executor Agent"

    def __init__(self) -> None:
        self.ranker = RankingAgent()
        self.reporter = ReportAgent()

    def run(
        self,
        profiles: list[ResumeProfile],
        analysis: dict[str, dict],
        job: JobDescription,
    ) -> list[dict]:
        matches = {candidate_id: item["match"] for candidate_id, item in analysis.items()}
        ranked = self.ranker.run(profiles, matches, job)
        for index, item in enumerate(ranked, start=1):
            item["rank"] = index
            item["job_required_skills"] = list(job.required_skills)
            item["job_preferred_skills"] = list(job.preferred_skills)
            item["experience_analysis"] = analysis[item["candidate_id"]]["experience_analysis"]
            item["report"] = self.reporter.run(item, index, job.title)
            item["report"]["experience_analysis"] = item["experience_analysis"]
        return ranked

    def refresh_reports(self, ranked: list[dict], job: JobDescription) -> list[dict]:
        """Rebuild reports from current ranked outputs during orchestrator review."""
        for index, item in enumerate(ranked, start=1):
            item["rank"] = index
            item["job_required_skills"] = list(job.required_skills)
            item["job_preferred_skills"] = list(job.preferred_skills)
            item["report"] = self.reporter.run(item, index, job.title)
            item["report"]["experience_analysis"] = item.get("experience_analysis", {})
        return ranked
