"""Coordinates specialist agents and supports re-ranking after job changes."""
from .extraction_agent import ExtractionAgent
from .skill_matching_agent import SkillMatchingAgent
from .ranking_agent import RankingAgent
from .report_agent import ReportAgent
from .models import JobDescription


class ResumeScreeningOrchestrator:
    def __init__(self):
        self.extraction_agent = ExtractionAgent()
        self.skill_agent = SkillMatchingAgent()
        self.ranking_agent = RankingAgent()
        self.report_agent = ReportAgent()

    def run(self, resume_docs: list[dict], job: JobDescription) -> list[dict]:
        profiles = self.extraction_agent.run(resume_docs)
        matches = {profile.candidate_id: self.skill_agent.run(profile, job) for profile in profiles}
        ranked = self.ranking_agent.run(profiles, matches, job)
        for index, item in enumerate(ranked, start=1):
            item["report"] = self.report_agent.run(item, index, job.title)
        return ranked


def run_pipeline(resume_docs: list[dict], job: JobDescription) -> list[dict]:
    """Convenience function used by the UI and tests."""
    return ResumeScreeningOrchestrator().run(resume_docs, job)
