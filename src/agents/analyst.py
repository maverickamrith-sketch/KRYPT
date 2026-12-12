"""Agent 2 — Analyst: compare profiles with job requirements and surface relevance insights."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import re

from ..models import JobDescription, ResumeProfile
from ..skill_matching_agent import SkillMatchingAgent
from ..skills import skill_present
from ..task_board import SharedTaskBoard


EXPERIENCE_LINE_HINTS = re.compile(
    r"project|experience|internship|built|developed|created|implemented|delivered|worked|"
    r"maintained|support|operations|managed|designed|deployed|trained|analys",
    re.I,
)
ROLE_RELEVANCE_HINTS = re.compile(
    r"machine learning|\bml\b|model|predict|classif|regress|forecast|neural|deep learning|"
    r"nlp|natural language|data|algorithm|training|inference|computer vision|analytics",
    re.I,
)
NEGATED_ROLE_EVIDENCE = re.compile(
    r"\b(?:no|not|without|lack(?:s|ing)?)\s+(?:[\w-]+\s+){0,2}"
    r"(?:machine learning|ml|model|predictive? analytics|data science|analytics)\b",
    re.I,
)


class AnalystAgent:
    name = "Analyst Agent"

    def __init__(self) -> None:
        self.matcher = SkillMatchingAgent()

    def _analyse_one(self, profile: ResumeProfile, job: JobDescription) -> dict:
        match = self.matcher.run(profile, job)
        experience_lines = [
            line.strip()
            for line in profile.raw_text.splitlines()
            if line.strip() and EXPERIENCE_LINE_HINTS.search(line)
        ]
        required_and_preferred = job.required_skills + job.preferred_skills
        relevant_lines: list[str] = []
        potentially_unrelated: list[str] = []
        for line in experience_lines:
            has_skill_evidence = any(skill_present(line, skill) for skill in required_and_preferred)
            # Do not treat explicit negative statements (e.g. "no ML experience")
            # as positive evidence merely because the keyword appears in the sentence.
            has_domain_evidence = bool(ROLE_RELEVANCE_HINTS.search(line)) and not bool(
                NEGATED_ROLE_EVIDENCE.search(line)
            )
            if has_skill_evidence or has_domain_evidence:
                relevant_lines.append(line.strip())
            else:
                potentially_unrelated.append(line.strip())

        if not experience_lines:
            relevance_label = "No clear project or work-experience detail stated"
        elif relevant_lines and potentially_unrelated:
            relevance_label = "Mixed relevance — review experience details"
        elif relevant_lines:
            relevance_label = "Relevant experience evidence found"
        else:
            relevance_label = "Potentially unrelated experience — human review required"

        insights = {
            "relevance_label": relevance_label,
            "relevant_experience_snippets": relevant_lines[:5],
            "potentially_unrelated_experience": potentially_unrelated[:5],
            "required_skill_gaps": list(match["missing_required"]),
            "missing_information": list(profile.missing_fields),
            "matched_required_count": len(match["matched_required"]),
            "required_skill_count": len(job.required_skills),
        }
        return {"match": match, "experience_analysis": insights}

    def run(
        self,
        profiles: list[ResumeProfile],
        job: JobDescription,
        task_board: SharedTaskBoard | None = None,
    ) -> dict[str, dict]:
        def analyse(profile: ResumeProfile) -> tuple[str, dict]:
            return profile.candidate_id, self._analyse_one(profile, job)

        with ThreadPoolExecutor(max_workers=min(8, max(1, len(profiles)))) as pool:
            pairs = list(pool.map(analyse, profiles))
        output = dict(pairs)
        if task_board:
            for candidate_id, details in output.items():
                task_board.add_evidence(
                    candidate_id,
                    "analyst_relevance",
                    details["experience_analysis"]["relevance_label"],
                )
        return output
