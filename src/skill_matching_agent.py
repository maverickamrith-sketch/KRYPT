"""Agent 2: compare extracted candidate skills with the live job requirements."""
from .models import JobDescription, ResumeProfile
from .skills import canonicalize_skills, skill_present


class SkillMatchingAgent:
    name = "Skill Matching Agent"

    def run(self, profile: ResumeProfile, job: JobDescription) -> dict:
        required = canonicalize_skills(job.required_skills)
        preferred = canonicalize_skills(job.preferred_skills)
        candidate = canonicalize_skills(profile.skills)

        # Support skills outside the built-in vocabulary: a custom skill is only
        # credited when its whole phrase is actually present in the resume text.
        custom_requirements = [skill for skill in required + preferred if skill not in candidate]
        for skill in custom_requirements:
            if skill_present(profile.raw_text, skill):
                candidate.append(skill)

        matched_required = [skill for skill in required if skill in candidate]
        matched_preferred = [skill for skill in preferred if skill in candidate]
        relevant = set(required + preferred)
        unmatched = [skill for skill in candidate if skill not in relevant]
        precision = len(set(matched_required + matched_preferred)) / len(candidate) if candidate else 0.0
        recall = len(matched_required) / len(required) if required else 0.0
        return {
            "candidate_skills": candidate,
            "matched_required": matched_required,
            "missing_required": [skill for skill in required if skill not in candidate],
            "matched_preferred": matched_preferred,
            "unmatched_skills": unmatched,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
        }
