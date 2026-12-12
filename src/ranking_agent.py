"""Agent 3: transparent weighted ranking. Scores support, not replace, hiring review."""
from .models import JobDescription, ResumeProfile

DEFAULT_WEIGHTS = {
    "required_skills": 0.65,
    "preferred_skills": 0.15,
    "experience": 0.10,
    "education": 0.10,
}


class RankingAgent:
    name = "Ranking Agent"

    def run(self, profiles: list[ResumeProfile], matches: dict[str, dict], job: JobDescription) -> list[dict]:
        required = job.required_skills
        preferred = job.preferred_skills
        results = []
        for profile in profiles:
            match = matches[profile.candidate_id]
            required_coverage = len(match["matched_required"]) / len(required) if required else 1.0
            preferred_coverage = len(match["matched_preferred"]) / len(preferred) if preferred else 1.0
            if job.min_experience <= 0:
                experience_fit = 1.0
            elif profile.years_experience is None:
                experience_fit = 0.0
            else:
                experience_fit = min(profile.years_experience / job.min_experience, 1.0)
            if not job.education_keywords:
                education_fit = 1.0
            elif not profile.education:
                education_fit = 0.0
            else:
                education_fit = float(
                    any(term.casefold() in profile.education.casefold() for term in job.education_keywords)
                )
            components = {
                "required_skills": required_coverage,
                "preferred_skills": preferred_coverage,
                "experience": experience_fit,
                "education": education_fit,
            }
            score = sum(components[key] * DEFAULT_WEIGHTS[key] for key in DEFAULT_WEIGHTS) * 100
            results.append({
                "candidate_id": profile.candidate_id,
                "profile": profile,
                "match": match,
                "score": round(score, 2),
                "components": {key: round(value * 100, 1) for key, value in components.items()},
            })
        return sorted(results, key=lambda item: (
            -item["score"],
            -item["match"]["recall"],
            -(item["profile"].years_experience or 0),
            (item["profile"].name or "").casefold(),
        ))
