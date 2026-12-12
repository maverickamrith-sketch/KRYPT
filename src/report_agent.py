"""Generate candidate reports with a source-linked Evidence Passport."""
from ..skills import canonicalize_skills, skill_present


class ReportAgent:
    name = "Report Agent"

    @staticmethod
    def _evidence_for(profile, skill: str) -> list[str]:
        evidence = list(profile.skill_evidence.get(skill, []))
        if not evidence:
            evidence = [
                line for line in profile.raw_text.splitlines()
                if line.strip() and skill_present(line, skill)
            ][:3]
        return [snippet for snippet in evidence if snippet and snippet in profile.raw_text][:3]

    def run(self, ranked_candidate: dict, rank: int, job_title: str) -> dict:
        profile = ranked_candidate["profile"]
        match = ranked_candidate["match"]
        experience_analysis = ranked_candidate.get("experience_analysis", {})
        gaps = list(match["missing_required"])
        missing_info = list(profile.missing_fields)
        score = ranked_candidate["score"]
        recommendation = (
            "Strong match for human review" if score >= 75
            else "Potential match — review skill gaps" if score >= 50
            else "Lower match — review only if shortlist capacity allows"
        )

        matched_lookup = {
            canonicalize_skills([skill])[0].casefold(): "Verified match"
            for skill in (match["matched_required"] + match["matched_preferred"])
        }
        requirements = []
        for category, skills in [
            ("Required", ranked_candidate.get("job_required_skills", [])),
            ("Preferred", ranked_candidate.get("job_preferred_skills", [])),
        ]:
            for skill in skills:
                snippets = self._evidence_for(profile, skill)
                canonical_skill = canonicalize_skills([skill])[0].casefold()
                is_match = canonical_skill in matched_lookup
                requirements.append({
                    "skill": skill,
                    "category": category,
                    "status": "Verified match" if is_match and snippets else (
                        "Evidence found — review match" if snippets else "Not evidenced in resume"
                    ),
                    "evidence": snippets,
                    "verified": bool(snippets and is_match),
                })

        extracted_skill_evidence = [
            {
                "skill": skill,
                "status": "Source evidence found" if self._evidence_for(profile, skill) else "Evidence needs review",
                "evidence": self._evidence_for(profile, skill),
            }
            for skill in profile.skills
        ]

        report = {
            "candidate_id": profile.candidate_id,
            "candidate_name": profile.name or "Name not provided",
            "job_title": job_title,
            "rank": rank,
            "overall_score": score,
            "score_breakdown": ranked_candidate["components"],
            "experience_years": profile.years_experience,
            "education": profile.education,
            "extracted_skills": profile.skills,
            "matched_required_skills": match["matched_required"],
            "matched_preferred_skills": match["matched_preferred"],
            "missing_required_skills": gaps,
            "other_extracted_skills": match["unmatched_skills"],
            "skill_precision": match["precision"],
            "skill_recall": match["recall"],
            "missing_information": missing_info,
            "evidence": profile.evidence,
            "evidence_passport": requirements,
            "extracted_skill_evidence": extracted_skill_evidence,
            "transferable_skill_insights": experience_analysis.get("transferable_skill_insights", []),
            "recommendation": recommendation,
            "human_review_required": True,
        }
        report["summary"] = (
            f"Ranked #{rank} for {job_title} with a {score:.1f}/100 fit score. "
            f"Matched {len(match['matched_required'])} of the required skills and "
            f"{len(match['matched_preferred'])} preferred skills."
        )
        return report
