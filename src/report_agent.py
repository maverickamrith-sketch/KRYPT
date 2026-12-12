"""Agent 4: generate concise, evidence-linked candidate evaluation reports."""


class ReportAgent:
    name = "Report Agent"

    def run(self, ranked_candidate: dict, rank: int, job_title: str) -> dict:
        profile = ranked_candidate["profile"]
        match = ranked_candidate["match"]
        gaps = list(match["missing_required"])
        strengths = list(match["matched_required"]) + list(match["matched_preferred"])
        missing_info = list(profile.missing_fields)
        score = ranked_candidate["score"]
        recommendation = (
            "Strong match for human review" if score >= 75
            else "Potential match — review skill gaps" if score >= 50
            else "Lower match — review only if shortlist capacity allows"
        )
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
            "recommendation": recommendation,
            "human_review_required": True,
        }
        report["summary"] = (
            f"Ranked #{rank} for {job_title} with a {score:.1f}/100 fit score. "
            f"Matched {len(match['matched_required'])} of the required skills and "
            f"{len(match['matched_preferred'])} preferred skills."
        )
        return report
