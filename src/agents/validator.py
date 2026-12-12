"""Agent 4 — Validator: check source support, matching integrity and report consistency."""
from __future__ import annotations

import re

from ..models import JobDescription, ResumeProfile
from ..skills import canonicalize_skills, extract_skills, skill_present


class ValidatorAgent:
    name = "Validator Agent"

    def validate(self, ranked: list[dict], job: JobDescription) -> dict:
        issues: list[dict[str, str]] = []
        checks = {
            "candidate_count": 0,
            "source_supported_fields": 0,
            "skill_mentions_supported": 0,
            "missing_information_consistent": 0,
            "match_consistent": 0,
            "rank_score_report_consistent": 0,
            "experience_evidence_supported": 0,
        }

        for expected_rank, item in enumerate(ranked, start=1):
            profile: ResumeProfile = item["profile"]
            match = item["match"]
            report = item["report"]
            cid = item["candidate_id"]
            raw = profile.raw_text or ""
            checks["candidate_count"] += 1

            unsupported_skills = [skill for skill in profile.skills if not skill_present(raw, skill)]
            if unsupported_skills:
                issues.append({"candidate_id": cid, "agent": self.name,
                               "issue": "Unsupported extracted skills: " + ", ".join(unsupported_skills),
                               "type": "source_evidence"})
            else:
                checks["skill_mentions_supported"] += 1

            field_support = {
                "name": (profile.name is None or profile.name.casefold() in raw.casefold()),
                "email": (profile.email is None or profile.email.casefold() in raw.casefold()),
                "phone": (profile.phone is None or profile.phone in raw),
                "location": (profile.location is None or profile.location.casefold() in raw.casefold()),
                "experience": (
                    profile.years_experience is None
                    or bool(re.search(rf"(?<!\d){re.escape(str(profile.years_experience).removesuffix('.0'))}\s*\+?\s*(?:years?|yrs?)", raw, re.I))
                ),
                "education": (profile.education is None or profile.education.casefold() in raw.casefold()),
            }
            if not all(field_support.values()):
                failed = [field for field, valid in field_support.items() if not valid]
                issues.append({"candidate_id": cid, "agent": self.name,
                               "issue": "Source support check failed for: " + ", ".join(failed),
                               "type": "source_evidence"})
            else:
                checks["source_supported_fields"] += 1

            missing_expected = []
            for field_name, value in [
                ("name", profile.name), ("email", profile.email), ("phone", profile.phone),
                ("location", profile.location), ("experience", profile.years_experience),
                ("education", profile.education), ("skills", profile.skills),
            ]:
                if not value:
                    missing_expected.append(field_name)
            if set(missing_expected) == set(profile.missing_fields):
                checks["missing_information_consistent"] += 1
            else:
                issues.append({"candidate_id": cid, "agent": self.name,
                               "issue": "Missing-information flags do not match empty extracted fields",
                               "type": "missing_information"})

            required = canonicalize_skills(job.required_skills)
            preferred = canonicalize_skills(job.preferred_skills)
            detected = set(canonicalize_skills(extract_skills(raw)))
            expected_required = [skill for skill in required if skill in detected or skill_present(raw, skill)]
            expected_preferred = [skill for skill in preferred if skill in detected or skill_present(raw, skill)]
            if set(expected_required) == set(match["matched_required"]) and set(expected_preferred) == set(match["matched_preferred"]):
                checks["match_consistent"] += 1
            else:
                issues.append({"candidate_id": cid, "agent": self.name,
                               "issue": "Skill matching output differs from source-text verification",
                               "type": "matching"})


            # Gemini Analyst evidence must be verbatim from the original resume.
            experience_analysis = item.get("experience_analysis", {})
            experience_quotes = (
                experience_analysis.get("relevant_experience_snippets", [])
                + experience_analysis.get("potentially_unrelated_experience", [])
            )
            unsupported_quotes = [quote for quote in experience_quotes if quote not in raw]
            if unsupported_quotes:
                issues.append({
                    "candidate_id": cid,
                    "agent": self.name,
                    "issue": "Analyst returned experience evidence not found verbatim in the resume",
                    "type": "analyst_evidence",
                })
            else:
                checks["experience_evidence_supported"] += 1

            consistent = (
                0 <= item["score"] <= 100
                and item.get("rank") == expected_rank
                and report.get("candidate_id") == cid
                and report.get("rank") == expected_rank
                and report.get("overall_score") == item["score"]
                and report.get("matched_required_skills") == match["matched_required"]
                and report.get("missing_required_skills") == match["missing_required"]
                and report.get("human_review_required") is True
            )
            if consistent:
                checks["rank_score_report_consistent"] += 1
            else:
                issues.append({"candidate_id": cid, "agent": self.name,
                               "issue": "Rank, score or report consistency check failed",
                               "type": "report_consistency"})

        return {
            "status": "passed" if not issues else "needs_review",
            "verified_candidates": checks["rank_score_report_consistent"],
            "candidate_count": len(ranked),
            "checks": checks,
            "issues": issues,
        }
