from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class JobDescription:
    title: str
    required_skills: list[str]
    preferred_skills: list[str] = field(default_factory=list)
    min_experience: float = 0.0
    education_keywords: list[str] = field(default_factory=list)
    responsibilities: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JobDescription":
        return cls(
            title=str(data.get("title", "Untitled role")),
            required_skills=list(data.get("required_skills", [])),
            preferred_skills=list(data.get("preferred_skills", [])),
            min_experience=float(data.get("min_experience", 0) or 0),
            education_keywords=list(data.get("education_keywords", [])),
            responsibilities=list(data.get("responsibilities", [])),
        )


@dataclass
class ResumeProfile:
    candidate_id: str
    filename: str
    name: str | None
    email: str | None
    phone: str | None
    location: str | None
    years_experience: float | None
    education: str | None
    skills: list[str]
    certifications: list[str]
    raw_text: str
    missing_fields: list[str] = field(default_factory=list)
    evidence: dict[str, list[str]] = field(default_factory=dict)
    skill_evidence: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
