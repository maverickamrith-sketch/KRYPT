"""Agent 1: extract text and structured fields from resumes."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import re

from .models import ResumeProfile
from .skills import extract_skills, skill_present

EMAIL_RE = re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.I)
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,5}\)?[\s.-]?)?\d{3,5}[\s.-]?\d{4,6}")
EXPERIENCE_PATTERNS = [
    re.compile(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)(?:\s+of)?\s+(?:professional\s+)?experience", re.I),
    re.compile(r"(?:experience|exp)\s*[:\-]\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)", re.I),
    re.compile(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+(?:in|of)\s+(?:the\s+)?(?:industry|IT|software|data)", re.I),
]
EDUCATION_TERMS = ["b.tech", "b.e.", "bachelor", "bsc", "b.sc", "m.tech", "m.e.", "master", "m.sc", "msc", "phd", "diploma", "computer science", "information technology", "artificial intelligence", "data science"]


def extract_text_from_bytes(data: bytes, filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ValueError("PDF support is unavailable. Install dependencies from requirements.txt.") from exc
        reader = PdfReader(BytesIO(data))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    elif suffix == ".docx":
        try:
            from docx import Document
        except ImportError as exc:
            raise ValueError("DOCX support is unavailable. Install dependencies from requirements.txt.") from exc
        document = Document(BytesIO(data))
        text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    elif suffix in {".txt", ".md", ".text"}:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("latin-1", errors="replace")
    else:
        raise ValueError(f"Unsupported file type: {suffix or 'unknown'}. Upload PDF, DOCX or TXT.")
    if not text.strip():
        raise ValueError(f"No readable text found in {filename}. Scanned PDFs need OCR before upload.")
    return text


def _clean_lines(text: str) -> list[str]:
    return [re.sub(r"\s+", " ", line).strip(" •\t") for line in text.splitlines() if line.strip()]


def _field_value(text: str, labels: str) -> str | None:
    match = re.search(rf"(?:{labels})\s*[:\-]\s*([^\n|]+)", text, re.I)
    return match.group(1).strip() if match else None


def extract_profile(text: str, filename: str = "resume.txt", candidate_id: str | None = None) -> ResumeProfile:
    lines = _clean_lines(text)
    email_match = EMAIL_RE.search(text)
    phone_match = PHONE_RE.search(text)
    email = email_match.group(0) if email_match else None
    phone = phone_match.group(0).strip() if phone_match else None

    name = _field_value(text, "name")
    if not name:
        ignored_headers = re.compile(r"resume|curriculum vitae|profile|summary|objective|contact|experience|education|skills", re.I)
        for line in lines[:6]:
            if (
                not EMAIL_RE.search(line)
                and not PHONE_RE.search(line)
                and ":" not in line
                and 1 < len(line.split()) <= 5
                and not re.search(r"\d", line)
                and not ignored_headers.search(line)
            ):
                name = line.strip("-:| ")
                break

    location = _field_value(text, "location|city|address")
    years: float | None = None
    for pattern in EXPERIENCE_PATTERNS:
        match = pattern.search(text)
        if match:
            years = float(match.group(1))
            break

    education_lines = [line for line in lines if any(term in line.casefold() for term in EDUCATION_TERMS)]
    education = _field_value(text, "education|qualification|degree") or (education_lines[0] if education_lines else None)
    certifications = [line for line in lines if re.search(r"certification|certified|certificate", line, re.I)]
    skills = extract_skills(text)
    source_lines = [line for line in text.splitlines() if line.strip()]
    skill_evidence = {
        skill: [line for line in source_lines if skill_present(line, skill)][:3]
        for skill in skills
    }

    missing: list[str] = []
    for field_name, value in [
        ("name", name), ("email", email), ("phone", phone), ("location", location),
        ("experience", years), ("education", education), ("skills", skills),
    ]:
        if not value:
            missing.append(field_name)

    def evidence_for(value: str | None, fallback: list[str] | None = None) -> list[str]:
        if not value:
            return []
        matching = [line for line in lines if value.casefold() in line.casefold()]
        return matching[:3] or (fallback or [])[:3]

    experience_lines = [line for line in lines if any(pattern.search(line) for pattern in EXPERIENCE_PATTERNS)]
    skill_lines = [line for line in lines if re.search(r"^\s*(?:technical\s+)?skills?\s*[:\-]", line, re.I)]
    if not skill_lines:
        skill_lines = [line for line in lines if extract_skills(line)]
    evidence = {
        "name": evidence_for(name),
        "email": evidence_for(email),
        "phone": evidence_for(phone),
        "location": evidence_for(location),
        "experience": experience_lines[:3],
        "education": evidence_for(education, education_lines),
        "skills": skill_lines[:5],
    }

    candidate_id = candidate_id or Path(filename).stem.upper().replace(" ", "_")
    return ResumeProfile(
        candidate_id=candidate_id,
        filename=filename,
        name=name,
        email=email,
        phone=phone,
        location=location,
        years_experience=years,
        education=education,
        skills=skills,
        certifications=certifications,
        raw_text=text,
        missing_fields=missing,
        evidence=evidence,
        skill_evidence=skill_evidence,
    )


class ExtractionAgent:
    name = "Extraction Agent"

    def run(self, resume_docs: list[dict]) -> list[ResumeProfile]:
        profiles = []
        for index, doc in enumerate(resume_docs, start=1):
            profiles.append(extract_profile(
                text=doc["raw_text"],
                filename=doc.get("filename", f"resume_{index}.txt"),
                candidate_id=doc.get("candidate_id") or f"CAND-{index:03d}",
            ))
        return profiles
