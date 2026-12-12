"""Canonical skill vocabulary, alias-aware extraction and literal custom-skill matching."""
from __future__ import annotations

import re

SKILL_ALIASES: dict[str, list[str]] = {
    "Python": ["python", "python3"],
    "Machine Learning": ["machine learning", "machine-learning", "ml"],
    "SQL": ["sql", "structured query language"],
    "Statistics": ["statistics", "statistical analysis", "probability"],
    "Scikit-learn": ["scikit-learn", "scikit learn", "sklearn"],
    "TensorFlow": ["tensorflow", "tf"],
    "PyTorch": ["pytorch", "torch"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy", "np"],
    "Deep Learning": ["deep learning", "neural networks"],
    "NLP": ["nlp", "natural language processing"],
    "Computer Vision": ["computer vision", "opencv", "image processing"],
    "Docker": ["docker", "containerization"],
    "AWS": ["aws", "amazon web services"],
    "Git": ["git", "github", "version control"],
    "Java": ["java"],
    "C++": ["c++", "cpp"],
    "Excel": ["excel", "microsoft excel", "spreadsheets"],
    "Power BI": ["power bi", "powerbi"],
    "Data Visualization": ["data visualization", "data visualisation", "tableau"],
    "Data Preprocessing": ["data preprocessing", "data pre-processing", "data cleaning", "feature engineering"],
    "HTML": ["html", "html5"],
    "CSS": ["css", "css3"],
    "JavaScript": ["javascript", "js"],
    "React": ["react", "react.js", "reactjs"],
    "FastAPI": ["fastapi", "fast api"],
    "Flask": ["flask"],
    "MongoDB": ["mongodb", "mongo db"],
    "PostgreSQL": ["postgresql", "postgres"],
    "Linux": ["linux", "ubuntu"],
    "Communication": ["communication", "stakeholder communication"],
    "Project Management": ["project management", "project coordination"],
}

ALL_SKILLS = sorted(SKILL_ALIASES.keys())


def _alias_pattern(alias: str) -> re.Pattern[str]:
    escaped = re.escape(alias.strip()).replace(r"\ ", r"[\s\-/]+")
    return re.compile(r"(?<![A-Za-z0-9+#])" + escaped + r"(?![A-Za-z0-9+#])", re.IGNORECASE)


def _is_negated(text: str, start: int, end: int) -> bool:
    """Avoid treating explicit absence/negation as evidence of a candidate skill."""
    before = text[max(0, start - 42):start]
    after = text[end:min(len(text), end + 42)]
    if re.search(r"\b(?:no|not|without|lack(?:s|ing)?|limited|little|never|exclude[ds]?)\s+(?:[\w-]+\s+){0,2}$", before, re.I):
        return True
    if re.match(r"\s+(?:(?:skills?|experience|knowledge|proficiency)\s+)?(?:not listed|not mentioned|not provided|not present|not demonstrated|is absent)\b", after, re.I):
        return True
    return False


def skill_present(text: str, skill: str) -> bool:
    """Check a literal, whole-phrase skill mention while filtering nearby negation."""
    pattern = _alias_pattern(skill)
    return any(not _is_negated(text or "", match.start(), match.end()) for match in pattern.finditer(text or ""))


def extract_skills(text: str) -> list[str]:
    """Return canonical skills found in text, preserving vocabulary order."""
    source = text or ""
    found: list[str] = []
    for canonical, aliases in SKILL_ALIASES.items():
        if any(skill_present(source, alias) for alias in aliases):
            found.append(canonical)
    return found


def canonicalize_skills(skills: list[str]) -> list[str]:
    """Canonicalize known aliases and preserve unknown custom job-skill names."""
    canonical_lookup = {name.casefold(): name for name in SKILL_ALIASES}
    alias_lookup = {
        alias.casefold(): canonical
        for canonical, aliases in SKILL_ALIASES.items()
        for alias in aliases
    }
    result: list[str] = []
    seen: set[str] = set()
    for item in skills:
        raw = str(item).strip()
        if not raw:
            continue
        key = raw.casefold()
        canonical = canonical_lookup.get(key) or alias_lookup.get(key) or raw
        if canonical.casefold() not in seen:
            result.append(canonical)
            seen.add(canonical.casefold())
    return result


def skill_evidence_supported(text: str, skill: str) -> bool:
    """Return true when the skill or one of its known aliases occurs in source text."""
    canonical = canonicalize_skills([skill])[0]
    aliases = SKILL_ALIASES.get(canonical, [skill])
    return any(skill_present(text or "", alias) for alias in aliases)


def find_skill_evidence_lines(text: str, skill: str, limit: int = 3) -> list[str]:
    """Return original, unmodified source lines that contain a skill or known alias."""
    canonical = canonicalize_skills([skill])[0]
    aliases = SKILL_ALIASES.get(canonical, [skill])
    return [
        line for line in (text or "").splitlines()
        if line.strip() and any(skill_present(line, alias) for alias in aliases)
    ][:limit]
