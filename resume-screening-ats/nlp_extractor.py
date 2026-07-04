"""
nlp_extractor.py
-----------------
spaCy-based NLP pipeline that parses unstructured resume text and pulls out
structured fields: skills, education, experience years, and role titles.

This mirrors the "NLP extraction pipeline" described in the Resume Screening
System project: skills / roles / education parsed from raw text into a
structured record used for downstream scoring.
"""

import re
import spacy
from spacy.matcher import PhraseMatcher

# Load a lightweight spaCy pipeline once at import time.
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:  # pragma: no cover
    raise OSError(
        "spaCy model 'en_core_web_sm' not found.\n"
        "Run: python -m spacy download en_core_web_sm"
    )

# ---------------------------------------------------------------------------
# Skill taxonomy. In production this would be loaded from a curated skills
# database (O*NET, LinkedIn Skills Graph, or a company-maintained CSV).
# ---------------------------------------------------------------------------
SKILL_TAXONOMY = [
    # Languages
    "python", "java", "c++", "c", "javascript", "typescript", "rust", "go", "sql",
    # AI / ML
    "machine learning", "deep learning", "nlp", "natural language processing",
    "bert", "spacy", "transformers", "computer vision", "tensorflow", "pytorch",
    "scikit-learn", "generative ai", "llm", "explainable ml",
    # Web / backend
    "react", "react.js", "node.js", "django", "flask", "rest api", "rest apis",
    "graphql", "microservices", "event-driven architecture",
    # Cloud / DevOps
    "aws", "gcp", "google cloud platform", "azure", "docker", "kubernetes",
    "git", "github", "ci/cd", "vertex ai",
    # Data
    "pandas", "numpy", "distributed systems", "database management systems",
    "dbms", "operating systems", "streamlit", "apex", "soql", "salesforce",
    # Soft / general
    "leadership", "communication", "team management", "project management",
]

_matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
_matcher.add("SKILL", [nlp.make_doc(skill) for skill in SKILL_TAXONOMY])

DEGREE_PATTERNS = [
    r"b\.?tech", r"bachelor of technology", r"m\.?tech", r"master of technology",
    r"b\.?sc", r"m\.?sc", r"b\.?e\b", r"m\.?e\b", r"mba", r"ph\.?d", r"bca", r"mca",
]
DEGREE_REGEX = re.compile("|".join(DEGREE_PATTERNS), re.IGNORECASE)

EXPERIENCE_REGEX = re.compile(
    r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s*(?:of)?\s*experience", re.IGNORECASE
)


def extract_skills(doc) -> list:
    """Extract skills present in text using PhraseMatcher against the taxonomy."""
    matches = _matcher(doc)
    found = set()
    for match_id, start, end in matches:
        span = doc[start:end]
        found.add(span.text.lower())
    return sorted(found)


def extract_education(text: str) -> list:
    """Extract degree mentions via regex over raw text."""
    found = set()
    for match in DEGREE_REGEX.finditer(text):
        found.add(match.group(0).upper().replace(".", ""))
    return sorted(found)


def extract_experience_years(text: str) -> float:
    """Pull the largest explicitly stated years-of-experience figure."""
    matches = EXPERIENCE_REGEX.findall(text)
    years = [float(m) for m in matches]
    return max(years) if years else 0.0


def extract_organizations(doc) -> list:
    """Use spaCy NER to pull company / university names (ORG entities)."""
    orgs = {ent.text.strip() for ent in doc.ents if ent.label_ == "ORG"}
    return sorted(orgs)


def extract_person_name(doc) -> str:
    """Best-effort candidate name guess: first PERSON entity found."""
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            return ent.text.strip()
    return "Unknown"


def parse_resume(text: str) -> dict:
    """
    Run the full extraction pipeline over resume text.

    Returns a structured dict:
    {
        "name": str,
        "skills": [...],
        "education": [...],
        "organizations": [...],
        "experience_years": float,
        "raw_text": str
    }
    """
    doc = nlp(text)
    return {
        "name": extract_person_name(doc),
        "skills": extract_skills(doc),
        "education": extract_education(text),
        "organizations": extract_organizations(doc),
        "experience_years": extract_experience_years(text),
        "raw_text": text,
    }
