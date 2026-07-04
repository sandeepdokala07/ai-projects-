"""
matcher.py
-----------
BERT-based semantic similarity engine for ranking resumes against a job
description, plus an explainable score breakdown (skill overlap, semantic
similarity, experience fit) so recruiters can see *why* a candidate ranked
where they did.
"""

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# 'all-MiniLM-L6-v2' is a small, fast sentence-BERT model well suited for
# semantic textual similarity tasks like resume-to-JD matching.
_MODEL_NAME = "all-MiniLM-L6-v2"
_model = None


def get_model() -> SentenceTransformer:
    """Lazy-load the BERT sentence embedding model (downloaded on first use)."""
    global _model
    if _model is None:
        _model = SentenceTransformer(_MODEL_NAME)
    return _model


def semantic_similarity(text_a: str, text_b: str) -> float:
    """Cosine similarity between BERT sentence embeddings of two texts, 0-1."""
    model = get_model()
    embeddings = model.encode([text_a, text_b])
    sim = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    return float(np.clip(sim, 0.0, 1.0))


def skill_overlap_score(candidate_skills: list, jd_skills: list) -> dict:
    """
    Compute skill overlap between a candidate and a job description.

    Returns dict with matched skills, missing skills, and an overlap ratio.
    """
    candidate_set = {s.lower() for s in candidate_skills}
    jd_set = {s.lower() for s in jd_skills}

    if not jd_set:
        return {"matched": [], "missing": [], "overlap_ratio": 0.0}

    matched = sorted(candidate_set & jd_set)
    missing = sorted(jd_set - candidate_set)
    overlap_ratio = len(matched) / len(jd_set)

    return {"matched": matched, "missing": missing, "overlap_ratio": overlap_ratio}


def experience_fit_score(candidate_years: float, required_years: float) -> float:
    """Score 0-1 for how well candidate experience meets the requirement."""
    if required_years <= 0:
        return 1.0
    if candidate_years >= required_years:
        return 1.0
    return round(candidate_years / required_years, 2)


def score_candidate(
    candidate: dict,
    jd_text: str,
    jd_skills: list,
    required_years: float = 0.0,
    weights: dict = None,
) -> dict:
    """
    Produce a full, explainable match score for one candidate against a JD.

    weights: relative importance of each component, must sum to 1.0
             defaults roughly mirror the original ATS design (semantic
             similarity weighted most heavily, skills next, experience last).
    """
    weights = weights or {"semantic": 0.55, "skills": 0.35, "experience": 0.10}

    sem_score = semantic_similarity(candidate["raw_text"], jd_text)
    skills = skill_overlap_score(candidate["skills"], jd_skills)
    exp_score = experience_fit_score(candidate["experience_years"], required_years)

    final_score = (
        weights["semantic"] * sem_score
        + weights["skills"] * skills["overlap_ratio"]
        + weights["experience"] * exp_score
    )

    return {
        "name": candidate["name"],
        "final_score": round(final_score * 100, 2),
        "semantic_similarity": round(sem_score * 100, 2),
        "skill_overlap_pct": round(skills["overlap_ratio"] * 100, 2),
        "experience_fit_pct": round(exp_score * 100, 2),
        "matched_skills": skills["matched"],
        "missing_skills": skills["missing"],
        "education": candidate["education"],
        "experience_years": candidate["experience_years"],
    }


def rank_candidates(
    candidates: list,
    jd_text: str,
    jd_skills: list,
    required_years: float = 0.0,
    weights: dict = None,
) -> list:
    """Score and rank a list of parsed candidate dicts against one JD."""
    scored = [
        score_candidate(c, jd_text, jd_skills, required_years, weights)
        for c in candidates
    ]
    return sorted(scored, key=lambda x: x["final_score"], reverse=True)
