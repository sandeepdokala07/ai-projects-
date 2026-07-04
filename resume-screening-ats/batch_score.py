"""
batch_score.py
---------------
Command-line entry point to run the ATS pipeline without the Streamlit UI.
Useful for quick testing, CI, or batch-processing a folder of resumes.

Usage:
    python batch_score.py --jd sample_data/job_descriptions/software_developer_jd.txt \
                           --resumes sample_data/resumes/ \
                           --required-years 1
"""

import argparse
import os

from text_extractor import extract_text
from nlp_extractor import parse_resume, nlp, extract_skills
from matcher import rank_candidates


def load_text_file(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def main():
    parser = argparse.ArgumentParser(description="Batch score resumes against a JD.")
    parser.add_argument("--jd", required=True, help="Path to job description (.txt)")
    parser.add_argument("--resumes", required=True, help="Folder of resume files")
    parser.add_argument("--required-years", type=float, default=0.0)
    args = parser.parse_args()

    jd_text = load_text_file(args.jd)
    jd_doc = nlp(jd_text)
    jd_skills = extract_skills(jd_doc)

    candidates = []
    for filename in sorted(os.listdir(args.resumes)):
        path = os.path.join(args.resumes, filename)
        if not os.path.isfile(path):
            continue
        with open(path, "rb") as f:
            raw_text = extract_text(f, filename)
        parsed = parse_resume(raw_text)
        candidates.append(parsed)

    ranked = rank_candidates(candidates, jd_text, jd_skills, args.required_years)

    print(f"\nJob description skills detected: {', '.join(jd_skills)}\n")
    print(f"{'Rank':<5}{'Candidate':<25}{'Score':<8}{'Semantic':<10}{'Skills':<8}{'Exp'}")
    print("-" * 65)
    for i, r in enumerate(ranked, start=1):
        print(
            f"{i:<5}{r['name']:<25}{r['final_score']:<8}"
            f"{r['semantic_similarity']:<10}{r['skill_overlap_pct']:<8}"
            f"{r['experience_fit_pct']}"
        )


if __name__ == "__main__":
    main()
