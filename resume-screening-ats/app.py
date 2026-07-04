"""
app.py
-------
Streamlit dashboard for the Resume Screening System (ATS).

Recruiter workflow:
  1. Paste / upload a job description.
  2. Upload one or more candidate resumes (PDF / DOCX / TXT).
  3. Get a ranked shortlist with an explainable score breakdown per
     candidate (semantic similarity, skill overlap, experience fit).

Run with:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import plotly.express as px

from text_extractor import extract_text
from nlp_extractor import parse_resume, extract_skills, nlp
from matcher import rank_candidates

st.set_page_config(page_title="Resume Screening System (ATS)", layout="wide")

st.title("📄 Resume Screening System — Explainable ATS")
st.caption(
    "BERT-based semantic matching + spaCy NLP extraction. "
    "Upload a job description and resumes to get a ranked, explainable shortlist."
)

# ---------------------------------------------------------------------------
# Sidebar: scoring weights
# ---------------------------------------------------------------------------
st.sidebar.header("Scoring weights")
w_semantic = st.sidebar.slider("Semantic similarity weight", 0.0, 1.0, 0.55, 0.05)
w_skills = st.sidebar.slider("Skill overlap weight", 0.0, 1.0, 0.35, 0.05)
w_experience = st.sidebar.slider("Experience fit weight", 0.0, 1.0, 0.10, 0.05)

total_w = w_semantic + w_skills + w_experience
if total_w == 0:
    st.sidebar.error("Weights cannot all be zero.")
    weights = {"semantic": 0.55, "skills": 0.35, "experience": 0.10}
else:
    weights = {
        "semantic": w_semantic / total_w,
        "skills": w_skills / total_w,
        "experience": w_experience / total_w,
    }

required_years = st.sidebar.number_input(
    "Required years of experience (for JD)", min_value=0.0, value=0.0, step=0.5
)

# ---------------------------------------------------------------------------
# Job description input
# ---------------------------------------------------------------------------
st.subheader("1. Job Description")
jd_text = st.text_area(
    "Paste the job description here",
    height=200,
    placeholder="e.g. We are hiring a Software Developer with experience in Python, "
    "REST APIs, and cloud platforms (AWS/GCP)...",
)

# ---------------------------------------------------------------------------
# Resume uploads
# ---------------------------------------------------------------------------
st.subheader("2. Candidate Resumes")
uploaded_files = st.file_uploader(
    "Upload resumes (PDF, DOCX, or TXT) — multiple files supported",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True,
)

run_button = st.button("🔍 Rank Candidates", type="primary", disabled=not jd_text)

# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------
if run_button:
    if not uploaded_files:
        st.warning("Please upload at least one resume.")
        st.stop()

    with st.spinner("Extracting skills from job description..."):
        jd_doc = nlp(jd_text)
        jd_skills = extract_skills(jd_doc)

    candidates = []
    progress = st.progress(0, text="Parsing resumes...")
    for i, file in enumerate(uploaded_files):
        raw_text = extract_text(file, file.name)
        parsed = parse_resume(raw_text)
        parsed["filename"] = file.name
        candidates.append(parsed)
        progress.progress((i + 1) / len(uploaded_files), text=f"Parsed {file.name}")
    progress.empty()

    with st.spinner("Scoring candidates against job description (BERT embeddings)..."):
        ranked = rank_candidates(
            candidates, jd_text, jd_skills, required_years, weights
        )

    st.success(f"Ranked {len(ranked)} candidate(s) against the job description.")

    st.subheader("3. Job Description — Extracted Skills")
    st.write(", ".join(jd_skills) if jd_skills else "No taxonomy skills detected.")

    st.subheader("4. Ranked Shortlist")
    df = pd.DataFrame(
        [
            {
                "Rank": i + 1,
                "Candidate": r["name"],
                "Final Score (%)": r["final_score"],
                "Semantic Similarity (%)": r["semantic_similarity"],
                "Skill Overlap (%)": r["skill_overlap_pct"],
                "Experience Fit (%)": r["experience_fit_pct"],
                "Experience (yrs)": r["experience_years"],
                "Education": ", ".join(r["education"]) or "—",
            }
            for i, r in enumerate(ranked)
        ]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)

    fig = px.bar(
        df,
        x="Candidate",
        y="Final Score (%)",
        color="Final Score (%)",
        color_continuous_scale="Blues",
        title="Candidate Ranking",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("5. Per-Candidate Explainability")
    for r in ranked:
        with st.expander(f"🧑 {r['name']} — {r['final_score']}% match"):
            col1, col2, col3 = st.columns(3)
            col1.metric("Semantic Similarity", f"{r['semantic_similarity']}%")
            col2.metric("Skill Overlap", f"{r['skill_overlap_pct']}%")
            col3.metric("Experience Fit", f"{r['experience_fit_pct']}%")

            st.markdown(f"**Matched skills:** {', '.join(r['matched_skills']) or '—'}")
            st.markdown(f"**Missing skills:** {', '.join(r['missing_skills']) or '—'}")
            st.markdown(f"**Education detected:** {', '.join(r['education']) or '—'}")
            st.markdown(f"**Experience:** {r['experience_years']} years")

    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download shortlist as CSV",
        data=csv,
        file_name="ats_shortlist.csv",
        mime="text/csv",
    )
else:
    st.info("Paste a job description and upload resumes, then click **Rank Candidates**.")
