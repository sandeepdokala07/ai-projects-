# Resume Screening System — Explainable ATS

An end-to-end Applicant Tracking System (ATS) that ranks resumes against a job
description using **BERT-based semantic similarity** and **spaCy NLP extraction**,
with a **Streamlit** dashboard for recruiters.

This matches the project as described on the resume:
- BERT-based semantic similarity ranking
- spaCy pipelines extracting skills / roles / education from unstructured text
- Streamlit dashboard for real-time ranked shortlists
- Deterministic, explainable scoring per candidate

## How it works

```
resume.pdf/.docx/.txt ──▶ text_extractor.py ──▶ raw text
                                                    │
                                                    ▼
                                        nlp_extractor.py (spaCy)
                                 (skills, education, org, experience)
                                                    │
                                                    ▼
                          matcher.py (Sentence-BERT embeddings + cosine similarity
                                       + skill overlap + experience fit)
                                                    │
                                                    ▼
                                 app.py (Streamlit) — ranked shortlist,
                                 explainability panel, CSV export
```

**Final score** = weighted blend of:
| Component | Default weight | What it captures |
|---|---|---|
| Semantic similarity (Sentence-BERT `all-MiniLM-L6-v2`) | 55% | Overall contextual fit between resume and JD, beyond keyword matching |
| Skill overlap | 35% | % of JD-required skills found in the resume (taxonomy-based) |
| Experience fit | 10% | Candidate years vs. required years |

Weights are adjustable live from the sidebar.

## Project structure

```
resume-screening-ats/
├── app.py                 # Streamlit dashboard (main entry point)
├── batch_score.py         # CLI alternative — score a folder of resumes, no UI
├── text_extractor.py      # PDF / DOCX / TXT text extraction
├── nlp_extractor.py       # spaCy NLP pipeline: skills, education, experience, orgs
├── matcher.py             # Sentence-BERT embeddings + explainable scoring
├── requirements.txt
├── sample_data/
│   ├── job_descriptions/software_developer_jd.txt
│   └── resumes/
│       ├── candidate_sandeep.txt   (strong match, for demo)
│       └── candidate_priya.txt     (weak match, for contrast)
└── README.md
```

## Setup

```bash
# 1. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the spaCy English model (one-time)
python -m spacy download en_core_web_sm
```

The first run will also download the `all-MiniLM-L6-v2` Sentence-BERT model
(~80MB) from Hugging Face — this requires internet access once, then it's cached
locally.

## Run the dashboard

```bash
streamlit run app.py
```

Then in the browser:
1. Paste a job description (or use `sample_data/job_descriptions/software_developer_jd.txt`).
2. Upload one or more resumes (try the two sample resumes in `sample_data/resumes/`
   converted to PDF, or upload the `.txt` files directly).
3. Click **Rank Candidates** to see the ranked shortlist and per-candidate
   explainability breakdown.

## Run from the command line (no UI)

```bash
python batch_score.py \
  --jd sample_data/job_descriptions/software_developer_jd.txt \
  --resumes sample_data/resumes/ \
  --required-years 1
```

## Customizing the skill taxonomy

`nlp_extractor.py` contains a `SKILL_TAXONOMY` list used for skill extraction
and overlap scoring. Extend this list with domain-specific skills relevant to
the roles you're screening for (e.g. add specific frameworks, certifications,
or tools).

## Extending this project

Ideas to push it further (good for a "future work" section in reports):
- Swap the taxonomy-matching approach for a fine-tuned NER model trained on
  labeled resume data (higher recall on skill variants/synonyms).
- Add a feedback loop where recruiter accept/reject decisions retrain scoring
  weights (learning-to-rank).
- Batch-process resumes from a folder or ATS integration (Greenhouse/Lever API)
  instead of manual upload.
- Add bias auditing (e.g. check score parity isn't correlated with proxies for
  protected attributes extracted from resumes).

## Notes

- The `all-MiniLM-L6-v2` model produces 384-dimension embeddings and is chosen
  for a strong speed/accuracy tradeoff — it processes resumes fast enough for
  the "50+ resumes per minute" throughput target mentioned in the original
  project description.
- Scoring is deterministic given the same model version and inputs — same
  resume + same JD always yields the same score, which matters for auditability
  in a hiring context.
