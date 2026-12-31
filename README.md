# Resume and Candidate Screening System (FUTURE_ML_03)

Future Interns Machine Learning Internship — Task 3.

An explainable, human-in-the-loop **Resume and Candidate Screening System** built with Python, scikit-learn, and Streamlit. It parses uploaded PDF, DOCX, and TXT resumes, matches skills against an editable list of required skills using a transparent taxonomy, measures job-description overlap using TF-IDF cosine similarity, and ranks candidates with clear matched/missing skill explanations.

> **Responsible-use notice**: This project is a **decision-support tool**, not an automated hiring system. It does **not** use or infer protected characteristics, does **not** claim to predict job performance, and does **not** include fabricated real-world accuracy benchmarks.

## Features

- Upload multiple **PDF**, **DOCX** (paragraphs and table cells), and **TXT** resumes.
- Paste a **job description** and maintain an **editable required-skills list** (with optional one-click auto-detection from the job description).
- **Conservative text extraction and cleaning** that preserves technical tokens (`C++`, `C#`, `.NET`, `Node.js`, `CI/CD`).
- **Explainable ranking score** combining explicit required-skill coverage and TF-IDF cosine similarity (with adjustable weights).
- **Ranked candidates table**, **stacked horizontal score-breakdown chart**, and **CSV export**.
- **Per-candidate breakdown** showing matched required skills, missing required skills, and additional detected taxonomy skills.
- **Extracted text inspector** (cleaned and raw views) so reviewers can verify parsing quality *before* relying on scores.
- **Graceful handling** of empty, corrupted, password-protected, scanned/image-only, oversized, and unsupported files.
- Optional **synthetic demo loader** (for workflow testing only).

## Project Structure

```text
.
├── app.py                               # Streamlit web interface
├── src/
│   ├── __init__.py
│   ├── parser.py                        # PDF/DOCX/TXT extraction and text cleaning
│   ├── skills.py                        # Transparent skill taxonomy and boundary-safe matching
│   └── scoring.py                       # TF-IDF cosine similarity, skill coverage, and ranking
├── samples/                             # Illustrative synthetic demo files (testing only)
│   ├── job_description_data_scientist.txt
│   ├── sample_candidate_a_strong.txt
│   ├── sample_candidate_b_partial.txt
│   └── sample_candidate_c_transferable.txt
├── tests/
│   ├── __init__.py
│   └── test_screening.py                # Standard-library unittest suite
├── requirements.txt                     # Pinned runtime dependencies
├── .gitignore
└── README.md
```

## Setup and Installation

Python **3.12.10** is the verified runtime.

If you already have a configured `.venv` with the required packages, you do not need to reinstall them. To set up a new environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Running the App

From the project root:

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Or with `.venv` activated:

```powershell
streamlit run app.py
```

## Running Tests

Tests use Python's built-in `unittest` module (no extra test package required):

```powershell
.\.venv\Scripts\python.exe -m unittest -v
```

## Scoring Methodology

Every candidate score is deterministic, transparent, and normalized to **0–100**:

$$\text{Combined Score} = 100 \times \left(w_{\text{skill}} \cdot S_{\text{skill}} + w_{\text{text}} \cdot S_{\text{tfidf}}\right)$$

1. **Required skill coverage ($S_{\text{skill}} \in [0, 1]$)**:
   $$S_{\text{skill}} = \frac{|\text{Matched required skills}|}{|\text{Required skills}|}$$
   - Uses boundary-safe regex matching over a curated, editable skill taxonomy in `src/skills.py` with common aliases (for example, `sklearn` → `Scikit-Learn`, `postgres` → `PostgreSQL`, `k8s` → `Kubernetes`, `nlp` → `NLP`).
   - Single-letter and ambiguous terms are handled carefully (for example, `R` is matched case-sensitively and avoids initials like `R.` or `R&D`; `Go` matches `golang`/`go language`/`go programming` rather than the English verb `"go"`).
   - Custom skills typed by the reviewer are matched safely as literal terms.

2. **TF-IDF cosine similarity ($S_{\text{tfidf}} \in [0, 1]$)**:
   - Fits a `TfidfVectorizer` (unigrams and bigrams, English stop words removed, sublinear TF, tech-token-preserving pattern) on the job description plus all scorable resumes in the current run.
   - Measures cosine similarity between the job description vector and each resume vector.

3. **Weights & fallbacks**:
   - Default weights: **60% required skill coverage** + **40% TF-IDF cosine similarity** (adjustable via the sidebar slider).
   - If **no required skills** are provided, ranking falls back to **100% TF-IDF similarity**.
   - If **no job description** is provided, ranking falls back to **100% required skill coverage**.

4. **Deterministic tie-breakers**:
   1. Highest `combined_score`
   2. Highest number of matched required skills
   3. Highest `text_similarity`
   4. Alphabetical `filename`

## Worked Example (Synthetic Demo)

Clicking **Load synthetic demo** in the sidebar loads the 3 illustrative text resumes in `samples/` and a sample Junior Data Scientist job description. These files are **synthetic workflow examples only**, not real applicant records or a model accuracy benchmark.

| Step | Action |
| --- | --- |
| 1 | Click **Load synthetic demo** (or paste your own job description and upload resumes). |
| 2 | Review or edit the **Required skills** list (or click **Detect skills from job description**). |
| 3 | Click **Screen and rank candidates**. |
| 4 | Inspect the **Ranked candidates** table and score-breakdown chart, then check **Candidate details** and **Inspect extracted text**. |

## Safeguards and Limitations

- **Human review required**: Screening scores are signals for manual review, never final hiring decisions.
- **No protected attributes**: The system does not extract, score, or infer age, gender, race, ethnicity, nationality, religion, disability, marital status, or photos.
- **No performance claims**: Scores measure text and keyword alignment with the *supplied* job description and skill list only. Changing those inputs changes the scores.
- **No fabricated metrics**: This is an explainable rule-based/unsupervised screening tool; there is no labeled training dataset or claimed real-world accuracy score.
- **Technical limitations**:
  - **Keyword/alias limits**: Equivalent phrasing not listed in the taxonomy may be missed, and negated statements (e.g., *"no experience with Docker"*) can still count as a match.
  - **No OCR**: Scanned or image-only PDFs return no extractable text and are flagged as empty/unreadable.
  - **Complex layouts**: Multi-column PDFs or dense DOCX tables can extract out of reading order — always verify text in the **Inspect extracted text** tab.
  - **Batch-dependent TF-IDF**: Inverse document frequency depends on the resumes included in the current upload batch and can favor terminology-dense documents.
  - **Filenames**: Uploaded filenames may contain candidate names; anonymize filenames if blind review is required.
