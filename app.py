"""Streamlit interface for explainable resume and candidate screening."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd
import streamlit as st

from src.parser import ParsedResume, parse_resume_bytes
from src.scoring import (
    DEFAULT_SKILL_WEIGHT,
    ScreeningSummary,
    screen_candidates,
)
from src.skills import (
    extract_known_skills,
    parse_skill_list,
    taxonomy_by_category,
)


APP_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = APP_DIR / "samples"
DEFAULT_SAMPLE_SKILLS = (
    "Python, SQL, Pandas, Scikit-Learn, Machine Learning, "
    "Statistics, Data Visualization, Git, Docker, Communication"
)

st.set_page_config(
    page_title="Resume and candidate screening",
    page_icon=":material/description:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_state() -> None:
    defaults = {
        "job_description": "",
        "required_skills_text": "",
        "parsed_resumes": [],
        "screening_summary": None,
        "using_synthetic_samples": False,
        "upload_notice": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _load_synthetic_demo() -> None:
    jd_path = SAMPLES_DIR / "job_description_data_scientist.txt"
    sample_files = sorted(SAMPLES_DIR.glob("sample_candidate_*.txt"))
    parsed_demo: List[ParsedResume] = []
    for path in sample_files:
        parsed_demo.append(parse_resume_bytes(path.name, path.read_bytes()))

    st.session_state["job_description"] = jd_path.read_text(encoding="utf-8")
    st.session_state["required_skills_text"] = DEFAULT_SAMPLE_SKILLS
    st.session_state["parsed_resumes"] = parsed_demo
    st.session_state["using_synthetic_samples"] = True
    st.session_state["screening_summary"] = None
    st.session_state["upload_notice"] = (
        f"Loaded {len(parsed_demo)} synthetic demo resumes for workflow testing only."
    )


def _detect_skills_from_jd() -> None:
    jd_text = st.session_state.get("job_description", "")
    detected = extract_known_skills(jd_text)
    if detected:
        st.session_state["required_skills_text"] = ", ".join(detected)
        st.session_state["upload_notice"] = (
            f"Detected {len(detected)} taxonomy skill(s) from the job description. "
            "Review and edit the list before screening."
        )
    else:
        st.session_state["upload_notice"] = (
            "No skills from the built-in taxonomy were detected. "
            "You can add custom skills manually (comma- or newline-separated)."
        )


def _clear_workspace() -> None:
    st.session_state["job_description"] = ""
    st.session_state["required_skills_text"] = ""
    st.session_state["parsed_resumes"] = []
    st.session_state["screening_summary"] = None
    st.session_state["using_synthetic_samples"] = False
    st.session_state["upload_notice"] = None


def _build_results_dataframe(summary: ScreeningSummary) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for item in summary.results:
        rows.append(
            {
                "Rank": item.rank,
                "Candidate file": item.filename,
                "Combined score": item.combined_score,
                "Skill coverage (%)": (
                    round(item.skill_coverage * 100, 1)
                    if item.skill_coverage is not None
                    else None
                ),
                "TF-IDF similarity (%)": round(item.text_similarity * 100, 1),
                "Skill pts": item.skill_contribution,
                "TF-IDF pts": item.text_contribution,
                "Matched count": len(item.matched_skills),
                "Missing count": len(item.missing_skills),
                "Matched skills": ", ".join(item.matched_skills) if item.matched_skills else "None",
                "Missing skills": ", ".join(item.missing_skills) if item.missing_skills else "None",
                "Words": item.word_count,
                "Warnings": len(item.warnings),
            }
        )
    return pd.DataFrame(rows)


def _build_parsing_table(parsed_list: List[ParsedResume]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for resume in parsed_list:
        issues: List[str] = []
        if resume.error_message:
            issues.append(resume.error_message)
        issues.extend(resume.warnings)
        rows.append(
            {
                "File": resume.filename,
                "Type": resume.file_type.upper(),
                "Status": resume.status.upper(),
                "Pages": resume.page_count,
                "Words": resume.word_count,
                "Characters": resume.char_count,
                "Notes / errors": " | ".join(issues) if issues else "None",
            }
        )
    return pd.DataFrame(rows)


_init_state()

# Header and responsible-use banner
st.title("Resume and candidate screening")
st.caption(
    "Explainable decision-support tool combining TF-IDF cosine similarity "
    "with explicit skill matching. Intended for human review — not automated hiring decisions."
)

# Sidebar controls and transparent taxonomy reference
with st.sidebar:
    st.header("Scoring weights")
    skill_weight_pct = st.slider(
        "Required skill weight (%)",
        min_value=0,
        max_value=100,
        value=int(DEFAULT_SKILL_WEIGHT * 100),
        step=5,
        help="Remaining percentage is automatically assigned to TF-IDF cosine similarity.",
    )
    text_weight_pct = 100 - skill_weight_pct
    st.caption(
        f"Active weights when both inputs are present: "
        f"**{skill_weight_pct}%** required skills · **{text_weight_pct}%** TF-IDF similarity"
    )
    st.markdown(
        r"$$\text{Score} = 100 \times \left(w_{\text{skill}} \cdot S_{\text{skill}} + w_{\text{text}} \cdot S_{\text{tfidf}}\right)$$"
    )

    st.divider()
    st.header("Workflow helpers")
    if SAMPLES_DIR.is_dir():
        st.button(
            "Load synthetic demo",
            icon=":material/science:",
            on_click=_load_synthetic_demo,
            width="stretch",
            help="Loads illustrative synthetic resumes and a sample job description for testing only.",
        )
    st.button(
        "Clear inputs and results",
        icon=":material/restart_alt:",
        on_click=_clear_workspace,
        width="stretch",
    )

    st.divider()
    with st.expander("View built-in skill taxonomy"):
        st.caption(
            "Skill matching checks canonical skills plus common aliases "
            "(for example, sklearn → Scikit-Learn). You may also type custom skills."
        )
        for category, skills in taxonomy_by_category().items():
            st.markdown(f"**{category}**")
            st.caption(", ".join(skills))

    st.divider()
    st.caption(
        "Safeguards: No protected characteristics are used or inferred. "
        "Scores depend only on the supplied job description and required skills."
    )

# Optional notice from sidebar / helper buttons
if st.session_state["upload_notice"]:
    st.info(st.session_state["upload_notice"], icon=":material/info:")

# Inputs section
st.subheader("1. Define the role")
input_left, input_right = st.columns([3, 2], gap="medium")

with input_left:
    st.text_area(
        "Job description",
        key="job_description",
        height=220,
        placeholder="Paste the job description text here...",
    )

with input_right:
    st.text_area(
        "Required skills (comma- or newline-separated)",
        key="required_skills_text",
        height=168,
        placeholder="Example: Python, SQL, Pandas, Scikit-Learn, Communication",
        help="You can edit, add custom skills, or auto-detect known skills from the job description.",
    )
    st.button(
        "Detect skills from job description",
        icon=":material/auto_fix_high:",
        on_click=_detect_skills_from_jd,
        width="stretch",
    )

parsed_skills_preview = parse_skill_list(st.session_state["required_skills_text"])
if parsed_skills_preview:
    st.caption(
        f"Parsed **{len(parsed_skills_preview)}** unique required skill(s): "
        + ", ".join(parsed_skills_preview)
    )

st.subheader("2. Upload candidate resumes")
uploaded_files = st.file_uploader(
    "Upload resumes (PDF, DOCX, or TXT)",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True,
    help="Files are parsed in memory for this session. Inspect extracted text before relying on scores.",
)

# Parse newly uploaded files (replace demo set when user uploads real files)
active_resumes: List[ParsedResume]
if uploaded_files:
    active_resumes = [
        parse_resume_bytes(uploaded.name, uploaded.getvalue())
        for uploaded in uploaded_files
    ]
    st.session_state["parsed_resumes"] = active_resumes
    st.session_state["using_synthetic_samples"] = False
else:
    active_resumes = list(st.session_state["parsed_resumes"])

if st.session_state["using_synthetic_samples"] and active_resumes:
    st.warning(
        "Displaying synthetic illustrative demo files for workflow testing only — "
        "not real applicant data or an accuracy benchmark.",
        title="Synthetic demo loaded",
    )

if active_resumes:
    ok_count = sum(1 for item in active_resumes if item.status == "ok")
    issue_count = len(active_resumes) - ok_count
    warn_count = sum(1 for item in active_resumes if item.warnings)
    st.caption(
        f"Files loaded: **{len(active_resumes)}** · Ready to score: **{ok_count}** · "
        f"Unreadable / empty / unsupported: **{issue_count}** · "
        f"Files with warnings: **{warn_count}**"
    )

# Primary action button
run_screening = st.button(
    "Screen and rank candidates",
    type="primary",
    icon=":material/analytics:",
    width="stretch",
)

if run_screening:
    st.session_state["upload_notice"] = None
    jd_text = st.session_state["job_description"]
    required_skills = parse_skill_list(st.session_state["required_skills_text"])

    if not active_resumes:
        st.session_state["screening_summary"] = None
        st.warning(
            "Upload at least one PDF, DOCX, or TXT resume (or load the synthetic demo) before screening.",
            title="No resumes loaded",
        )
    elif not jd_text.strip() and not required_skills:
        st.session_state["screening_summary"] = None
        st.warning(
            "Enter a job description, required skills, or both before screening.",
            title="Missing job inputs",
        )
    else:
        try:
            st.session_state["screening_summary"] = screen_candidates(
                job_description=jd_text,
                required_skills=required_skills,
                parsed_resumes=active_resumes,
                skill_weight=skill_weight_pct / 100.0,
                text_weight=text_weight_pct / 100.0,
            )
        except ValueError as error:
            st.session_state["screening_summary"] = None
            st.error(str(error), title="Could not run screening")

summary: ScreeningSummary | None = st.session_state.get("screening_summary")

# Main tabs (always show text inspection & methodology even before scoring)
st.divider()
rank_tab, details_tab, inspect_tab, method_tab = st.tabs(
    [
        ":material/leaderboard: Ranked candidates",
        ":material/person_search: Candidate details",
        ":material/article: Inspect extracted text",
        ":material/menu_book: Methodology and safeguards",
    ]
)

with rank_tab:
    if summary is None:
        st.info(
            "Provide a job description and/or required skills, upload resumes, "
            "then select **Screen and rank candidates** to view results."
        )
    else:
        for note in summary.notes:
            st.info(note, icon=":material/info:")

        if summary.skipped_resumes:
            skipped_rows = _build_parsing_table(summary.skipped_resumes)
            st.warning(
                f"{len(summary.skipped_resumes)} file(s) could not be scored due to "
                "empty, unreadable, or unsupported content. See details below.",
                title="Skipped files",
            )
            st.dataframe(
                skipped_rows,
                hide_index=True,
                alt="Files skipped during resume parsing with error details",
            )

        if not summary.results:
            st.error(
                "No uploaded resumes contained readable text to score. "
                "Inspect file statuses in the Inspect extracted text tab.",
                title="No scorable resumes",
            )
        else:
            top_item = summary.results[0]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Scored resumes", str(len(summary.results)))
            k2.metric("Skipped files", str(len(summary.skipped_resumes)))
            k3.metric("Required skills", str(len(summary.required_skills)))
            k4.metric("Top combined score", f"{top_item.combined_score:.1f} / 100")

            st.caption(
                f"Effective weights used in this run: "
                f"**{summary.effective_skill_weight * 100:.0f}%** required skills · "
                f"**{summary.effective_text_weight * 100:.0f}%** TF-IDF similarity. "
                "Scores measure overlap with the supplied inputs, not job performance."
            )

            results_df = _build_results_dataframe(summary)
            st.dataframe(
                results_df,
                hide_index=True,
                column_config={
                    "Rank": st.column_config.NumberColumn("Rank", format="%d"),
                    "Combined score": st.column_config.ProgressColumn(
                        "Combined score",
                        min_value=0.0,
                        max_value=100.0,
                        format="%.1f",
                    ),
                    "Skill coverage (%)": st.column_config.NumberColumn(
                        "Skill coverage (%)",
                        format="%.1f%%",
                    ),
                    "TF-IDF similarity (%)": st.column_config.NumberColumn(
                        "TF-IDF similarity (%)",
                        format="%.1f%%",
                    ),
                    "Skill pts": st.column_config.NumberColumn(
                        "Skill pts", format="%.1f"
                    ),
                    "TF-IDF pts": st.column_config.NumberColumn(
                        "TF-IDF pts", format="%.1f"
                    ),
                    "Matched count": st.column_config.NumberColumn(
                        "Matched", format="%d"
                    ),
                    "Missing count": st.column_config.NumberColumn(
                        "Missing", format="%d"
                    ),
                },
                alt="Ranked candidates table showing combined score, skill coverage, TF-IDF similarity, matched skills, and missing skills",
            )

            # Stacked horizontal bar chart showing transparent score breakdown
            st.subheader("Score breakdown")
            chart_df = results_df[
                ["Candidate file", "Skill pts", "TF-IDF pts"]
            ].copy()
            # Display highest-ranked candidate at the top of the horizontal chart
            chart_df = chart_df.iloc[::-1].reset_index(drop=True)
            chart_height = max(240, 70 + 36 * len(chart_df))
            st.echarts_chart(
                {
                    "legend": {"top": 0},
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "grid": {"left": 16, "right": 24, "top": 36, "bottom": 24, "containLabel": True},
                    "dataset": {"source": chart_df},
                    "xAxis": {"type": "value", "min": 0, "max": 100, "name": "Score"},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Skill pts",
                            "stack": "total",
                            "encode": {"x": "Skill pts", "y": "Candidate file"},
                        },
                        {
                            "type": "bar",
                            "name": "TF-IDF pts",
                            "stack": "total",
                            "encode": {"x": "TF-IDF pts", "y": "Candidate file"},
                        },
                    ],
                },
                height=chart_height,
                alt="Stacked horizontal bar chart of combined score contributions from required skill coverage and TF-IDF similarity for each candidate",
            )

            csv_bytes = results_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download ranked results (CSV)",
                data=csv_bytes,
                file_name="candidate_screening_results.csv",
                mime="text/csv",
                icon=":material/download:",
            )

with details_tab:
    if summary is None or not summary.results:
        st.info("Run screening with at least one readable resume to view candidate details.")
    else:
        labels = [
            f"#{item.rank} — {item.filename} ({item.combined_score:.1f} / 100)"
            for item in summary.results
        ]
        selected_index = st.selectbox(
            "Select candidate to inspect",
            options=list(range(len(summary.results))),
            format_func=lambda idx: labels[idx],
        )
        candidate = summary.results[selected_index]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Rank", f"#{candidate.rank}")
        m2.metric("Combined score", f"{candidate.combined_score:.1f} / 100")
        m3.metric(
            "Skill coverage",
            f"{candidate.skill_coverage * 100:.1f}%"
            if candidate.skill_coverage is not None
            else "N/A",
        )
        m4.metric("TF-IDF similarity", f"{candidate.text_similarity * 100:.1f}%")

        st.caption(
            f"Score breakdown: **{candidate.skill_contribution:.2f}** points from required skills + "
            f"**{candidate.text_contribution:.2f}** points from TF-IDF similarity = "
            f"**{candidate.combined_score:.2f} / 100**."
        )

        if candidate.warnings:
            for warning in candidate.warnings:
                st.warning(warning)

        col_matched, col_missing = st.columns(2)
        with col_matched:
            st.markdown(f"**Matched required skills ({len(candidate.matched_skills)})**")
            if candidate.matched_skills:
                st.write(", ".join(candidate.matched_skills))
            elif not summary.required_skills:
                st.caption("No required skills were provided for this run.")
            else:
                st.caption("None of the required skills were detected in the extracted text.")

        with col_missing:
            st.markdown(f"**Missing required skills ({len(candidate.missing_skills)})**")
            if candidate.missing_skills:
                st.write(", ".join(candidate.missing_skills))
            elif not summary.required_skills:
                st.caption("No required skills were provided for this run.")
            else:
                st.caption("All required skills were matched in the extracted text.")

        st.markdown(
            f"**Additional taxonomy skills detected ({len(candidate.additional_skills)})**"
        )
        if candidate.additional_skills:
            st.caption(", ".join(candidate.additional_skills))
        else:
            st.caption("No additional built-in taxonomy skills were detected.")

        with st.expander("View extracted text for this candidate"):
            text_mode = st.segmented_control(
                "Text view",
                options=["Cleaned text", "Raw extracted text"],
                default="Cleaned text",
                key=f"detail_text_mode_{candidate.candidate_id}",
            )
            display_text = (
                candidate.cleaned_text
                if text_mode != "Raw extracted text"
                else candidate.raw_text
            )
            st.text_area(
                "Extracted resume text",
                value=display_text,
                height=320,
                disabled=True,
                key=f"detail_text_area_{candidate.candidate_id}",
            )

with inspect_tab:
    if not active_resumes:
        st.info("Upload resumes (or load the synthetic demo) to inspect parsed text before scoring.")
    else:
        st.markdown(
            "Review parsing quality and extracted text below **before** relying on ranking scores. "
            "Complex multi-column PDFs, tables, or scanned images can lose text."
        )
        st.dataframe(
            _build_parsing_table(active_resumes),
            hide_index=True,
            alt="Parsing status summary for every uploaded resume file",
        )

        inspect_labels = [
            f"{idx + 1}. {item.filename} ({item.status.upper()}, {item.word_count} words)"
            for idx, item in enumerate(active_resumes)
        ]
        chosen_idx = st.selectbox(
            "Choose a file to inspect",
            options=list(range(len(active_resumes))),
            format_func=lambda idx: inspect_labels[idx],
            key="inspect_file_select",
        )
        chosen = active_resumes[chosen_idx]
        if chosen.error_message:
            st.error(chosen.error_message)
        for warning in chosen.warnings:
            st.warning(warning)

        if chosen.cleaned_text or chosen.raw_text:
            inspect_mode = st.segmented_control(
                "Version",
                options=["Cleaned text", "Raw extracted text"],
                default="Cleaned text",
                key="inspect_text_mode",
            )
            text_value = (
                chosen.cleaned_text
                if inspect_mode != "Raw extracted text"
                else chosen.raw_text
            )
            st.text_area(
                f"Extracted text from {chosen.filename}",
                value=text_value,
                height=360,
                disabled=True,
                key="inspect_text_area",
            )

with method_tab:
    st.subheader("How the screening score works")
    st.markdown(
        """
1. **Text extraction and conservative cleaning (`src/parser.py`)**
   - Reads **PDF** (`pypdf`), **DOCX** (`python-docx`, including paragraphs and table cells), and **TXT** (`utf-8-sig`, `utf-8`, `cp1252`, `latin-1`).
   - Normalizes Unicode, joins hyphenated line breaks, strips invisible control characters, and collapses excess whitespace while preserving technical tokens such as `C++`, `C#`, `.NET`, `Node.js`, and `CI/CD`.
   - Scanned/image-only PDFs are not OCR-processed; they are flagged clearly as empty or low-text.

2. **Explicit skill matching (`src/skills.py`)**
   - Matches each required skill against the cleaned resume text using boundary-safe regex patterns and a transparent canonical skill taxonomy with aliases (for example, `sklearn` → `Scikit-Learn`, `postgres` → `PostgreSQL`, `k8s` → `Kubernetes`).
   - Custom skills entered by the reviewer are matched safely as literal terms.
   - Skill coverage is:
     $$S_{\\text{skill}} = \\frac{|\\text{Matched required skills}|}{|\\text{Required skills}|}$$

3. **TF-IDF cosine similarity (`src/scoring.py`)**
   - Fits a `TfidfVectorizer` (unigrams and bigrams, English stop words removed, sublinear TF, tech-token-preserving pattern) on the job description plus all scorable resumes in the current run.
   - Computes cosine similarity between the job description vector and each resume vector ($S_{\\text{tfidf}} \\in [0, 1]$).

4. **Combined ranking score (0–100)**
   - Default weights are **60% required skill coverage** and **40% TF-IDF cosine similarity** (adjustable in the sidebar):
     $$\\text{Combined Score} = 100 \\times \\left(w_{\\text{skill}} \\cdot S_{\\text{skill}} + w_{\\text{text}} \\cdot S_{\\text{tfidf}}\\right)$$
   - If no required skills are entered, ranking falls back to 100% TF-IDF similarity. If no job description is entered, ranking falls back to 100% required skill coverage.
   - Ties break deterministically by: combined score, matched skill count, TF-IDF similarity, then alphabetical filename.
        """
    )

    st.subheader("Responsible use, safeguards, and limitations")
    st.markdown(
        """
- **Decision-support only**: This application assists human reviewers; it is **not** an automated hiring, rejection, or selection system.
- **No protected characteristics**: It does not use, extract, or infer gender, age, race, ethnicity, nationality, religion, disability, marital status, or photos.
- **Scores do not predict job performance**: Similarity and keyword overlap reflect text alignment with the **supplied** job description and required skill list only.
- **No fabricated benchmarks**: This is an unsupervised/rule-based screening tool. No labeled hiring dataset or claimed real-world accuracy metrics are attached.
- **Important technical limitations**:
  - Keyword matching can miss equivalent phrasing not listed in the taxonomy or count negated mentions (e.g., *"no experience with Docker"*).
  - TF-IDF similarity depends on the current batch of resumes and can reward longer or terminology-heavy wording.
  - Complex PDFs (multi-column layouts, graphics, scanned images) may fail to extract cleanly — always check the **Inspect extracted text** tab.
  - Resume filenames may contain candidate names, so review anonymously if your hiring process requires blind screening.
        """
    )
