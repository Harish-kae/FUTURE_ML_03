"""Explainable TF-IDF cosine similarity + required-skill candidate ranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.parser import ParsedResume, clean_text
from src.skills import extract_known_skills, match_skills, parse_skill_list


DEFAULT_SKILL_WEIGHT = 0.60
DEFAULT_TEXT_WEIGHT = 0.40

# Keeps technical tokens such as C++, C#, .NET, Node.js, scikit-learn, and CI/CD.
TOKEN_PATTERN = r"(?u)(?:\.net|[A-Za-z0-9][A-Za-z0-9+#._/-]*)"


@dataclass(frozen=True)
class CandidateResult:
    """Explainable screening output for a single successfully parsed resume."""

    rank: int
    candidate_id: str
    filename: str
    file_type: str
    combined_score: float  # 0 to 100
    skill_coverage: Optional[float]  # 0 to 1, or None if no required skills provided
    text_similarity: float  # 0 to 1
    skill_contribution: float  # points contributed to combined_score (0 to 100)
    text_contribution: float  # points contributed to combined_score (0 to 100)
    matched_skills: Tuple[str, ...]
    missing_skills: Tuple[str, ...]
    additional_skills: Tuple[str, ...]
    word_count: int
    page_count: Optional[int]
    warnings: Tuple[str, ...]
    cleaned_text: str
    raw_text: str


@dataclass(frozen=True)
class ScreeningSummary:
    """Full output of a screening run, including effective weights and notes."""

    results: List[CandidateResult]
    skipped_resumes: List[ParsedResume]
    required_skills: Tuple[str, ...]
    effective_skill_weight: float
    effective_text_weight: float
    notes: List[str] = field(default_factory=list)


def normalize_weights(
    skill_weight: float = DEFAULT_SKILL_WEIGHT,
    text_weight: float = DEFAULT_TEXT_WEIGHT,
    has_required_skills: bool = True,
    has_job_description: bool = True,
) -> Tuple[float, float, List[str]]:
    """Validate and normalize component weights to sum to 1.0."""
    notes: List[str] = []
    if skill_weight < 0 or text_weight < 0:
        raise ValueError("Scoring weights cannot be negative.")
    if skill_weight == 0 and text_weight == 0:
        raise ValueError("At least one scoring weight must be greater than zero.")

    if not has_required_skills and not has_job_description:
        raise ValueError("Provide a job description, required skills, or both.")

    if not has_required_skills:
        notes.append(
            "No required skills were supplied; ranking uses TF-IDF text similarity only (100%)."
        )
        return 0.0, 1.0, notes

    if not has_job_description:
        notes.append(
            "No job description text was supplied; ranking uses required skill coverage only (100%)."
        )
        return 1.0, 0.0, notes

    total = skill_weight + text_weight
    return skill_weight / total, text_weight / total, notes


def compute_tfidf_similarities(
    job_description: str,
    resume_texts: Sequence[str],
) -> Tuple[List[float], Optional[str]]:
    """Compute cosine similarity between a job description and each resume."""
    if not resume_texts:
        return [], None

    cleaned_jd = clean_text(job_description)
    if not cleaned_jd:
        return [0.0] * len(resume_texts), None

    corpus = [cleaned_jd] + [clean_text(text) for text in resume_texts]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        token_pattern=TOKEN_PATTERN,
        sublinear_tf=True,
    )
    try:
        matrix = vectorizer.fit_transform(corpus)
    except ValueError:
        return (
            [0.0] * len(resume_texts),
            "Could not build TF-IDF features (text may contain only stop words or punctuation).",
        )

    similarities = cosine_similarity(matrix[0:1], matrix[1:]).ravel()
    clipped = [float(np.clip(value, 0.0, 1.0)) for value in similarities]
    return clipped, None


def screen_candidates(
    job_description: str,
    required_skills: Sequence[str],
    parsed_resumes: Sequence[ParsedResume],
    skill_weight: float = DEFAULT_SKILL_WEIGHT,
    text_weight: float = DEFAULT_TEXT_WEIGHT,
) -> ScreeningSummary:
    """Rank parsed resumes using transparent TF-IDF similarity and skill coverage."""
    cleaned_jd = clean_text(job_description)
    normalized_required = tuple(parse_skill_list("\n".join(required_skills)))

    eff_skill_w, eff_text_w, notes = normalize_weights(
        skill_weight=skill_weight,
        text_weight=text_weight,
        has_required_skills=bool(normalized_required),
        has_job_description=bool(cleaned_jd),
    )

    valid_resumes: List[ParsedResume] = []
    skipped_resumes: List[ParsedResume] = []
    for resume in parsed_resumes:
        if resume.status == "ok" and resume.cleaned_text.strip():
            valid_resumes.append(resume)
        else:
            skipped_resumes.append(resume)

    if skipped_resumes:
        notes.append(
            f"{len(skipped_resumes)} file(s) could not be scored and are listed under parsing issues."
        )

    if not valid_resumes:
        return ScreeningSummary(
            results=[],
            skipped_resumes=skipped_resumes,
            required_skills=normalized_required,
            effective_skill_weight=eff_skill_w,
            effective_text_weight=eff_text_w,
            notes=notes,
        )

    if eff_text_w > 0:
        similarities, tfidf_warning = compute_tfidf_similarities(
            cleaned_jd, [resume.cleaned_text for resume in valid_resumes]
        )
        if tfidf_warning:
            notes.append(tfidf_warning)
    else:
        similarities = [0.0] * len(valid_resumes)

    required_lower = {skill.lower() for skill in normalized_required}
    unsorted_results: List[CandidateResult] = []
    for index, (resume, similarity) in enumerate(zip(valid_resumes, similarities), start=1):
        skill_result = match_skills(resume.cleaned_text, normalized_required)
        detected_taxonomy = extract_known_skills(resume.cleaned_text)
        additional_skills = tuple(
            skill for skill in detected_taxonomy if skill.lower() not in required_lower
        )

        skill_score = skill_result.coverage if skill_result.coverage is not None else 0.0
        skill_points = 100.0 * eff_skill_w * skill_score
        text_points = 100.0 * eff_text_w * similarity
        combined = float(np.clip(skill_points + text_points, 0.0, 100.0))

        unsorted_results.append(
            CandidateResult(
                rank=0,
                candidate_id=f"{index}:{resume.filename}",
                filename=resume.filename,
                file_type=resume.file_type,
                combined_score=round(combined, 2),
                skill_coverage=skill_result.coverage,
                text_similarity=round(similarity, 4),
                skill_contribution=round(skill_points, 2),
                text_contribution=round(text_points, 2),
                matched_skills=skill_result.matched_skills,
                missing_skills=skill_result.missing_skills,
                additional_skills=additional_skills,
                word_count=resume.word_count,
                page_count=resume.page_count,
                warnings=tuple(resume.warnings),
                cleaned_text=resume.cleaned_text,
                raw_text=resume.raw_text,
            )
        )

    # Deterministic tie-breaking: score, matched count, similarity, filename.
    sorted_results = sorted(
        unsorted_results,
        key=lambda item: (
            -item.combined_score,
            -len(item.matched_skills),
            -item.text_similarity,
            item.filename.lower(),
        ),
    )

    ranked_results = [
        CandidateResult(
            rank=rank,
            candidate_id=item.candidate_id,
            filename=item.filename,
            file_type=item.file_type,
            combined_score=item.combined_score,
            skill_coverage=item.skill_coverage,
            text_similarity=item.text_similarity,
            skill_contribution=item.skill_contribution,
            text_contribution=item.text_contribution,
            matched_skills=item.matched_skills,
            missing_skills=item.missing_skills,
            additional_skills=item.additional_skills,
            word_count=item.word_count,
            page_count=item.page_count,
            warnings=item.warnings,
            cleaned_text=item.cleaned_text,
            raw_text=item.raw_text,
        )
        for rank, item in enumerate(sorted_results, start=1)
    ]

    return ScreeningSummary(
        results=ranked_results,
        skipped_resumes=skipped_resumes,
        required_skills=normalized_required,
        effective_skill_weight=eff_skill_w,
        effective_text_weight=eff_text_w,
        notes=notes,
    )
