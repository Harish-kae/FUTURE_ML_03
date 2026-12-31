"""Unit tests for resume parsing, skill matching, and candidate ranking."""

from io import BytesIO
from pathlib import Path
import unittest

from docx import Document
from pypdf import PdfWriter

from src.parser import clean_text, parse_resume_bytes
from src.scoring import (
    compute_tfidf_similarities,
    normalize_weights,
    screen_candidates,
)
from src.skills import (
    extract_known_skills,
    match_skills,
    parse_skill_list,
    text_contains_skill,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = PROJECT_ROOT / "samples"


def _make_docx_bytes(paragraphs, table_rows=None) -> bytes:
    document = Document()
    for text in paragraphs:
        document.add_paragraph(text)
    if table_rows:
        table = document.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for row_idx, row_values in enumerate(table_rows):
            for col_idx, cell_text in enumerate(row_values):
                table.cell(row_idx, col_idx).text = cell_text
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _make_blank_pdf_bytes() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class TestParser(unittest.TestCase):
    def test_clean_text_preserves_tech_tokens_and_joins_hyphenated_lines(self):
        raw = (
            "Skills:\u00a0\u200b C++, C#, .NET, Node.js, CI/CD\r\n"
            "• Experienced in machine-\nlearning and   data\t\tanalysis.\n\n\n\nDone"
        )
        cleaned = clean_text(raw)
        self.assertIn("C++", cleaned)
        self.assertIn("C#", cleaned)
        self.assertIn(".NET", cleaned)
        self.assertIn("Node.js", cleaned)
        self.assertIn("CI/CD", cleaned)
        self.assertIn("machinelearning", cleaned)
        self.assertNotIn("\u200b", cleaned)
        self.assertNotIn("\n\n\n", cleaned)

    def test_parse_valid_txt_utf8_and_fallback_encoding(self):
        parsed_utf8 = parse_resume_bytes("alice.txt", "Python SQL Docker\n".encode("utf-8"))
        self.assertEqual(parsed_utf8.status, "ok")
        self.assertEqual(parsed_utf8.file_type, "txt")
        self.assertEqual(parsed_utf8.word_count, 3)
        self.assertEqual(parsed_utf8.warnings, [])

        parsed_cp1252 = parse_resume_bytes(
            "legacy.txt", "R\xe9sum\xe9 with Python & SQL".encode("cp1252")
        )
        self.assertEqual(parsed_cp1252.status, "ok")
        self.assertTrue(any("fallback encoding" in w for w in parsed_cp1252.warnings))

    def test_parse_docx_extracts_paragraphs_and_tables(self):
        data = _make_docx_bytes(
            ["Summary: Backend Developer experienced with FastAPI."],
            table_rows=[["Skill", "Tool"], ["Cloud", "AWS, Docker"]],
        )
        parsed = parse_resume_bytes("candidate.docx", data)
        self.assertEqual(parsed.status, "ok")
        self.assertIn("FastAPI", parsed.cleaned_text)
        self.assertIn("AWS, Docker", parsed.cleaned_text)
        self.assertTrue(any("tables" in w for w in parsed.warnings))

    def test_parse_blank_pdf_is_flagged_empty_with_ocr_hint(self):
        parsed = parse_resume_bytes("scanned.pdf", _make_blank_pdf_bytes())
        self.assertEqual(parsed.status, "empty")
        self.assertEqual(parsed.page_count, 1)
        self.assertIn("OCR", parsed.error_message or "")

    def test_parse_rejects_empty_unsupported_corrupt_and_oversized_files(self):
        empty_file = parse_resume_bytes("empty.txt", b"")
        self.assertEqual(empty_file.status, "empty")

        whitespace_file = parse_resume_bytes("blank.txt", b"   \n\t  ")
        self.assertEqual(whitespace_file.status, "empty")

        unsupported = parse_resume_bytes("resume.exe", b"binary")
        self.assertEqual(unsupported.status, "unsupported")

        corrupt_pdf = parse_resume_bytes("broken.pdf", b"not a real pdf")
        self.assertEqual(corrupt_pdf.status, "error")

        corrupt_docx = parse_resume_bytes("broken.docx", b"not a real docx zip")
        self.assertEqual(corrupt_docx.status, "error")

        oversized = parse_resume_bytes("big.txt", b"a" * 200, max_bytes=100)
        self.assertEqual(oversized.status, "error")
        self.assertIn("size limit", oversized.error_message or "")


class TestSkills(unittest.TestCase):
    def test_parse_skill_list_canonicalizes_and_deduplicates(self):
        skills = parse_skill_list("python, sklearn; PostgreSQL\npostgres, CustomSkill, k8s")
        self.assertEqual(
            skills,
            ["Python", "Scikit-Learn", "PostgreSQL", "CustomSkill", "Kubernetes"],
        )

    def test_boundary_safe_matching_handles_symbols_and_avoids_false_positives(self):
        self.assertTrue(text_contains_skill("Built APIs with C++, C#, and .NET.", "C++"))
        self.assertTrue(text_contains_skill("Built APIs with C++, C#, and .NET.", "C#"))
        self.assertTrue(text_contains_skill("Built APIs with C++, C#, and .NET.", ".NET"))
        self.assertTrue(text_contains_skill("Deployed Node.js with CI/CD.", "Node.js"))
        self.assertTrue(text_contains_skill("Deployed Node.js with CI/CD.", "CI/CD"))
        self.assertTrue(text_contains_skill("Tools: sklearn, postgres, k8s.", "Scikit-Learn"))
        self.assertTrue(text_contains_skill("Tools: sklearn, postgres, k8s.", "PostgreSQL"))
        self.assertTrue(text_contains_skill("Tools: sklearn, postgres, k8s.", "Kubernetes"))

        # Single-letter R should match the language, not initials or R&D
        self.assertTrue(text_contains_skill("Proficient in Python, R, and SQL.", "R"))
        self.assertFalse(text_contains_skill("John R. Smith works in R&D care.", "R"))

        # Common English word "go" should not trigger Go language
        self.assertFalse(text_contains_skill("Ready to go to work and grow.", "Go"))
        self.assertTrue(text_contains_skill("Backend services written in Golang.", "Go"))

    def test_match_skills_and_empty_required_list(self):
        result = match_skills(
            "Experienced with Python, SQL, and sklearn.",
            ["Python", "SQL", "Scikit-Learn", "Docker"],
        )
        self.assertEqual(result.matched_skills, ("Python", "SQL", "Scikit-Learn"))
        self.assertEqual(result.missing_skills, ("Docker",))
        self.assertAlmostEqual(result.coverage, 0.75)

        empty_result = match_skills("Python SQL", [])
        self.assertEqual(empty_result.matched_skills, ())
        self.assertEqual(empty_result.missing_skills, ())
        self.assertIsNone(empty_result.coverage)

    def test_extract_known_skills_from_text(self):
        detected = extract_known_skills("We use Python, pandas, NLP, and AWS.")
        self.assertIn("Python", detected)
        self.assertIn("Pandas", detected)
        self.assertIn("NLP", detected)
        self.assertIn("AWS", detected)


class TestScoring(unittest.TestCase):
    def test_normalize_weights_handles_fallbacks_and_validation(self):
        w_skill, w_text, notes = normalize_weights(0.6, 0.4, True, True)
        self.assertAlmostEqual(w_skill, 0.6)
        self.assertAlmostEqual(w_text, 0.4)
        self.assertEqual(notes, [])

        w_skill, w_text, notes = normalize_weights(0.6, 0.4, False, True)
        self.assertEqual((w_skill, w_text), (0.0, 1.0))
        self.assertTrue(notes)

        w_skill, w_text, notes = normalize_weights(0.6, 0.4, True, False)
        self.assertEqual((w_skill, w_text), (1.0, 0.0))
        self.assertTrue(notes)

        with self.assertRaises(ValueError):
            normalize_weights(-0.1, 0.5, True, True)
        with self.assertRaises(ValueError):
            normalize_weights(0.0, 0.0, True, True)
        with self.assertRaises(ValueError):
            normalize_weights(0.6, 0.4, False, False)

    def test_tfidf_similarity_handles_empty_vocabulary(self):
        scores, warning = compute_tfidf_similarities("the and of", ["to be or not"])
        self.assertEqual(scores, [0.0])
        self.assertIsNotNone(warning)

    def test_screen_candidates_ranks_deterministically_and_skips_bad_files(self):
        jd = "Seeking a data scientist skilled in Python, SQL, Pandas, and Scikit-Learn."
        required = ["Python", "SQL", "Pandas", "Scikit-Learn"]
        resumes = [
            parse_resume_bytes(
                "strong.txt",
                b"Data scientist using Python, SQL, Pandas, and Scikit-Learn daily.",
            ),
            parse_resume_bytes(
                "partial.txt",
                b"Analyst working with Python and SQL spreadsheets.",
            ),
            parse_resume_bytes("empty.txt", b""),
            parse_resume_bytes("bad.pdf", b"not a pdf"),
        ]

        summary = screen_candidates(jd, required, resumes, skill_weight=0.6, text_weight=0.4)
        self.assertEqual(len(summary.results), 2)
        self.assertEqual(len(summary.skipped_resumes), 2)
        self.assertEqual(summary.results[0].filename, "strong.txt")
        self.assertEqual(summary.results[0].rank, 1)
        self.assertEqual(summary.results[1].rank, 2)
        self.assertEqual(summary.results[0].missing_skills, ())
        self.assertEqual(summary.results[1].missing_skills, ("Pandas", "Scikit-Learn"))

        for item in summary.results:
            self.assertAlmostEqual(
                item.combined_score,
                item.skill_contribution + item.text_contribution,
                places=1,
            )

    def test_screen_candidates_without_required_skills_uses_tfidf_only(self):
        jd = "Python backend developer building FastAPI services with Docker"
        resumes = [
            parse_resume_bytes("backend.txt", b"Python FastAPI Docker services"),
            parse_resume_bytes("sales.txt", b"Retail store manager inventory scheduling"),
        ]
        summary = screen_candidates(jd, [], resumes)
        self.assertEqual(summary.effective_skill_weight, 0.0)
        self.assertEqual(summary.effective_text_weight, 1.0)
        self.assertIsNone(summary.results[0].skill_coverage)
        self.assertEqual(summary.results[0].filename, "backend.txt")

    def test_screen_candidates_without_jd_uses_skill_coverage_only(self):
        resumes = [
            parse_resume_bytes("a.txt", b"Python SQL Docker"),
            parse_resume_bytes("b.txt", b"Python"),
        ]
        summary = screen_candidates("", ["Python", "SQL", "Docker"], resumes)
        self.assertEqual(summary.effective_skill_weight, 1.0)
        self.assertEqual(summary.effective_text_weight, 0.0)
        self.assertEqual(summary.results[0].combined_score, 100.0)
        self.assertAlmostEqual(summary.results[1].combined_score, 33.33, places=2)

    def test_synthetic_demo_files_parse_and_rank_end_to_end(self):
        jd = (SAMPLES_DIR / "job_description_data_scientist.txt").read_text(encoding="utf-8")
        sample_resumes = [
            parse_resume_bytes(path.name, path.read_bytes())
            for path in sorted(SAMPLES_DIR.glob("sample_candidate_*.txt"))
        ]
        self.assertEqual(len(sample_resumes), 3)
        self.assertTrue(all(item.status == "ok" for item in sample_resumes))

        required = [
            "Python",
            "SQL",
            "Pandas",
            "Scikit-Learn",
            "Machine Learning",
            "Statistics",
            "Data Visualization",
            "Git",
            "Docker",
            "Communication",
        ]
        summary = screen_candidates(jd, required, sample_resumes)
        self.assertEqual(summary.results[0].filename, "sample_candidate_a_strong.txt")
        self.assertGreater(
            summary.results[0].combined_score,
            summary.results[1].combined_score,
        )


if __name__ == "__main__":
    unittest.main()
