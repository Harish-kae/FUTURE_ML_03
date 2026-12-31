"""Resume file parsing (PDF, DOCX, TXT) and conservative text cleaning."""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
import re
import unicodedata
from typing import List, Optional, Tuple
import zipfile

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from pypdf import PdfReader
from pypdf.errors import PdfReadError


SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt")
DEFAULT_MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB
SHORT_PDF_WORD_THRESHOLD = 15

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_HYPHEN_LINEBREAK_RE = re.compile(r"([A-Za-z])-\s*\n\s*([A-Za-z])")
_BULLET_RE = re.compile(r"[\u2022\u2023\u25e6\u2043\u2219\u25aa\u25cf\uf0b7]")
_INLINE_WHITESPACE_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass
class ParsedResume:
    """Structured result of extracting and cleaning text from one resume file."""

    filename: str
    file_type: str
    raw_text: str
    cleaned_text: str
    status: str  # "ok", "empty", "unsupported", "error"
    error_message: Optional[str] = None
    page_count: Optional[int] = None
    word_count: int = 0
    char_count: int = 0
    warnings: List[str] = field(default_factory=list)


def clean_text(text: str) -> str:
    """Clean extracted text conservatively while preserving technical tokens.

    Preserves symbols such as C++, C#, .NET, Node.js, and CI/CD and keeps
    line breaks so reviewers can inspect extracted text comfortably.
    """
    if not text:
        return ""

    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\u00a0", " ")
    normalized = _ZERO_WIDTH_RE.sub("", normalized)
    normalized = _CONTROL_CHARS_RE.sub(" ", normalized)
    normalized = _HYPHEN_LINEBREAK_RE.sub(r"\1\2", normalized)
    normalized = _BULLET_RE.sub(" ", normalized)

    cleaned_lines = [
        _INLINE_WHITESPACE_RE.sub(" ", line).strip()
        for line in normalized.split("\n")
    ]
    joined = "\n".join(cleaned_lines)
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    return joined.strip()


def count_words(text: str) -> int:
    """Count word-like tokens in text."""
    if not text:
        return 0
    return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9+#._/-]*", text))


def _decode_txt_bytes(data: bytes) -> Tuple[str, Optional[str]]:
    """Decode plain-text bytes with UTF-8 first, then Windows/Latin-1 fallbacks."""
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            return data.decode(encoding), None
        except UnicodeDecodeError:
            continue

    for encoding in ("cp1252", "latin-1"):
        try:
            decoded = data.decode(encoding)
            return decoded, f"Decoded using fallback encoding ({encoding})."
        except UnicodeDecodeError:
            continue

    return (
        data.decode("utf-8", errors="replace"),
        "File contained invalid characters; replacement characters were inserted.",
    )


def _extract_pdf_text(data: bytes) -> Tuple[str, int, List[str]]:
    """Extract text page by page from PDF bytes."""
    warnings: List[str] = []
    reader = PdfReader(BytesIO(data))

    if reader.is_encrypted:
        try:
            decrypt_result = reader.decrypt("")
        except Exception as error:  # pragma: no cover - pypdf backend variance
            raise ValueError("PDF is password-protected and cannot be read.") from error
        if not decrypt_result:
            raise ValueError("PDF is password-protected and cannot be read.")
        warnings.append("PDF was encrypted with an empty password and unlocked.")

    page_count = len(reader.pages)
    if page_count == 0:
        raise ValueError("PDF contains no pages.")

    page_texts: List[str] = []
    empty_pages = 0
    for index, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as error:
            empty_pages += 1
            warnings.append(f"Could not extract text from page {index}: {error}")
            continue

        if not text.strip():
            empty_pages += 1
        else:
            page_texts.append(text)

    if empty_pages and page_texts:
        warnings.append(
            f"{empty_pages} of {page_count} page(s) contained no extractable text."
        )

    return "\n\n".join(page_texts), page_count, warnings


def _extract_docx_text(data: bytes) -> Tuple[str, List[str]]:
    """Extract paragraph and table text from DOCX bytes."""
    warnings: List[str] = []
    document = Document(BytesIO(data))

    chunks: List[str] = []
    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            chunks.append(paragraph.text)

    table_lines: List[str] = []
    for table in document.tables:
        for row in table.rows:
            seen_cells = set()
            row_values: List[str] = []
            for cell in row.cells:
                cell_id = id(cell._tc)
                if cell_id in seen_cells:
                    continue
                seen_cells.add(cell_id)
                cell_text = " ".join(
                    p.text.strip() for p in cell.paragraphs if p.text.strip()
                )
                if cell_text:
                    row_values.append(cell_text)
            if row_values:
                table_lines.append(" | ".join(row_values))

    if table_lines:
        chunks.extend(table_lines)
        warnings.append(
            "Text inside DOCX tables was extracted; verify layout order when inspecting."
        )

    return "\n".join(chunks), warnings


def parse_resume_bytes(
    filename: str,
    data: bytes,
    max_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> ParsedResume:
    """Parse uploaded resume bytes into a structured ParsedResume object."""
    safe_name = Path(filename).name if filename else "unnamed_file"
    extension = Path(safe_name).suffix.lower()
    file_type = extension.lstrip(".") if extension in SUPPORTED_EXTENSIONS else "unknown"

    if extension not in SUPPORTED_EXTENSIONS:
        return ParsedResume(
            filename=safe_name,
            file_type=file_type,
            raw_text="",
            cleaned_text="",
            status="unsupported",
            error_message=(
                f"Unsupported file type '{extension or 'none'}'. "
                "Upload PDF, DOCX, or TXT files."
            ),
        )

    if not data:
        return ParsedResume(
            filename=safe_name,
            file_type=file_type,
            raw_text="",
            cleaned_text="",
            status="empty",
            error_message="Uploaded file is empty (0 bytes).",
        )

    if len(data) > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        return ParsedResume(
            filename=safe_name,
            file_type=file_type,
            raw_text="",
            cleaned_text="",
            status="error",
            error_message=f"File exceeds the {limit_mb:.0f} MB size limit.",
        )

    warnings: List[str] = []
    page_count: Optional[int] = None
    try:
        if extension == ".txt":
            raw_text, decode_warning = _decode_txt_bytes(data)
            if decode_warning:
                warnings.append(decode_warning)
        elif extension == ".pdf":
            raw_text, page_count, warnings = _extract_pdf_text(data)
        else:  # .docx
            raw_text, warnings = _extract_docx_text(data)
    except (PdfReadError, PackageNotFoundError, zipfile.BadZipFile, ValueError, OSError) as error:
        return ParsedResume(
            filename=safe_name,
            file_type=file_type,
            raw_text="",
            cleaned_text="",
            status="error",
            error_message=f"Could not read {file_type.upper()} file: {error}",
            page_count=page_count,
            warnings=warnings,
        )
    except Exception as error:  # pragma: no cover - defensive fallback for malformed docs
        return ParsedResume(
            filename=safe_name,
            file_type=file_type,
            raw_text="",
            cleaned_text="",
            status="error",
            error_message=f"Unexpected error reading {file_type.upper()} file: {error}",
            page_count=page_count,
            warnings=warnings,
        )

    cleaned = clean_text(raw_text)
    words = count_words(cleaned)
    chars = len(cleaned)

    if words == 0:
        hint = (
            " This PDF may be scanned or image-based (OCR is not performed)."
            if extension == ".pdf"
            else ""
        )
        return ParsedResume(
            filename=safe_name,
            file_type=file_type,
            raw_text=raw_text,
            cleaned_text="",
            status="empty",
            error_message=f"No readable text was extracted from this file.{hint}",
            page_count=page_count,
            word_count=0,
            char_count=0,
            warnings=warnings,
        )

    if extension == ".pdf" and words < SHORT_PDF_WORD_THRESHOLD:
        warnings.append(
            f"Only {words} word(s) extracted. Check whether this PDF is scanned or uses non-standard fonts."
        )

    return ParsedResume(
        filename=safe_name,
        file_type=file_type,
        raw_text=raw_text,
        cleaned_text=cleaned,
        status="ok",
        page_count=page_count,
        word_count=words,
        char_count=chars,
        warnings=warnings,
    )
