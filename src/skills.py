"""Transparent skill taxonomy and boundary-safe skill matching."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Optional, Pattern, Sequence, Tuple


@dataclass(frozen=True)
class SkillDefinition:
    """One canonical skill with its display category and matching aliases."""

    category: str
    aliases: Tuple[str, ...]
    case_sensitive: bool = False


# Transparent, editable taxonomy. Aliases handle common abbreviations while
# avoiding overly broad single-letter matches (e.g., bare "C" or "Go").
SKILL_TAXONOMY: Dict[str, SkillDefinition] = {
    # Programming
    "Python": SkillDefinition("Programming", ("python", "python3")),
    "SQL": SkillDefinition("Programming", ("sql", "structured query language")),
    "R": SkillDefinition(
        "Programming",
        ("R", "R programming", "R language"),
        case_sensitive=True,
    ),
    "Java": SkillDefinition("Programming", ("java",)),
    "JavaScript": SkillDefinition("Programming", ("javascript", "js")),
    "TypeScript": SkillDefinition("Programming", ("typescript", "ts")),
    "C++": SkillDefinition("Programming", ("c++", "cpp")),
    "C#": SkillDefinition("Programming", ("c#", "csharp")),
    "C Programming": SkillDefinition("Programming", ("c programming", "c language")),
    "Go": SkillDefinition("Programming", ("golang", "go language", "go programming")),
    "Bash/Shell": SkillDefinition("Programming", ("bash", "shell scripting", "shell")),
    "Scala": SkillDefinition("Programming", ("scala",)),
    # Data & Analytics
    "Pandas": SkillDefinition("Data & Analytics", ("pandas",)),
    "NumPy": SkillDefinition("Data & Analytics", ("numpy",)),
    "SciPy": SkillDefinition("Data & Analytics", ("scipy",)),
    "Data Analysis": SkillDefinition(
        "Data & Analytics", ("data analysis", "data analytics")
    ),
    "Data Visualization": SkillDefinition(
        "Data & Analytics", ("data visualization", "data visualisation")
    ),
    "Statistics": SkillDefinition(
        "Data & Analytics",
        ("statistics", "statistical analysis", "statistical modeling", "probability"),
    ),
    "A/B Testing": SkillDefinition(
        "Data & Analytics", ("a/b testing", "ab testing", "experimentation")
    ),
    "Excel": SkillDefinition("Data & Analytics", ("excel", "microsoft excel")),
    "Tableau": SkillDefinition("Data & Analytics", ("tableau",)),
    "Power BI": SkillDefinition("Data & Analytics", ("power bi", "powerbi")),
    "Matplotlib": SkillDefinition("Data & Analytics", ("matplotlib",)),
    "Seaborn": SkillDefinition("Data & Analytics", ("seaborn",)),
    "Plotly": SkillDefinition("Data & Analytics", ("plotly",)),
    "ETL": SkillDefinition("Data & Analytics", ("etl", "elt", "data pipeline", "data pipelines")),
    "Apache Spark": SkillDefinition("Data & Analytics", ("apache spark", "pyspark", "spark")),
    "Airflow": SkillDefinition("Data & Analytics", ("apache airflow", "airflow")),
    # Machine Learning & AI
    "Machine Learning": SkillDefinition(
        "Machine Learning & AI", ("machine learning", "ml")
    ),
    "Deep Learning": SkillDefinition("Machine Learning & AI", ("deep learning",)),
    "Scikit-Learn": SkillDefinition(
        "Machine Learning & AI", ("scikit-learn", "scikit learn", "sklearn")
    ),
    "TensorFlow": SkillDefinition("Machine Learning & AI", ("tensorflow",)),
    "PyTorch": SkillDefinition("Machine Learning & AI", ("pytorch",)),
    "Keras": SkillDefinition("Machine Learning & AI", ("keras",)),
    "XGBoost": SkillDefinition("Machine Learning & AI", ("xgboost",)),
    "LightGBM": SkillDefinition("Machine Learning & AI", ("lightgbm",)),
    "NLP": SkillDefinition(
        "Machine Learning & AI",
        ("nlp", "natural language processing"),
    ),
    "Computer Vision": SkillDefinition("Machine Learning & AI", ("computer vision",)),
    "Feature Engineering": SkillDefinition(
        "Machine Learning & AI", ("feature engineering",)
    ),
    "Model Evaluation": SkillDefinition(
        "Machine Learning & AI",
        ("model evaluation", "cross-validation", "cross validation"),
    ),
    "MLOps": SkillDefinition("Machine Learning & AI", ("mlops", "ml ops")),
    "Transformers": SkillDefinition(
        "Machine Learning & AI",
        ("transformers", "hugging face", "huggingface"),
    ),
    "LLMs": SkillDefinition(
        "Machine Learning & AI",
        ("llm", "llms", "large language model", "large language models"),
    ),
    # Databases
    "PostgreSQL": SkillDefinition("Databases", ("postgresql", "postgres")),
    "MySQL": SkillDefinition("Databases", ("mysql",)),
    "SQLite": SkillDefinition("Databases", ("sqlite",)),
    "SQL Server": SkillDefinition("Databases", ("sql server", "mssql")),
    "MongoDB": SkillDefinition("Databases", ("mongodb", "mongo")),
    "Redis": SkillDefinition("Databases", ("redis",)),
    "Snowflake": SkillDefinition("Databases", ("snowflake",)),
    "BigQuery": SkillDefinition("Databases", ("bigquery", "big query")),
    # Cloud & DevOps
    "AWS": SkillDefinition("Cloud & DevOps", ("aws", "amazon web services")),
    "Azure": SkillDefinition("Cloud & DevOps", ("azure", "microsoft azure")),
    "GCP": SkillDefinition("Cloud & DevOps", ("gcp", "google cloud", "google cloud platform")),
    "Docker": SkillDefinition("Cloud & DevOps", ("docker",)),
    "Kubernetes": SkillDefinition("Cloud & DevOps", ("kubernetes", "k8s")),
    "CI/CD": SkillDefinition("Cloud & DevOps", ("ci/cd", "ci cd", "continuous integration")),
    "Terraform": SkillDefinition("Cloud & DevOps", ("terraform",)),
    "Linux": SkillDefinition("Cloud & DevOps", ("linux", "unix")),
    "Git": SkillDefinition("Cloud & DevOps", ("git", "github", "gitlab")),
    # Web & Backend
    "FastAPI": SkillDefinition("Web & Backend", ("fastapi",)),
    "Flask": SkillDefinition("Web & Backend", ("flask",)),
    "Django": SkillDefinition("Web & Backend", ("django",)),
    "Streamlit": SkillDefinition("Web & Backend", ("streamlit",)),
    "REST APIs": SkillDefinition("Web & Backend", ("rest api", "rest apis", "restful api", "restful apis")),
    "Node.js": SkillDefinition("Web & Backend", ("node.js", "nodejs")),
    "React": SkillDefinition("Web & Backend", ("react", "reactjs", "react.js")),
    "HTML/CSS": SkillDefinition("Web & Backend", ("html/css", "html", "css")),
    ".NET": SkillDefinition("Web & Backend", (".net", "dotnet")),
    # Tools & Workflow
    "Jupyter": SkillDefinition("Tools & Workflow", ("jupyter", "jupyter notebook", "jupyter notebooks")),
    "Unit Testing": SkillDefinition("Tools & Workflow", ("unit testing", "pytest", "unittest")),
    "Agile/Scrum": SkillDefinition("Tools & Workflow", ("agile", "scrum")),
    "Jira": SkillDefinition("Tools & Workflow", ("jira",)),
    # Professional / Domain Skills
    "Communication": SkillDefinition(
        "Professional Skills",
        ("communication", "stakeholder communication", "presentation skills"),
    ),
    "Problem Solving": SkillDefinition(
        "Professional Skills", ("problem solving", "problem-solving")
    ),
    "Teamwork": SkillDefinition(
        "Professional Skills", ("teamwork", "collaboration", "cross-functional")
    ),
    "Project Management": SkillDefinition(
        "Professional Skills", ("project management",)
    ),
}


@dataclass(frozen=True)
class SkillMatchResult:
    """Skill matching outcome for one resume against a required-skills list."""

    matched_skills: Tuple[str, ...]
    missing_skills: Tuple[str, ...]
    coverage: Optional[float]


def _compile_alias_pattern(alias: str, case_sensitive: bool = False) -> Pattern[str]:
    """Compile a boundary-safe regex pattern supporting punctuation in tech names."""
    parts = [re.escape(part) for part in alias.strip().split()]
    body = r"\s+".join(parts)
    flags = 0 if case_sensitive else re.IGNORECASE

    if alias == "R":
        # Avoid matching middle initials ("R.") or compound tokens like "R&D".
        return re.compile(rf"(?<![A-Za-z0-9_.])R(?![A-Za-z0-9_.&])", flags)

    return re.compile(rf"(?<![A-Za-z0-9_]){body}(?![A-Za-z0-9_])", flags)


_TAXONOMY_PATTERNS: Dict[str, Tuple[Pattern[str], ...]] = {
    skill: tuple(
        _compile_alias_pattern(alias, definition.case_sensitive)
        for alias in definition.aliases
    )
    for skill, definition in SKILL_TAXONOMY.items()
}

_ALIAS_TO_CANONICAL: Dict[str, str] = {}
for _canonical, _definition in SKILL_TAXONOMY.items():
    _ALIAS_TO_CANONICAL[_canonical.lower()] = _canonical
    for _alias in _definition.aliases:
        _ALIAS_TO_CANONICAL[_alias.lower()] = _canonical


def canonicalize_skill_name(skill: str) -> str:
    """Map a known alias to its canonical taxonomy name, or keep custom text."""
    cleaned = " ".join(skill.strip().split())
    if not cleaned:
        return ""
    return _ALIAS_TO_CANONICAL.get(cleaned.lower(), cleaned)


def parse_skill_list(raw_text: str) -> List[str]:
    """Parse comma-, semicolon-, or newline-separated skills with deduplication."""
    if not raw_text:
        return []

    tokens = re.split(r"[,;\n]+", raw_text)
    seen = set()
    skills: List[str] = []
    for token in tokens:
        canonical = canonicalize_skill_name(token)
        if not canonical:
            continue
        key = canonical.lower()
        if key not in seen:
            seen.add(key)
            skills.append(canonical)
    return skills


def _patterns_for_skill(skill: str) -> Tuple[Pattern[str], ...]:
    """Return taxonomy alias patterns if known, otherwise a safe literal pattern."""
    canonical = canonicalize_skill_name(skill)
    if canonical in _TAXONOMY_PATTERNS:
        return _TAXONOMY_PATTERNS[canonical]
    return (_compile_alias_pattern(canonical, case_sensitive=False),)


def text_contains_skill(text: str, skill: str) -> bool:
    """Return True if a skill (or one of its known aliases) appears in text."""
    if not text or not skill.strip():
        return False
    return any(pattern.search(text) is not None for pattern in _patterns_for_skill(skill))


def extract_known_skills(text: str) -> List[str]:
    """Return all canonical taxonomy skills detected in text (preserving order)."""
    if not text:
        return []
    return [
        skill
        for skill in SKILL_TAXONOMY
        if any(pattern.search(text) is not None for pattern in _TAXONOMY_PATTERNS[skill])
    ]


def match_skills(text: str, required_skills: Sequence[str]) -> SkillMatchResult:
    """Match a text against an explicit list of required skills."""
    normalized_required = parse_skill_list("\n".join(required_skills))
    if not normalized_required:
        return SkillMatchResult(
            matched_skills=(),
            missing_skills=(),
            coverage=None,
        )

    matched = tuple(
        skill for skill in normalized_required if text_contains_skill(text, skill)
    )
    missing = tuple(
        skill for skill in normalized_required if skill not in matched
    )
    coverage = len(matched) / len(normalized_required)
    return SkillMatchResult(
        matched_skills=matched,
        missing_skills=missing,
        coverage=coverage,
    )


def taxonomy_by_category() -> Dict[str, List[str]]:
    """Group canonical taxonomy skills by display category."""
    grouped: Dict[str, List[str]] = {}
    for skill, definition in SKILL_TAXONOMY.items():
        grouped.setdefault(definition.category, []).append(skill)
    return grouped
