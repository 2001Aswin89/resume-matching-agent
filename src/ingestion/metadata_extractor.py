import re

from src.ingestion.loaders import ResumeDocument


COMMON_SKILLS = {
    "python",
    "javascript",
    "typescript",
    "java",
    "c++",
    "c#",
    "react",
    "react.js",
    "node.js",
    "node",
    "express",
    "django",
    "fastapi",
    "flask",
    "postgresql",
    "postgres",
    "mysql",
    "mongodb",
    "redis",
    "docker",
    "kubernetes",
    "aws",
    "azure",
    "gcp",
    "git",
    "github",
    "linux",
    "html",
    "css",
    "tailwind",
    "next.js",
    "nextjs",
    "sql",
}


def extract_name(text: str, filename: str) -> str:
    """
    Extract a likely candidate name from the first non-empty line.

    Falls back to the filename when the first line does not look
    like a person's name.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    if lines:
        first_line = lines[0]

        if (
            len(first_line.split()) <= 5
            and not any(char.isdigit() for char in first_line)
            and "@" not in first_line
            and "http" not in first_line.lower()
        ):
            return first_line

    return filename.rsplit(".", 1)[0]


def extract_skills(text: str) -> list[str]:
    """Extract skills using a controlled vocabulary."""
    normalized = text.lower()
    found = []

    for skill in COMMON_SKILLS:
        pattern = rf"(?<!\w){re.escape(skill.lower())}(?!\w)"

        if re.search(pattern, normalized):
            found.append(skill)

    return sorted(found)


def extract_experience_years(text: str) -> float:
    """
    Extract the largest explicit years-of-experience value.

    Examples:
        '3 years experience' -> 3
        '5+ years' -> 5
        '2.5 years' -> 2.5
    """
    patterns = [
        r"(\d+(?:\.\d+)?)\s*\+?\s*years?\s+(?:of\s+)?experience",
        r"(\d+(?:\.\d+)?)\s*\+?\s*years?",
    ]

    values = []

    for pattern in patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            values.append(float(match.group(1)))

    return max(values, default=0.0)


def extract_education(text: str) -> list[str]:
    """Extract common degree mentions."""
    education_patterns = [
        r"\bB\.?\s*Tech\b[^.\n]*",
        r"\bB\.?\s*E\b[^.\n]*",
        r"\bBachelor(?:'s)?[^.\n]*",
        r"\bM\.?\s*Tech\b[^.\n]*",
        r"\bM\.?\s*E\b[^.\n]*",
        r"\bMaster(?:'s)?[^.\n]*",
        r"\bMBA\b[^.\n]*",
        r"\bBCA\b[^.\n]*",
        r"\bMCA\b[^.\n]*",
    ]

    results = []

    for pattern in education_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)

        for match in matches:
            value = match.strip()

            if value not in results:
                results.append(value)

    return results


def extract_metadata(document: ResumeDocument) -> dict:
    """Extract structured candidate metadata from a resume."""
    return {
        "name": extract_name(document.raw_text, document.filename),
        "skills": extract_skills(document.raw_text),
        "experience_years": extract_experience_years(document.raw_text),
        "education": extract_education(document.raw_text),
        "filename": document.filename,
        "source_path": document.path,
    }