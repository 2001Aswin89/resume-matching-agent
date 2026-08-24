from dataclasses import dataclass
from pathlib import Path
import re

from src.ingestion.loaders import ResumeDocument


@dataclass
class ResumeChunk:
    chunk_id: str
    text: str
    metadata: dict


SECTION_NAMES = {
    "summary",
    "objective",
    "profile",
    "skills",
    "technical skills",
    "experience",
    "work experience",
    "professional experience",
    "education",
    "projects",
    "certifications",
}


def _normalise_section_name(value: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", value.lower()).strip()


def _is_section_heading(line: str) -> bool:
    cleaned = _normalise_section_name(line)

    if cleaned in SECTION_NAMES:
        return True

    # Handles headings such as:
    # "SKILLS:"
    # "Experience -"
    cleaned_without_punctuation = re.sub(r"[:\-]+$", "", cleaned).strip()

    return cleaned_without_punctuation in SECTION_NAMES


def _split_into_sections(text: str) -> list[tuple[str, str]]:
    lines = [line.strip() for line in text.splitlines()]

    sections = []
    current_section = "general"
    current_lines = []

    for line in lines:
        if not line:
            continue

        if _is_section_heading(line):
            if current_lines:
                sections.append(
                    (current_section, "\n".join(current_lines).strip())
                )

            current_section = _normalise_section_name(line).rstrip(":")
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        sections.append(
            (current_section, "\n".join(current_lines).strip())
        )

    return [
        (section, content)
        for section, content in sections
        if content
    ]


def _split_large_text(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    words = text.split()
    chunks = []
    current_words = []
    current_length = 0

    for word in words:
        additional_length = len(word) + (1 if current_words else 0)

        if current_words and current_length + additional_length > max_chars:
            chunks.append(" ".join(current_words))
            current_words = []
            current_length = 0

        current_words.append(word)
        current_length += additional_length

    if current_words:
        chunks.append(" ".join(current_words))

    return chunks


def chunk_resume(
    document: ResumeDocument,
    max_chars: int = 1200,
) -> list[ResumeChunk]:
    """
    Convert one resume document into section-aware chunks.
    """
    sections = _split_into_sections(document.raw_text)

    chunks = []

    for section_name, section_text in sections:
        section_chunks = _split_large_text(section_text, max_chars)

        for index, chunk_text in enumerate(section_chunks):
            chunk_id = (
                f"{Path(document.filename).stem}"
                f"_{section_name.replace(' ', '_')}_{index}"
            )

            chunks.append(
                ResumeChunk(
                    chunk_id=chunk_id,
                    text=chunk_text,
                    metadata={
                        "filename": document.filename,
                        "source_path": document.path,
                        "section": section_name,
                        "chunk_index": index,
                    },
                )
            )

    return chunks