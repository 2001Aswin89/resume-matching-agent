from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from src.retrieval.vector_store import VectorStore


@tool
def search_resumes(
    query: str,
    top_k: int = 10,
) -> list[dict]:
    """
    Search the indexed resume collection for candidates relevant
    to a job description or search query.

    Results are deduplicated at the candidate level because
    ChromaDB stores multiple chunks per resume.

    Args:
        query: Job description, skills, experience requirements,
            or natural-language candidate search criteria.
        top_k: Maximum number of unique candidates to return.

    Returns:
        A list of candidate dictionaries containing:
            - id
            - name
            - snippet
            - similarity_score
            - skills
            - experience_years
            - education
            - filename
            - source_path
    """
    if not query.strip():
        return []

    store = VectorStore()

    # Retrieve more chunks than candidates because each resume
    # contributes multiple chunks.
    chunk_results = store.query(
        query,
        n_results=max(top_k * 5, 30),
    )

    candidates: dict[str, dict[str, Any]] = {}

    for result in chunk_results:
        metadata = result.get("metadata") or {}

        filename = metadata.get("filename", "")
        candidate_id = Path(filename).stem if filename else None

        if not candidate_id:
            continue

        distance = float(result.get("distance", 1.0))

        # Chroma cosine distance: lower is better.
        similarity_score = max(0.0, 1.0 - distance)

        candidate = candidates.get(candidate_id)

        if candidate is None:
            candidate = {
                "id": candidate_id,
                "name": metadata.get(
                    "candidate_name",
                    candidate_id,
                ),
                "snippet": result.get("text", ""),
                "similarity_score": similarity_score,
                "skills": (
                    metadata.get("candidate_skills", "")
                    .split(", ")
                    if metadata.get("candidate_skills")
                    else []
                ),
                "experience_years": metadata.get(
                    "experience_years",
                    0.0,
                ),
                "education": (
                    [metadata["education"]]
                    if metadata.get("education")
                    else []
                ),
                "filename": filename,
                "source_path": metadata.get(
                    "source_path",
                    "",
                ),
            }

            candidates[candidate_id] = candidate

        else:
            # Keep the strongest matching chunk for the candidate.
            if similarity_score > candidate["similarity_score"]:
                candidate["similarity_score"] = similarity_score
                candidate["snippet"] = result.get(
                    "text",
                    candidate["snippet"],
                )

    results = sorted(
        candidates.values(),
        key=lambda candidate: candidate["similarity_score"],
        reverse=True,
    )

    return results[:top_k]