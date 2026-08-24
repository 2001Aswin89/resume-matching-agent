from pathlib import Path

from src.ingestion.chunking import chunk_resume
from src.ingestion.loaders import load_documents
from src.ingestion.metadata_extractor import extract_metadata
from src.retrieval.vector_store import VectorStore


def ingest_resumes(
    resumes_dir: str | Path = "data/resumes",
    vector_store: VectorStore | None = None,
) -> dict:
    """
    Load, chunk, extract metadata, and index resumes.
    """
    documents = load_documents(resumes_dir)

    if not documents:
        return {
            "documents": 0,
            "chunks": 0,
            "candidates": [],
        }

    store = vector_store or VectorStore()

    all_chunks = []
    candidates = []

    for document in documents:
        metadata = extract_metadata(document)

        candidates.append(metadata)

        chunks = chunk_resume(document)

        for chunk in chunks:
            chunk.metadata.update(
                {
                    "candidate_name": metadata["name"],
                    "candidate_skills": ", ".join(metadata["skills"]),
                    "experience_years": metadata["experience_years"],
                    "education": ", ".join(metadata["education"]),
                }
            )

        all_chunks.extend(chunks)

    store.add_chunks(all_chunks)

    return {
        "documents": len(documents),
        "chunks": len(all_chunks),
        "candidates": candidates,
    }