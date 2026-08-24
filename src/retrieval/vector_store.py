from pathlib import Path
from typing import Any

import chromadb

from src.ingestion.chunking import ResumeChunk
from src.retrieval.embeddings import EmbeddingService


DEFAULT_PERSIST_DIR = Path("data/chroma")


class VectorStore:
    """Persistent ChromaDB store for resume chunks."""

    def __init__(
        self,
        persist_dir: str | Path = DEFAULT_PERSIST_DIR,
        collection_name: str = "resume_chunks",
        embedding_service: EmbeddingService | None = None,
    ):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir)
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        self.embedding_service = (
            embedding_service or EmbeddingService()
        )

    def add_chunks(self, chunks: list[ResumeChunk]) -> None:
        """Add resume chunks to ChromaDB."""
        if not chunks:
            return

        documents = [chunk.text for chunk in chunks]
        embeddings = self.embedding_service.embed_texts(documents)

        ids = [chunk.chunk_id for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def query(
        self,
        query_text: str,
        n_results: int = 5,
    ) -> list[dict[str, Any]]:
        """Search resume chunks by semantic similarity."""
        query_embedding = self.embedding_service.embed_text(
            query_text
        )

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
        )

        matches = []

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        ids = results.get("ids", [[]])[0]

        for index, document in enumerate(documents):
            matches.append(
                {
                    "id": ids[index],
                    "text": document,
                    "metadata": metadatas[index],
                    "distance": distances[index],
                }
            )

        return matches

    def count(self) -> int:
        """Return the number of indexed chunks."""
        return self.collection.count()