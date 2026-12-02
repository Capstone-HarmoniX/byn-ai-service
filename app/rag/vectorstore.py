import logging
import os
from pathlib import Path

import chromadb
import httpx
import httpx2
from chromadb.api import ClientAPI
from chromadb.errors import ChromaError
from google.genai import errors

from .chunking import RagDocument
from .embeddings import Embedder, read_embedder
from .reranker import rerank_documents

logger = logging.getLogger(__name__)
COLLECTION = "byn_knowledge_gemini_001_768"
INDEX_READY_MARKER = ".byn-rag-ready"
DEFAULT_SCORE_THRESHOLD = 0.70
CANDIDATE_LIMIT = 10


class RagIndex:
    def __init__(self, client: ClientAPI, embedder: Embedder, threshold: float) -> None:
        self.client = client
        self.embedder = embedder
        self.threshold = threshold
        self.collection = client.get_collection(COLLECTION, embedding_function=None)
        self.limit = min(CANDIDATE_LIMIT, self.collection.count())

    def search(self, question: str) -> list[RagDocument]:
        if not self.limit:
            return []
        try:
            vector = self.embedder.embed([question], "RETRIEVAL_QUERY")[0]
            matches = self.collection.query(
                query_embeddings=[vector],
                n_results=self.limit,
                include=["documents", "metadatas", "distances"],
            )
        except (
            ChromaError,
            errors.APIError,
            httpx.RequestError,
            httpx2.RequestError,
            OSError,
            RuntimeError,
            ValueError,
        ) as error:
            logger.warning("RAG retrieval unavailable (%s)", type(error).__name__)
            return []

        candidates = []
        for body, metadata, distance in zip(
            (matches["documents"] or [[]])[0],
            (matches["metadatas"] or [[]])[0],
            (matches["distances"] or [[]])[0],
            strict=True,
        ):
            source = (metadata or {}).get("source")
            score = 1.0 - distance
            if (
                score >= self.threshold
                and isinstance(source, str)
                and isinstance(body, str)
            ):
                candidates.append((RagDocument(source, body), score))
        return rerank_documents(question, candidates)

    def close(self) -> None:
        self.client.close()


def open_rag_index() -> RagIndex | None:
    raw_path = os.getenv("RAG_INDEX_PATH", "").strip()
    if not raw_path:
        return None
    path = Path(raw_path)
    embedder = read_embedder()
    try:
        if (
            not embedder
            or not (path / INDEX_READY_MARKER).is_file()
            or not (path / "chroma.sqlite3").is_file()
        ):
            logger.warning("RAG requires an embedding key and a built Chroma index")
            return None
        threshold = float(os.getenv("RAG_SCORE_THRESHOLD") or DEFAULT_SCORE_THRESHOLD)
        if not 0 <= threshold <= 1:
            raise ValueError("RAG_SCORE_THRESHOLD must be between 0 and 1")
        client = chromadb.PersistentClient(path=str(path.resolve()))
    except (ChromaError, OSError, RuntimeError, ValueError) as error:
        logger.warning("Could not open RAG index (%s)", type(error).__name__)
        return None

    try:
        return RagIndex(client, embedder, threshold)
    except (ChromaError, OSError, RuntimeError, ValueError) as error:
        logger.warning("Could not read RAG collection (%s)", type(error).__name__)
        client.close()
        return None
