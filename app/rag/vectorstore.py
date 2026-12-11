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
from .embeddings import Embedder, LocalEmbedder, TextEmbedder, read_embedder
from .reranker import rerank_documents

logger = logging.getLogger(__name__)
COLLECTION = Embedder.collection
INDEX_READY_MARKER = ".byn-rag-ready"
CANDIDATE_LIMIT = 10


class RagIndex:
    def __init__(
        self, client: ClientAPI, embedder: TextEmbedder, threshold: float
    ) -> None:
        self.client = client
        self.embedder = embedder
        self.threshold = threshold
        # Each embedder writes its own collection, so an index built with another
        # model fails here instead of returning meaningless matches.
        self.collection = client.get_collection(
            embedder.collection, embedding_function=None
        )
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
        return rerank_documents(
            question, candidates, term_weight=self.embedder.term_weight
        )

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
            logger.warning(
                "RAG requires an embedding provider and a built Chroma index"
            )
            return None
        raw_threshold = os.getenv("RAG_SCORE_THRESHOLD", "").strip()
        threshold = float(raw_threshold or embedder.default_threshold)
        if not 0 <= threshold <= 1:
            raise ValueError("RAG_SCORE_THRESHOLD must be between 0 and 1")
        if isinstance(embedder, LocalEmbedder):
            # Load at startup so the first chat does not wait for the model.
            embedder.load()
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
