import os
from dataclasses import dataclass, field
from math import isfinite
from typing import Literal

from google import genai
from google.genai import types

DIMENSIONS = 768
EMBEDDING_MODEL = "gemini-embedding-001"
EmbeddingTask = Literal["RETRIEVAL_QUERY", "RETRIEVAL_DOCUMENT"]


@dataclass(frozen=True)
class Embedder:
    api_key: str = field(repr=False)

    def embed(self, texts: list[str], task: EmbeddingTask) -> list[list[float]]:
        with genai.Client(
            api_key=self.api_key,
            vertexai=False,
            http_options=types.HttpOptions(
                timeout=5_000,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        ) as client:
            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type=task, output_dimensionality=DIMENSIONS
                ),
            )
        vectors = [item.values or [] for item in response.embeddings or []]
        if len(vectors) != len(texts) or any(
            len(vector) != DIMENSIONS
            or not any(vector)
            or not all(map(isfinite, vector))
            for vector in vectors
        ):
            raise ValueError("Model embedding mengembalikan vektor yang tidak valid.")
        return vectors


def read_embedder() -> Embedder | None:
    key = os.getenv("RAG_EMBEDDING_API_KEY", "").strip()
    if not key:
        key = os.getenv("GEMINI_API_KEY", "").strip()
    provider = os.getenv("LLM_PROVIDER", "").strip().lower() or "gemini"
    if not key and provider == "gemini":
        key = os.getenv("LLM_API_KEY", "").strip()
    return Embedder(key) if key else None
