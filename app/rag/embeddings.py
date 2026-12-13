import logging
import os
import threading
from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Literal

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

DIMENSIONS = 768
EMBEDDING_MODEL = "gemini-embedding-001"
EmbeddingTask = Literal["RETRIEVAL_QUERY", "RETRIEVAL_DOCUMENT"]

# Local model from Hugging Face, run with ONNX Runtime (no PyTorch, no API key).
LOCAL_MODEL_REPO = "intfloat/multilingual-e5-small"
# Pinned so a rebuilt image always produces vectors that match the index.
LOCAL_MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
LOCAL_MODEL_FILE = "onnx/model_qint8_avx512_vnni.onnx"
# SentencePiece needs about 50 MB of RAM; tokenizer.json needs about 250 MB.
LOCAL_TOKENIZER_FILE = "onnx/sentencepiece.bpe.model"
LOCAL_DIMENSIONS = 384
LOCAL_MAX_TOKENS = 512
LOCAL_BATCH_SIZE = 16
# XLM-RoBERTa special tokens.
BOS_ID, PAD_ID, EOS_ID, UNK_ID = 0, 1, 2, 3
# e5 models expect these prefixes on queries and documents.
E5_PREFIX: dict[EmbeddingTask, str] = {
    "RETRIEVAL_QUERY": "query: ",
    "RETRIEVAL_DOCUMENT": "passage: ",
}


def check_vectors(vectors: list[list[float]], count: int, dimensions: int) -> None:
    if len(vectors) != count or any(
        len(vector) != dimensions or not any(vector) or not all(map(isfinite, vector))
        for vector in vectors
    ):
        raise ValueError("Model embedding mengembalikan vektor yang tidak valid.")


@dataclass(frozen=True)
class Embedder:
    """Gemini embedding through the Gemini API."""

    api_key: str = field(repr=False)
    collection = "byn_knowledge_gemini_001_768"
    default_threshold = 0.70
    term_weight = 0.15

    def embed(self, texts: list[str], task: EmbeddingTask) -> list[list[float]]:
        with genai.Client(
            api_key=self.api_key,
            vertexai=False,
            http_options=types.HttpOptions(
                base_url="https://generativelanguage.googleapis.com",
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
        check_vectors(vectors, len(texts), DIMENSIONS)
        return vectors


class LocalEmbedder:
    """multilingual-e5-small (int8 ONNX) running inside this process."""

    collection = "byn_knowledge_e5_small_384"
    # e5 similarities sit high: on the BYN documents, off-topic questions still
    # scored up to 0.788 while the weakest relevant match scored 0.803.
    default_threshold = 0.79
    # e5 scores are only a few hundredths apart, so a keyword bonus outweighs
    # them. On 14 BYN questions, pure cosine ranked the right section first for
    # 10 (8 with the 0.15 bonus) and kept it in the top 3 for all 14 (13).
    term_weight = 0.0

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._session: Any = None
        self._tokenizer: Any = None

    def load(self) -> None:
        """Download (first run only) and load the model; safe to call twice."""
        with self._lock:
            if self._session is not None:
                return
            import onnxruntime
            import sentencepiece
            from huggingface_hub import hf_hub_download

            def fetch(filename: str) -> str:
                return hf_hub_download(
                    LOCAL_MODEL_REPO, filename, revision=LOCAL_MODEL_REVISION
                )

            # ONNX Runtime and download errors do not share a base class; turn
            # them into RuntimeError so callers disable RAG instead of failing.
            try:
                tokenizer = sentencepiece.SentencePieceProcessor(
                    model_file=fetch(LOCAL_TOKENIZER_FILE)
                )
                options = onnxruntime.SessionOptions()
                options.intra_op_num_threads = 1
                session = onnxruntime.InferenceSession(
                    fetch(LOCAL_MODEL_FILE),
                    sess_options=options,
                    providers=["CPUExecutionProvider"],
                )
            except Exception as error:
                raise RuntimeError("Model embedding lokal gagal dimuat.") from error
            self._session = session
            self._tokenizer = tokenizer
            logger.info("Loaded local embedding model %s", LOCAL_MODEL_REPO)

    def token_ids(self, text: str) -> list[int]:
        """XLM-RoBERTa ids: SentencePiece ids shifted by one, wrapped in <s></s>."""
        pieces = self._tokenizer.encode(text.strip())[: LOCAL_MAX_TOKENS - 2]
        return (
            [BOS_ID] + [piece + 1 if piece else UNK_ID for piece in pieces] + [EOS_ID]
        )

    def embed(self, texts: list[str], task: EmbeddingTask) -> list[list[float]]:
        import numpy as np

        self.load()
        vectors: list[list[float]] = []
        for start in range(0, len(texts), LOCAL_BATCH_SIZE):
            batch = [
                self.token_ids(E5_PREFIX[task] + text)
                for text in texts[start : start + LOCAL_BATCH_SIZE]
            ]
            width = max(len(ids) for ids in batch)
            ids = np.full((len(batch), width), PAD_ID, dtype=np.int64)
            mask = np.zeros((len(batch), width), dtype=np.int64)
            for row, tokens in enumerate(batch):
                ids[row, : len(tokens)] = tokens
                mask[row, : len(tokens)] = 1
            try:
                hidden = self._session.run(
                    None,
                    {
                        "input_ids": ids,
                        "attention_mask": mask,
                        "token_type_ids": np.zeros_like(ids),
                    },
                )[0]
            except Exception as error:
                raise RuntimeError("Model embedding lokal gagal dijalankan.") from error
            # Mean pooling over real tokens, then unit length for cosine search.
            weights = mask[..., None].astype(hidden.dtype)
            pooled = (hidden * weights).sum(axis=1) / weights.sum(axis=1)
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            vectors.extend((pooled / np.maximum(norms, 1e-12)).tolist())
        check_vectors(vectors, len(texts), LOCAL_DIMENSIONS)
        return vectors


TextEmbedder = Embedder | LocalEmbedder


def read_embedder() -> TextEmbedder | None:
    provider = os.getenv("RAG_EMBEDDING_PROVIDER", "").strip().lower() or "gemini"
    if provider == "local":
        return LocalEmbedder()
    if provider != "gemini":
        logger.warning("Unknown RAG_EMBEDDING_PROVIDER %r; RAG disabled", provider)
        return None
    key = os.getenv("RAG_EMBEDDING_API_KEY", "").strip()
    if not key:
        key = os.getenv("GEMINI_API_KEY", "").strip()
    llm_provider = os.getenv("LLM_PROVIDER", "").strip().lower() or "gemini"
    if not key and llm_provider == "gemini":
        key = os.getenv("LLM_API_KEY", "").strip()
    return Embedder(key) if key else None
