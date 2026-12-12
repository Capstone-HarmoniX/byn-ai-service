import os
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import chromadb
import numpy as np
from huggingface_hub import try_to_load_from_cache

from app.rag.embeddings import (
    BOS_ID,
    EOS_ID,
    LOCAL_DIMENSIONS,
    LOCAL_MAX_TOKENS,
    LOCAL_MODEL_FILE,
    LOCAL_MODEL_REPO,
    LOCAL_MODEL_REVISION,
    PAD_ID,
    UNK_ID,
    Embedder,
    LocalEmbedder,
    read_embedder,
)
from app.rag.ingest import build_index
from app.rag.vectorstore import RagIndex, open_rag_index

KNOWLEDGE = Path(__file__).resolve().parents[1] / "knowledge"


class FakeTokenizer:
    """SentencePiece stand-in: one id per word, 0 (unknown) for '?'."""

    def __init__(self):
        self.seen = []

    def encode(self, text):
        self.seen.append(text)
        return [0 if word == "?" else len(word) + 10 for word in text.split()]


class FakeSession:
    """Token vector = [token id, 1, 0, ...] so pooling is easy to check."""

    def __init__(self):
        self.feeds = []

    def run(self, _outputs, feeds):
        self.feeds.append(feeds)
        ids = feeds["input_ids"]
        hidden = np.zeros((*ids.shape, LOCAL_DIMENSIONS), dtype=np.float32)
        hidden[..., 0] = ids
        hidden[..., 1] = 1.0
        return [hidden]


def fake_embedder():
    embedder = LocalEmbedder()
    embedder._tokenizer = FakeTokenizer()
    embedder._session = FakeSession()
    return embedder


class LocalEmbedderTests(unittest.TestCase):
    def test_provider_setting_selects_the_embedder(self):
        cases = [
            ({"RAG_EMBEDDING_PROVIDER": "local"}, LocalEmbedder),
            ({"RAG_EMBEDDING_PROVIDER": "", "RAG_EMBEDDING_API_KEY": "key"}, Embedder),
            ({"RAG_EMBEDDING_PROVIDER": "gemini", "RAG_EMBEDDING_API_KEY": ""}, None),
        ]
        for env, expected in cases:
            with self.subTest(env=env):
                base = {"GEMINI_API_KEY": "", "LLM_PROVIDER": "x", "LLM_API_KEY": ""}
                with patch.dict(os.environ, base | env):
                    embedder = read_embedder()
                if expected is None:
                    self.assertIsNone(embedder)
                else:
                    self.assertIsInstance(embedder, expected)
        with (
            patch.dict(os.environ, {"RAG_EMBEDDING_PROVIDER": "openai"}),
            self.assertLogs("app.rag.embeddings", "WARNING"),
        ):
            self.assertIsNone(read_embedder())

    def test_token_ids_follow_xlm_roberta_layout(self):
        embedder = fake_embedder()
        self.assertEqual(
            embedder.token_ids("  ab ? abc  "), [BOS_ID, 13, UNK_ID, 14, EOS_ID]
        )
        self.assertEqual(embedder._tokenizer.seen[-1], "ab ? abc")
        long_ids = embedder.token_ids("w " * 600)
        self.assertEqual(len(long_ids), LOCAL_MAX_TOKENS)
        self.assertEqual((long_ids[0], long_ids[-1]), (BOS_ID, EOS_ID))

    def test_embed_adds_e5_prefix_pads_and_mean_pools_real_tokens(self):
        embedder = fake_embedder()
        vectors = embedder.embed(["a", "a bb ccc"], "RETRIEVAL_DOCUMENT")
        self.assertEqual(embedder._tokenizer.seen, ["passage: a", "passage: a bb ccc"])
        feeds = embedder._session.feeds[0]
        self.assertEqual(feeds["input_ids"][0].tolist()[-2:], [PAD_ID, PAD_ID])
        self.assertEqual(feeds["attention_mask"].tolist()[0], [1, 1, 1, 1, 0, 0])
        self.assertFalse(feeds["token_type_ids"].any())
        for vector, tokens in zip(vectors, ([0, 19, 12, 2], [0, 19, 12, 13, 14, 2])):
            self.assertAlmostEqual(np.linalg.norm(vector), 1.0, places=6)
            # Padding must not pull the mean towards PAD_ID.
            self.assertAlmostEqual(vector[0] / vector[1], np.mean(tokens), places=4)

        embedder.embed(["apa?"], "RETRIEVAL_QUERY")
        self.assertEqual(embedder._tokenizer.seen[-1], "query: apa?")

    def test_embed_splits_large_inputs_into_batches(self):
        embedder = fake_embedder()
        vectors = embedder.embed([f"teks {n}" for n in range(35)], "RETRIEVAL_DOCUMENT")
        self.assertEqual(len(vectors), 35)
        self.assertEqual(
            [len(feeds["input_ids"]) for feeds in embedder._session.feeds], [16, 16, 3]
        )

    def test_runtime_failures_become_runtime_errors(self):
        embedder = fake_embedder()
        with (
            patch.object(FakeSession, "run", side_effect=Exception("onnx fail")),
            self.assertRaisesRegex(RuntimeError, "gagal dijalankan"),
        ):
            embedder.embed(["teks"], "RETRIEVAL_QUERY")
        with (
            patch("huggingface_hub.hf_hub_download", side_effect=OSError("offline")),
            self.assertRaisesRegex(RuntimeError, "gagal dimuat"),
        ):
            LocalEmbedder().load()

    def test_failed_model_load_disables_rag_at_startup(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        index = root / "index"
        with patch.object(
            LocalEmbedder,
            "embed",
            side_effect=lambda texts, _task: [[1.0] * 384] * len(texts),
        ):
            build_index(KNOWLEDGE / "demo", index, LocalEmbedder())
        env = {"RAG_EMBEDDING_PROVIDER": "local", "RAG_INDEX_PATH": str(index)}
        with (
            patch.dict(os.environ, env),
            patch.object(LocalEmbedder, "load", side_effect=RuntimeError("no model")),
            self.assertLogs("app.rag.vectorstore", "WARNING"),
        ):
            self.assertIsNone(open_rag_index())

    def test_index_from_another_embedder_is_not_opened(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        index = root / "gemini-index"
        with patch.object(
            Embedder,
            "embed",
            side_effect=lambda texts, _task: [[1.0] * 768] * len(texts),
        ):
            build_index(KNOWLEDGE / "demo", index, Embedder("key"))
        env = {"RAG_EMBEDDING_PROVIDER": "local", "RAG_INDEX_PATH": str(index)}
        with (
            patch.dict(os.environ, env),
            patch.object(LocalEmbedder, "load"),
            self.assertLogs("app.rag.vectorstore", "WARNING") as logs,
        ):
            self.assertIsNone(open_rag_index())
        self.assertIn("Could not read RAG collection", logs.output[-1])

    def test_local_search_orders_by_cosine_only(self):
        def vector(similarity):
            return [similarity, (1 - similarity**2) ** 0.5] + [0.0] * 382

        embedder = LocalEmbedder()
        with (
            closing(chromadb.EphemeralClient()) as client,
            patch.object(LocalEmbedder, "embed", return_value=[vector(1.0)]),
        ):
            collection = client.create_collection(
                embedder.collection,
                embedding_function=None,
                configuration={"hnsw": {"space": "cosine"}},
            )
            # The second chunk repeats the question words but is less similar.
            collection.upsert(
                ids=["meaning", "keywords"],
                embeddings=[vector(0.84), vector(0.82)],
                documents=["Status lunas berarti bon dibayar.", "Cara catat bon lunas"],
                metadatas=[{"source": "a.md"}, {"source": "b.md"}],
            )
            found = RagIndex(client, embedder, 0.79).search("cara catat bon lunas")
        self.assertEqual([document.source for document in found], ["a.md", "b.md"])

    def test_each_embedder_has_its_own_default_threshold(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        index = root / "index"
        with patch.object(
            LocalEmbedder,
            "embed",
            side_effect=lambda texts, _task: [[1.0] * 384] * len(texts),
        ):
            build_index(KNOWLEDGE / "demo", index, LocalEmbedder())
        env = {
            "RAG_EMBEDDING_PROVIDER": "local",
            "RAG_INDEX_PATH": str(index),
            "RAG_SCORE_THRESHOLD": "",
        }
        with patch.dict(os.environ, env), patch.object(LocalEmbedder, "load"):
            rag = open_rag_index()
        self.addCleanup(rag.close)
        self.assertEqual(rag.threshold, LocalEmbedder.default_threshold)
        self.assertGreater(LocalEmbedder.default_threshold, Embedder.default_threshold)


MODEL_CACHED = isinstance(
    try_to_load_from_cache(
        LOCAL_MODEL_REPO, LOCAL_MODEL_FILE, revision=LOCAL_MODEL_REVISION
    ),
    str,
)


@unittest.skipUnless(MODEL_CACHED, "local embedding model is not downloaded")
class LocalModelRetrievalTests(unittest.TestCase):
    """Runs the real model when it is already in the Hugging Face cache."""

    def test_byn_questions_find_the_matching_document(self):
        embedder = LocalEmbedder()
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        build_index(KNOWLEDGE / "byn", root / "index", embedder)
        with closing(chromadb.PersistentClient(path=str(root / "index"))) as client:
            rag = RagIndex(client, embedder, LocalEmbedder.default_threshold)
            cases = {
                "Apa arti stok minimum?": "Apa arti stok minimum",
                "Cara membaca prediksi stok di dashboard": "dengan prediksi permintaan",
                "Bagaimana cara mencatat pelunasan bon?": "mengubah bon menjadi lunas",
                "Kenapa stok di aplikasi beda dengan di gudang?": "bisa berbeda",
                "Berapa lama tempo pembayaran bon?": "2 minggu",
                "Kapan bon jatuh tempo?": "2 minggu",
            }
            for question, section in cases.items():
                with self.subTest(question=question):
                    found = [document.text for document in rag.search(question)]
                    self.assertTrue(any(section in text for text in found), found)
            self.assertEqual(rag.search("Bagaimana cara memasak rendang?"), [])


if __name__ == "__main__":
    unittest.main()
