import json
import os
import tempfile
import unittest
from contextlib import closing
from math import sqrt
from pathlib import Path
from unittest.mock import patch

import chromadb
import httpx
import httpx2
from fastapi.testclient import TestClient

from app.contracts import ContractError
from app.llm import should_search_documents
from app.main import app
from app.rag.chunking import RagDocument, split_document
from app.rag.embeddings import DIMENSIONS, Embedder
from app.rag.ingest import build_index
from app.rag.vectorstore import COLLECTION, INDEX_READY_MARKER, RagIndex, open_rag_index

SOURCE = Path(__file__).resolve().parents[1] / "knowledge" / "demo"
PAYLOAD = {
    "sessionId": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
    "question": "Apa arti stok minimum?",
    "context": {"stock": []},
}


def example_vectors(texts, _task):
    vectors = []
    for text in texts:
        vector = [0.0] * DIMENSIONS
        term = text.lower()
        if "minimum" in term:
            vector[0] = 1.0
        elif "bon" in term:
            vector[1] = 1.0
        else:
            vector[2] = 1.0
        vectors.append(vector)
    return vectors


class RagPipelineTests(unittest.TestCase):
    def test_inaccessible_index_does_not_block_service_startup(self):
        with (
            patch.dict(
                os.environ,
                {
                    "RAG_INDEX_PATH": "unreadable",
                    "RAG_EMBEDDING_PROVIDER": "",
                    "RAG_EMBEDDING_API_KEY": "test-key",
                },
            ),
            patch.object(Path, "is_file", side_effect=PermissionError),
            TestClient(app),
        ):
            self.assertIsNone(app.state.rag)

    def test_failed_build_is_not_opened_as_a_ready_index(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        index = root / "partial"
        with (
            patch.object(Embedder, "embed", side_effect=httpx2.ReadTimeout("offline")),
            self.assertRaises(httpx2.ReadTimeout),
        ):
            build_index(SOURCE, index, Embedder("test-key"))
        self.assertTrue((index / "chroma.sqlite3").is_file())
        self.assertFalse((index / INDEX_READY_MARKER).exists())
        with patch.dict(
            os.environ,
            {
                "RAG_INDEX_PATH": str(index),
                "RAG_EMBEDDING_PROVIDER": "",
                "RAG_EMBEDDING_API_KEY": "test-key",
            },
        ):
            self.assertIsNone(open_rag_index())

    def test_chunking_overlaps_within_sections_and_respects_size(self):
        body = (
            "## Stok\nstok minimum perlu cek gudang fisik sebelum pesan ulang\n"
            "## Bon\nNominal belum dibayar."
        )
        chunks = split_document(body, chunk_size=34, overlap=12)
        self.assertTrue(all(len(chunk) <= 34 for chunk in chunks))
        self.assertTrue(set(chunks[0].split()) & set(chunks[1].split()))
        self.assertEqual(chunks[-1], "## Bon Nominal belum dibayar.")

        long_word = split_document("x" * 90, chunk_size=20, overlap=4)
        self.assertTrue(all(len(chunk) <= 20 for chunk in long_word))
        self.assertGreater(len(long_word), 5)

    def test_guidance_trigger_accepts_casual_questions(self):
        procedural = [
            "Apa arti stok minimum?",
            "Bagaimana cara mencatat pelunasan bon?",
            "gimana cara catat bon lunas?",
            "Gmn cara cek stok gudang?",
            "kak, gimana cara mencatat pesanan?",
            "Kenapa stok tercatat beda dengan stok fisik?",
            "maksudnya status kritis apa?",
            "status menipis itu apa?",
            "kalau stok kritis harus apa?",
            "Apa sih itu bon tertua?",
            "Apa yang perlu dilakukan kalau stok habis?",
            "Berapa lama tempo pembayaran bon?",
            "Kapan bon TOKO-001 jatuh tempo?",
        ]
        live_or_general = [
            "Gimana kondisinya?",
            "Toko mana yang masih bon?",
            "Siapa presiden Indonesia?",
            "Total penjualan minggu ini?",
            "Berapa stok air mineral?",
            "Berapa total bon?",
            "gimana cara hitung berapa stok?",
        ]
        for question in procedural:
            with self.subTest(question=question):
                self.assertTrue(should_search_documents(question))
        for question in live_or_general:
            with self.subTest(question=question):
                self.assertFalse(should_search_documents(question))

    def test_headings_without_text_are_not_indexed(self):
        body = "# Panduan BYN\n\n## Apa arti bon?\nPembayaran tempo.\n## Kosong\n"
        self.assertEqual(split_document(body), ["## Apa arti bon? Pembayaran tempo."])
        self.assertEqual(
            split_document("# Judul\nPengantar singkat."),
            ["# Judul Pengantar singkat."],
        )

    def test_reranking_promotes_specific_match_after_chroma_search(self):
        def vector(similarity):
            return [similarity, sqrt(1 - similarity**2)] + [0.0] * (DIMENSIONS - 2)

        with (
            closing(chromadb.EphemeralClient()) as client,
            patch.object(Embedder, "embed", return_value=[vector(1.0)]),
        ):
            collection = client.create_collection(
                COLLECTION,
                embedding_function=None,
                configuration={"hnsw": {"space": "cosine"}},
            )
            candidates = [
                ("stok-umum.md", "Catatan persediaan gudang.", 0.92),
                ("minimum.md", "Stok minimum adalah ambang peringatan.", 0.84),
                ("bon.md", "Catatan piutang.", 0.65),
            ]
            collection.upsert(
                ids=["generic", "specific", "unrelated"],
                embeddings=[vector(similarity) for _, _, similarity in candidates],
                documents=[body for _, body, _ in candidates],
                metadatas=[{"source": source} for source, _, _ in candidates],
            )
            results = RagIndex(client, Embedder("test-key"), 0.70).search(
                "Apa stok minimum?"
            )
        self.assertEqual(
            [document.source for document in results], ["minimum.md", "stok-umum.md"]
        )


class RagChatTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.index = root / "chroma"
        self.embed = self.enterContext(
            patch.object(Embedder, "embed", side_effect=example_vectors)
        )
        count = build_index(SOURCE, self.index, Embedder("embedding-test-key"))
        self.assertGreaterEqual(count, 3)
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "AI_SERVICE_API_KEY": "chat-test-key",
                    "LLM_PROVIDER": "gemini",
                    "LLM_API_KEY": "generation-test-key",
                    "RAG_INDEX_PATH": str(self.index),
                    "RAG_EMBEDDING_PROVIDER": "",
                    "RAG_EMBEDDING_API_KEY": "embedding-test-key",
                    "RAG_SCORE_THRESHOLD": "0.70",
                },
            )
        )
        self.client = self.enterContext(TestClient(app))

    def post_chat(self, question=PAYLOAD["question"]):
        return self.client.post(
            "/api/v1/chat",
            json={**PAYLOAD, "question": question},
            headers={"X-API-Key": "chat-test-key"},
        )

    def test_reopens_index_and_cites_only_a_retrieved_source(self):
        reply = {
            "intent": "stok",
            "answerType": "data",
            "answer": "Dalam demo, stok minimum adalah ambang peringatan.",
            "referenceId": 1,
        }
        with patch(
            "app.gemini.generate_reply", return_value=json.dumps(reply)
        ) as generate:
            response = self.post_chat()

        self.assertEqual(response.status_code, 200)
        data = response.json()["data"]
        self.assertEqual(data["answerType"], "data")
        self.assertIn("Sumber: panduan-simulasi.md", data["answer"])
        self.assertNotIn("referenceId", data)
        context = json.loads(generate.call_args.kwargs["prompt"])
        self.assertEqual(len(context["documents"]), 1)
        self.assertIn("ambang peringatan", context["documents"][0]["text"])
        self.assertEqual(self.embed.call_args.args[1], "RETRIEVAL_QUERY")

    def test_rejects_reference_outside_retrieved_documents(self):
        for reference_id in (0, 99):
            with self.subTest(reference_id=reference_id):
                reply = {
                    "intent": "stok",
                    "answerType": "data",
                    "answer": "Jawaban dengan referensi tidak valid.",
                    "referenceId": reference_id,
                }
                with patch("app.gemini.generate_reply", return_value=json.dumps(reply)):
                    response = self.post_chat()
                self.assertEqual(response.status_code, 200, response.text)
                data = response.json()["data"]
                self.assertEqual(data["answerType"], "data")
                self.assertIn("ambang peringatan", data["answer"])
                self.assertIn("Sumber: panduan-simulasi.md", data["answer"])
                self.assertNotIn("referensi tidak valid", data["answer"])

    def test_model_refusal_uses_the_retrieved_document(self):
        for reply in (
            {
                "intent": "lainnya",
                "answerType": "out_of_scope",
                "answer": "Tidak bisa membantu.",
                "referenceId": None,
            },
            {
                "intent": "stok",
                "answerType": "no_data",
                "answer": "Data tidak ada.",
                "referenceId": None,
            },
        ):
            with self.subTest(answer_type=reply["answerType"]):
                with patch("app.gemini.generate_reply", return_value=json.dumps(reply)):
                    response = self.post_chat()
                self.assertEqual(response.status_code, 200, response.text)
                data = response.json()["data"]
                self.assertEqual(data["answerType"], "data")
                self.assertEqual(data["intent"], "stok")
                self.assertIn("ambang peringatan", data["answer"])
                self.assertIn("Sumber: panduan-simulasi.md", data["answer"])
                self.assertNotIn(reply["answer"], data["answer"])

    def test_refusal_stands_when_the_passage_misses_the_subject(self):
        passages = [RagDocument("bon.md", "Bon tertua adalah bon belum lunas.")]
        question = "Apa itu bon cabe?"
        for intent, answer_type in (
            ("lainnya", "out_of_scope"),
            ("pembayaran", "no_data"),
        ):
            reply = {
                "intent": intent,
                "answerType": answer_type,
                "answer": "Tidak bisa.",
                "referenceId": None,
            }
            with (
                self.subTest(answer_type=answer_type),
                patch.object(RagIndex, "search", return_value=passages),
                patch("app.gemini.generate_reply", return_value=json.dumps(reply)),
            ):
                response = self.post_chat(question)
            self.assertEqual(response.status_code, 200, response.text)
            data = response.json()["data"]
            self.assertEqual(data["answerType"], answer_type)
            self.assertNotIn("Sumber:", data["answer"])

    def test_uncited_claim_is_replaced_only_by_a_passage_on_the_subject(self):
        passages = [RagDocument("bon.md", "Bon tertua adalah bon belum lunas.")]
        bills = [
            {
                "customerRef": "TOKO-001",
                "totalBonRp": 300000,
                "oldestBonDate": "2026-11-16",
            }
        ]
        reply = {
            "intent": "pembayaran",
            "answerType": "data",
            "answer": "Klaim tanpa rujukan.",
            "referenceId": None,
        }
        for question, expected in (
            ("Apa itu bon tertua?", "data"),
            ("Apa itu bon cabe?", "no_data"),
        ):
            for context in (PAYLOAD["context"], {"receivables": bills}):
                with (
                    self.subTest(question=question, context=list(context)),
                    patch.object(RagIndex, "search", return_value=passages),
                    patch("app.gemini.generate_reply", return_value=json.dumps(reply)),
                ):
                    response = self.client.post(
                        "/api/v1/chat",
                        json={**PAYLOAD, "question": question, "context": context},
                        headers={"X-API-Key": "chat-test-key"},
                    )
                self.assertEqual(response.status_code, 200, response.text)
                data = response.json()["data"]
                self.assertEqual(data["answerType"], expected)
                self.assertNotIn(reply["answer"], data["answer"])
                self.assertEqual("Sumber: bon.md" in data["answer"], expected == "data")

    def test_outage_does_not_quote_a_passage_that_misses_the_subject(self):
        passages = [RagDocument("bon.md", "Bon tertua adalah bon belum lunas.")]
        with (
            patch.object(RagIndex, "search", return_value=passages),
            patch(
                "app.gemini.generate_reply",
                side_effect=ContractError(429, "15", "Kuota LLM habis."),
            ),
        ):
            response = self.post_chat("Apa itu bon cabe?")
        self.assertEqual(response.status_code, 429, response.text)

    def test_refused_guide_uses_cited_passage_and_infers_intent(self):
        passages = [
            RagDocument(
                "penjualan.md",
                "Periode ringkasan penjualan dan pesanan menunjukkan tanggal awal.",
            ),
            RagDocument("bon.md", "Tempo pembayaran bon adalah 2 minggu."),
        ]
        cases = (
            ("Bagaimana cara membaca penjualan?", "penjualan"),
            ("Kapan bon jatuh tempo?", "pembayaran"),
            ("Bagaimana cara mencatat pesanan?", "pemesanan"),
        )
        for question, intent in cases:
            reply = {
                "intent": "lainnya",
                "answerType": "out_of_scope",
                "answer": "Tidak bisa.",
                "referenceId": 2,
            }
            with (
                self.subTest(question=question),
                patch.object(RagIndex, "search", return_value=passages),
                patch("app.gemini.generate_reply", return_value=json.dumps(reply)),
            ):
                response = self.post_chat(question)
            self.assertEqual(response.status_code, 200, response.text)
            data = response.json()["data"]
            self.assertEqual(data["intent"], intent)
            self.assertEqual(data["answerType"], "data")
            self.assertIn("2 minggu", data["answer"])
            self.assertIn("Sumber: bon.md", data["answer"])
            self.assertNotIn("Tidak bisa.", data["answer"])

    def test_data_answer_without_a_citation_is_kept(self):
        reply = {
            "intent": "stok",
            "answerType": "data",
            "answer": "Stok Produk A 35 dus.",
            "referenceId": None,
        }
        body = {
            **PAYLOAD,
            "question": "Apa arti stok minimum?",
            "context": {
                "stock": [
                    {
                        "productId": "PRD-A",
                        "productName": "Produk A",
                        "stockDus": 35,
                        "minStockDus": 10,
                    }
                ]
            },
        }
        with patch("app.gemini.generate_reply", return_value=json.dumps(reply)):
            response = self.client.post(
                "/api/v1/chat",
                json=body,
                headers={"X-API-Key": "chat-test-key"},
            )
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()["data"]
        self.assertEqual(data["answer"], "Stok Produk A 35 dus.")
        self.assertNotIn("Sumber:", data["answer"])

    def test_citation_cannot_validate_a_fabricated_policy(self):
        reply = {
            "intent": "pembayaran",
            "answerType": "data",
            "answer": "Bon harus lunas dalam 99 bulan.",
            "referenceId": 1,
        }
        with (
            patch.object(
                RagIndex,
                "search",
                return_value=[RagDocument("bon.md", "Tempo bon adalah 2 minggu.")],
            ),
            patch("app.gemini.generate_reply", return_value=json.dumps(reply)),
        ):
            data = self.post_chat("Berapa lama tempo pembayaran bon?").json()["data"]
        self.assertEqual(data["answer"], "Tempo bon adalah 2 minggu.\n\nSumber: bon.md")

    def test_outage_does_not_repeat_retrieval(self):
        with (
            patch.object(
                RagIndex,
                "search",
                return_value=[RagDocument("stok.md", "Ambang stok minimum.")],
            ) as search,
            patch(
                "app.gemini.generate_reply",
                side_effect=ContractError(503, "14", "down"),
            ),
        ):
            self.assertEqual(self.post_chat().status_code, 200)
            search.assert_called_once()

    def test_policy_question_searches_documents(self):
        reply = {
            "intent": "pembayaran",
            "answerType": "data",
            "answer": "Tempo bon dua minggu.",
            "referenceId": 1,
        }
        with patch(
            "app.gemini.generate_reply", return_value=json.dumps(reply)
        ) as generate:
            response = self.post_chat("Berapa lama tempo pembayaran bon?")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("Sumber:", response.json()["data"]["answer"])
        self.assertIn("documents", json.loads(generate.call_args.kwargs["prompt"]))

    def test_llm_outage_answers_procedural_question_from_document(self):
        with patch(
            "app.gemini.generate_reply",
            side_effect=ContractError(503, "14", "down"),
        ):
            response = self.post_chat()
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()["data"]
        self.assertEqual(data["answerType"], "data")
        self.assertIn("ambang peringatan", data["answer"])
        self.assertIn("Sumber: panduan-simulasi.md", data["answer"])
        self.assertNotIn("tidak tersedia", data["answer"])

    def test_unconfigured_llm_is_not_hidden_by_a_document(self):
        with patch.dict(os.environ, {"LLM_API_KEY": "", "GEMINI_API_KEY": ""}):
            response = self.post_chat()
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["responseCode"], "14")

    def test_health_reports_open_rag_index(self):
        response = self.client.get("/api/v1/health")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["data"]["ragLoaded"])
        self.assertEqual(response.json()["data"]["embeddingProvider"], "gemini")

    def test_live_quantity_question_cannot_use_documents_as_data(self):
        def generate(**kwargs):
            reply = {"intent": "stok", "answerType": "data", "answer": "Stok 80 dus."}
            if "documents" in json.loads(kwargs["prompt"]):
                reply["referenceId"] = 1
            return json.dumps(reply)

        self.embed.reset_mock()
        with patch("app.gemini.generate_reply", side_effect=generate):
            for question in (
                "Berapa stok minimum produk ini sekarang?",
                "Apa arti stok minimum dan berapa stok sekarang?",
            ):
                with self.subTest(question=question):
                    response = self.post_chat(question)
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json()["data"]["answerType"], "no_data")
        self.embed.assert_not_called()

    def test_long_source_preserves_answer_limit(self):
        source = f"{'subfolder/' * 220}panduan.md"
        reply = {
            "intent": "stok",
            "answerType": "data",
            "answer": "a" * 2000,
            "referenceId": 1,
        }
        with (
            patch.object(
                RagIndex, "search", return_value=[RagDocument(source, "Stok" * 500)]
            ),
            patch("app.gemini.generate_reply", return_value=json.dumps(reply)),
        ):
            response = self.post_chat()
        self.assertEqual(response.status_code, 200)
        answer = response.json()["data"]["answer"]
        self.assertEqual(len(answer), 2000)
        self.assertTrue(answer.endswith("/panduan.md"))

    def test_embedding_timeout_preserves_chat_fallback(self):
        reply = {"intent": "stok", "answerType": "no_data", "answer": "Tidak tersedia."}
        for timeout in (httpx.ReadTimeout, httpx2.ReadTimeout, TimeoutError):
            with self.subTest(transport_error=timeout):
                self.embed.side_effect = timeout("embedding service unavailable")
                with patch(
                    "app.gemini.generate_reply", return_value=json.dumps(reply)
                ) as generate:
                    response = self.post_chat()
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["data"]["answerType"], "no_data")
                self.assertNotIn(
                    "documents", json.loads(generate.call_args.kwargs["prompt"])
                )

    def test_index_build_does_not_overwrite_existing_snapshot(self):
        with self.assertRaisesRegex(ValueError, "folder output indeks baru"):
            build_index(SOURCE, self.index, Embedder("embedding-test-key"))
