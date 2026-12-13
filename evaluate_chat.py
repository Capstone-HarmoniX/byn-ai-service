"""Offline BYN regression set. Run from the repository root."""

import json
import os
import tempfile
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import chromadb
from fastapi.testclient import TestClient

from app.chat_models import ChatReply
from app.llm import matching_documents
from app.main import app
from app.rag.embeddings import LocalEmbedder
from app.rag.ingest import build_index
from app.rag.vectorstore import RagIndex

# Expected fragments identify individual FAQ sections, not just filenames.
GUIDES = {
    "Apa arti stok minimum?": "apa arti stok minimum?",
    "Cara membaca prediksi stok di dashboard": "dengan prediksi permintaan?",
    "Bagaimana cara mencatat pelunasan bon?": "mengubah bon menjadi lunas",
    "Kenapa stok di aplikasi beda dengan di gudang?": "bisa berbeda",
    "Berapa lama tempo pembayaran bon?": "berapa lama tempo",
    "Kapan bon jatuh tempo?": "berapa lama tempo",
    "Apa beda pembayaran cash dan bon?": "beda pembayaran cash",
    "Gimana cara cek bon belum lunas?": "memeriksa bon",
    "Bon tertua itu apa?": "arti bon tertua",
    "Apa itu umur piutang?": "arti umur piutang",
    "Bagaimana cara tambah produk baru?": "menambahkan produk",
    "Cara input barang masuk": "mencatat barang masuk",
    "Cara mencatat pesanan baru": "mencatat pesanan?",
    "Bagaimana cara membatalkan pesanan?": "membatalkan pesanan",
    "Cara melihat pesanan terkirim": "melihat riwayat pesanan",
    "Apa yang terjadi jika pengiriman melebihi stok?": "pengiriman melebihi stok?",
    "Bagaimana pengiriman memengaruhi stok?": "pengiriman memengaruhi stok?",
    "Bagaimana menentukan stok minimum?": "menentukan stok minimum",
    "Apa arti KPI total piutang?": "arti kpi total piutang",
    "Apa itu KPI produk perlu restock?": "arti kpi produk perlu restock",
    "Gimana cara baca tren penjualan bulanan?": "membaca tren penjualan",
    "Cara melihat pola permintaan bulanan": "melihat pola permintaan",
    "Apa maksud periode ringkasan penjualan?": "arti periode ringkasan",
    "Bagaimana cara baca produk terlaris dan total dus?": "membaca total dus",
    "Apa perbedaan dashboard stok dan keuangan?": "perbedaan dashboard",
    "Cara pakai filter dashboard keuangan": "filter pada dashboard manajemen keuangan",
}
NEGATIVES = [
    "Bagaimana cara memasak rendang?",
    "Berapa stok Aqua sekarang?",
    "Berapa total bon jatuh tempo?",
    "Apa arti fotosintesis?",
    "Berapa dus terjual?",
    "Bagaimana cara memperbaiki sepeda?",
]


def evaluate(rag):
    ranks = {}
    for question, expected in GUIDES.items():
        docs = matching_documents(question, rag)
        ranks[question] = next(
            (
                i
                for i, d in enumerate(docs, 1)
                if expected in d.text.casefold().split("?")[0] + "?"
            ),
            None,
        )
    leaks = [q for q in NEGATIVES if matching_documents(q, rag)]
    return {
        "guides": len(ranks),
        "top1": sum(r == 1 for r in ranks.values()),
        "top3": sum(r is not None and r <= 3 for r in ranks.values()),
        "misses_or_lower_ranks": {q: r for q, r in ranks.items() if r != 1},
        "negative_cases": len(NEGATIVES),
        "unexpected_guides": leaks,
    }


def evaluate_chat():
    """Inject wrong provider output while exercising the real HTTP contract."""
    env = {
        "AI_SERVICE_API_KEY": "eval",
        "LLM_PROVIDER": "gemini",
        "LLM_API_KEY": "eval",
        "LLM_MODEL": "eval",
        "MODEL_DIR": "tests/no-model",
    }
    failed = []
    total = 0
    with (
        patch.dict(os.environ, env, clear=True),
        patch("app.llm.ask_chain") as model,
        TestClient(app) as client,
    ):
        for qty in (0, 1, 35, 999, 1050):
            stock = [
                {
                    "productId": "A1",
                    "productName": "Air",
                    "stockDus": qty,
                    "minStockDus": 10,
                },
                {
                    "productId": "A2",
                    "productName": "Teh",
                    "stockDus": 80,
                    "minStockDus": 5,
                },
            ]
            sales = {
                "totalDus": qty,
                "periodStart": "2026-11-01",
                "periodEnd": "2026-11-07",
                "topProducts": [],
            }
            bills = [
                {
                    "customerRef": "TOKO-001",
                    "totalBonRp": 100000 + qty,
                    "oldestBonDate": "2026-11-01",
                }
            ]
            cases = [
                (
                    "stok",
                    "Bukannya stok Air 80 dus?",
                    {"stock": stock},
                    "Stok Air 80 dus.",
                    f"Air: {qty} dus",
                    "80 dus",
                ),
                (
                    "stok",
                    "Berapa stok Teh?",
                    {"stock": stock},
                    "Stok Teh seribu dus.",
                    "Teh: 80 dus",
                    "seribu",
                ),
                (
                    "penjualan",
                    "Berapa total terjual?",
                    {"salesSummary": sales},
                    "Total 777 dus.",
                    f"total {qty} dus",
                    "777 dus",
                ),
                (
                    "pembayaran",
                    "Toko mana yang masih bon?",
                    {"receivables": bills},
                    "TOKO-999 Rp777.000.",
                    f"TOKO-001 Rp{(100000 + qty):,}".replace(",", "."),
                    "TOKO-999",
                ),
            ]
            for intent, question, context, wrong, expected, forbidden in cases:
                total += 1
                model.return_value = ChatReply(
                    intent=intent, answerType="data", answer=wrong
                )
                response = client.post(
                    "/api/v1/chat",
                    headers={"X-API-Key": "eval"},
                    json={
                        "sessionId": "00000000-0000-4000-8000-000000000000",
                        "question": question,
                        "context": context,
                    },
                )
                data = response.json().get("data") or {}
                answer = data.get("answer", "")
                if (
                    response.status_code != 200
                    or data.get("answerType") != "data"
                    or expected not in answer
                    or forbidden in answer
                ):
                    failed.append({"case": question, "qty": qty})
    return {"simulated_cases": total, "failed": failed}


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "index"
        embedder = LocalEmbedder()
        build_index(Path("knowledge/byn"), path, embedder)
        with closing(chromadb.PersistentClient(path=str(path))) as client:
            report = evaluate(RagIndex(client, embedder, embedder.default_threshold))
    report.update(evaluate_chat())
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if (
        report["failed"]
        or report["unexpected_guides"]
        or report["top3"] < len(GUIDES)
        or report["top1"] < 24
    ):
        raise SystemExit(1)
