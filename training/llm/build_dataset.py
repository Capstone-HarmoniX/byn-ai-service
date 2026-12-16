"""Build the fine-tuning dataset for the local chatbot model.

Run from the repository root: python -m training.llm.build_dataset
Prompts come from app.llm and retrieval from app.rag, so the model trains on the
same text it receives in the service. All questions and figures are synthetic.
"""

import csv
import json
import os
import random
import re
import tempfile
import uuid
from collections import Counter
from contextlib import closing
from datetime import date, timedelta
from difflib import SequenceMatcher
from pathlib import Path
from unittest.mock import patch

import chromadb

from app.chat import NO_DATA, OUT_OF_SCOPE
from app.chat_models import ChatReply, ChatRequest, GroundedReply
from app.fallback import ANSWERS, condition_reply
from app.llm import ask_llm, chat_messages, matching_documents, should_search_documents
from app.rag.chunking import RagDocument
from app.rag.embeddings import LocalEmbedder
from app.rag.ingest import build_index
from app.rag.vectorstore import RagIndex
from evaluate_chat import GUIDES, LOOKALIKE_QUESTIONS, OUT_OF_SCOPE_QUESTIONS

HERE = Path(__file__).parent
OUTPUT = HERE / "data" / "dataset.json"
INTENT_DATA = Path("training/intent/data")
SEED = 20261216
VALIDATION_SHARE = 0.1
MAX_SHORT_ANSWER = 240
MAX_SIMILARITY = 0.85

PRODUCTS = [
    "Teh Gelas",
    "Air Mineral",
    "Jus Jambu",
    "Kopi Susu",
    "Teh Kotak",
    "Jus Jeruk",
    "Jus Apel",
    "Sirup Melon",
    "Air Kelapa",
    "Soda Lemon",
    "Susu Cokelat",
    "Teh Melati",
    "Minuman Lidah Buaya",
    "Jus Mangga",
    "Kopi Hitam Botol",
    "Es Teh Leci",
]
# With only a few names the model answers "no data" for every name it has not seen.
# Combining words teaches it to look the name up in the context instead.
NAME_STARTS = [
    "Teh",
    "Kopi",
    "Susu",
    "Sirup",
    "Soda",
    "Jus",
    "Air",
    "Yoghurt",
    "Kola",
    "Cendol",
    "Jamu",
    "Sari",
    "Bajigur",
    "Bandrek",
]
NAME_ENDS = [
    "Melon",
    "Anggur",
    "Vanila",
    "Karamel",
    "Markisa",
    "Nanas",
    "Pandan",
    "Madu",
    "Kurma",
    "Delima",
    "Jeruk",
    "Apel",
    "Mangga",
    "Kelapa",
    "Cokelat",
    "Original",
    "Segar",
    "Botol",
    "Kaleng",
    "Cup",
    "Mini",
    "Jumbo",
    "Premium",
    "Dingin",
]
NAME_POOL = [f"{start} {end}" for start in NAME_STARTS for end in NAME_ENDS]
ROWS_PER_TEMPLATE = 20
PRESENT_SHARE = 0.65
# Only used in the test split, so a correct answer cannot come from memory.
TEST_PRODUCTS = [
    "Cincau Hijau",
    "Wedang Jahe",
    "Soda Stroberi",
    "Susu Pisang",
    "Teh Tarik",
    "Air Oksigen",
    "Jus Sirsak",
    "Limun Serai",
]
# Words in the intent questions that point at a product.
PRODUCT_WORDS = re.compile(
    r"teh gelas|air mineral|jus jambu|kopi susu|teh kotak|jus jeruk|jus apel"
)
# The app sends no history, customers per sale, money received, or forecasts.
NOT_IN_CONTEXT = {
    "stok": re.compile(
        r"hari lagi|prediksi|perkiraan|kapan|jumat|seminggu|supplier|mangga|sirup|"
        r"selisih|\bkopi$|\bteh\b(?! (?:gelas|kotak))|air gelas|gelasan|buat pesanan|agen"
    ),
    "penjualan": re.compile(
        r"toko mana|agen mana|pelanggan yang|om[sz]et|pendapatan|pemasukan|uang|dapat|"
        r"untung|target|naik|turun|tren\b|lalu|kemarin|hari ini|hari apa|per hari|lebaran|"
        r"tahun|rata|sepi|rame|ramai|grafik|tanggal|jarang|ga laku|senin|permintaan|"
        r"november|teh sama kopi|awal bulan"
    ),
    "pembayaran": re.compile(
        r"bayar hari ini|pembayaran|terakhir|udah lunas|dicicil|transfer|metode|telat|"
        r"boleh|barokah|agen|bu siti|pak budi|madura|toko 5"
    ),
}
# Procedures that the guide pattern misses. Neither figures nor a passage answer them.
SKIPPED = {
    "barang datang dicatat di mana",
    "apa yang terjadi kalau pengiriman melebihi stok",
    "bedanya bayar tunai sama bon apa",
    "tempo bon berapa minggu",
}
STOCK_TEMPLATES = [
    "stok {p} berapa",
    "sisa stok {p} brp kak",
    "{p} stoknya tinggal berapa dus",
    "cek stok {p}",
    "berapa dus sisa {p} di gudang",
    "{p} di gudang ada berapa",
    "persediaan {p} gimana",
]
SALES_TEMPLATES = [
    "{p} terjual berapa dus",
    "penjualan {p} berapa",
    "berapa dus {p} yang sudah terjual",
    "{p} keluar berapa dus",
    "hasil jual {p} brp",
]
BILL_TEMPLATES = [
    "bon {c} berapa",
    "{c} masih punya utang ga",
    "sisa tagihan {c} brp",
    "{c} belum bayar berapa",
    "cek bon {c}",
]
TEST_TEMPLATES = {
    "stok": ["min, persediaan {p} sisa berapa ya?", "stok {p} masih ada ga"],
    "penjualan": ["{p} laku berapa dus periode ini?", "total penjualan {p}"],
    "pembayaran": ["berapa nominal bon {c}?", "{c} bonnya sudah lunas belum"],
}
CONDITION_QUESTIONS = [
    "kondisi usaha sekarang gimana",
    "gimana kondisi toko kita",
    "kondisi bisnis hari ini",
    "ringkas kondisinya dong",
]


def normalize(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def similarity(first: str, second: str) -> float:
    """Compare wording, and again with sorted words so reordering does not hide a copy."""
    left, right = normalize(first), normalize(second)
    return max(
        SequenceMatcher(None, left, right).ratio(),
        SequenceMatcher(
            None, " ".join(sorted(left.split())), " ".join(sorted(right.split()))
        ).ratio(),
    )


def best_sentence(question: str, body: str) -> str:
    """Passage sentence closest to the question, without list numbering."""
    words = set(normalize(question).split())
    body = re.sub(r"(?:^|\s)(?:\d+\.|-)\s+", " ", body).strip()
    sentences = re.split(r"(?<=[.!?])\s+", body)
    return max(sentences, key=lambda text: len(words & set(normalize(text).split())))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


class Builder:
    def __init__(self, rag: RagIndex) -> None:
        self.rag = rag
        self.random = random.Random(SEED)
        self.systems: dict[str, str] = {}

    def context(
        self,
        products: list[str],
        include: str | None = None,
        exclude: str | None = None,
    ) -> dict:
        rng = self.random
        pool = [name for name in products if name not in {include, exclude}]
        # A few long lists: the app may send up to 50 items.
        size = len(pool) if rng.random() < 0.15 else rng.randint(1, min(6, len(pool)))
        names = rng.sample(pool, size)
        if include:
            names.insert(rng.randrange(len(names) + 1), include)
        start = date(2026, 1, 1) + timedelta(days=rng.randrange(300))
        sold = sorted((rng.randint(3, 240) for _ in names), reverse=True)
        stores = rng.sample(range(1, 60), rng.randint(1, 5))
        return {
            "stock": [
                {
                    "productId": f"P-{index:03}",
                    "productName": name,
                    "stockDus": rng.choice(
                        [0, rng.randint(1, 12), rng.randint(13, 90)]
                    ),
                    "minStockDus": rng.randint(4, 20),
                }
                for index, name in enumerate(names, 1)
            ],
            "receivables": [
                {
                    "customerRef": f"TOKO-{store:03}",
                    "totalBonRp": rng.randint(2, 90) * 50_000,
                    "oldestBonDate": (
                        start - timedelta(days=rng.randint(1, 40))
                    ).isoformat(),
                }
                for store in stores
            ],
            "salesSummary": {
                "periodStart": start.isoformat(),
                "periodEnd": (
                    start + timedelta(days=rng.choice([6, 13, 29]))
                ).isoformat(),
                "totalDus": sum(sold),
                "topProducts": [
                    {"productName": name, "soldDus": count}
                    for name, count in zip(names, sold, strict=True)
                ],
            },
        }

    def row(
        self,
        payload: ChatRequest,
        documents: list[RagDocument],
        reply: ChatReply,
        group: str,
        checks: tuple[str, ...],
    ) -> dict:
        captured = {}

        def capture(chain, prompt, instruction, schema):
            captured["messages"] = chat_messages(prompt, instruction, schema)
            return ChatReply(intent="lainnya", answerType="out_of_scope", answer="-")

        with patch("app.llm.ask_chain", capture):
            ask_llm(payload, documents)
        system, user = captured["messages"]
        kind = "documents" if documents else "context"
        assert self.systems.setdefault(kind, system["content"]) == system["content"]
        target = reply.model_dump(mode="json")
        return {
            "kind": kind,
            "group": group,
            "question": payload.question,
            "user": user["content"],
            "target": json.dumps(target, ensure_ascii=False),
            "checks": {name: target[name] for name in checks},
        }

    def payload(self, question: str, context: dict) -> ChatRequest:
        return ChatRequest.model_validate(
            {
                "sessionId": str(uuid.UUID(int=0)),
                "question": question,
                "context": context,
            }
        )

    def reply(self, documents: list[RagDocument], **values) -> ChatReply:
        if documents:
            return GroundedReply(**{"referenceId": None, **values})
        return ChatReply(**values)

    def business(
        self,
        question: str,
        intent: str,
        context: dict,
        group: str,
        checks: tuple[str, ...],
        answerable: bool = True,
    ) -> dict:
        payload = self.payload(question, context)
        answer = ANSWERS[intent](payload) if answerable else None
        reply = ChatReply(
            intent=intent,
            answerType="data" if answer else "no_data",
            answer=answer or NO_DATA,
        )
        return self.row(payload, [], reply, group, checks)

    def refusal(self, question: str, context: dict, group: str) -> dict:
        documents = matching_documents(question, self.rag)
        reply = self.reply(
            documents, intent="lainnya", answerType="out_of_scope", answer=OUT_OF_SCOPE
        )
        return self.row(
            self.payload(question, context),
            documents,
            reply,
            group,
            ("intent", "answerType"),
        )

    def guide(
        self, question: str, fragment: str, context: dict, shuffle: bool
    ) -> dict | None:
        documents = matching_documents(question, self.rag)
        if shuffle:
            # Retrieval usually ranks the right passage first. Without shuffling the
            # model would learn to always cite id 1.
            self.random.shuffle(documents)
        for index, document in enumerate(documents, 1):
            if fragment in document.text.casefold():
                heading, _, body = document.text.removeprefix("## ").partition("? ")
                sentence = best_sentence(question, body or heading)
                reply = GroundedReply(
                    intent=guide_intent(document),
                    answerType="data",
                    # The service replaces this with the full passage.
                    answer=sentence[:MAX_SHORT_ANSWER],
                    referenceId=index,
                )
                return self.row(
                    self.payload(question, context),
                    documents,
                    reply,
                    "panduan",
                    ("answerType", "referenceId"),
                )
        return None


def guide_intent(document: RagDocument) -> str:
    heading = document.text.partition("?")[0]
    if re.search(r"bon\b|piutang|cash|keuangan", heading, re.IGNORECASE):
        return "pembayaran"
    if re.search(r"penjualan|terjual|permintaan|pesanan", heading, re.IGNORECASE):
        return "penjualan"
    return "stok"


def named_row(
    builder: Builder, template: str, intent: str, names: list[str], present: bool
) -> dict:
    """One question about a product or store that is, or is not, in the context."""
    rng = builder.random
    if intent == "pembayaran":
        context = builder.context(names)
        refs = [bill["customerRef"] for bill in context["receivables"]]
        stores = [f"TOKO-{store:03}" for store in range(1, 60)]
        name = rng.choice(refs if present else [s for s in stores if s not in refs])
    else:
        name = names[0]
        context = builder.context(
            names,
            include=name if present else None,
            exclude=None if present else name,
        )
    question = template.format(p=name.lower(), c=name)
    if should_search_documents(question):
        raise ValueError(f"Template opens the guides: {question}")
    return builder.business(
        question,
        intent,
        context,
        "sebut_nama",
        ("intent", "answerType", "answer"),
        present,
    )


def named_train_rows(builder: Builder) -> list[dict]:
    templates = {
        "stok": STOCK_TEMPLATES,
        "penjualan": SALES_TEMPLATES,
        "pembayaran": BILL_TEMPLATES,
    }
    return [
        named_row(
            builder,
            template,
            intent,
            builder.random.sample(NAME_POOL, 12),
            present=index < ROWS_PER_TEMPLATE * PRESENT_SHARE,
        )
        for intent, texts in templates.items()
        for template in texts
        for index in range(ROWS_PER_TEMPLATE)
    ]


def named_test_rows(builder: Builder) -> list[dict]:
    products = TEST_PRODUCTS[:5]
    return [
        named_row(
            builder,
            template,
            intent,
            [name, *(other for other in products if other != name)],
            present,
        )
        for intent, texts in TEST_TEMPLATES.items()
        for template in texts
        for name in products
        for present in (True, False)
    ]


def train_rows(builder: Builder, held_out: set[str]) -> list[dict]:
    rows = []
    for item in read_csv(INTENT_DATA / "train.csv"):
        question, intent = item["text"], item["intent"]
        if normalize(question) in held_out | SKIPPED:
            continue
        if intent == "lainnya":
            rows.append(builder.refusal(question, builder.context(PRODUCTS), "tolak"))
            continue
        if should_search_documents(question):
            continue  # guide_questions.csv covers these with a known passage.
        answerable = not NOT_IN_CONTEXT[intent].search(question.casefold())
        product = PRODUCT_WORDS.search(question.casefold())
        for present in (True, False) if product and answerable else (answerable,):
            name = product.group().title() if product else None
            context = builder.context(
                PRODUCTS,
                include=name if present else None,
                exclude=None if present else name,
            )
            rows.append(
                builder.business(
                    question, intent, context, "usaha", ("intent",), present
                )
            )
    for item in read_csv(HERE / "data" / "lookalike_questions.csv"):
        if normalize(item["text"]) not in held_out:
            rows.append(
                builder.refusal(item["text"], builder.context(PRODUCTS), "tolak")
            )
    for item in read_csv(HERE / "data" / "guide_questions.csv"):
        if normalize(item["text"]) in held_out:
            continue
        for shuffle in (False, True):
            row = builder.guide(
                item["text"],
                item["heading"].casefold(),
                builder.context(PRODUCTS),
                shuffle,
            )
            if row:
                rows.append(row)
            else:
                print("no passage:", item["text"])
                break
    rows += named_train_rows(builder)
    for question in CONDITION_QUESTIONS:
        for _ in range(3):
            payload = builder.payload(question, builder.context(PRODUCTS))
            rows.append(
                builder.row(payload, [], condition_reply(payload), "usaha", ("intent",))
            )
    return rows


def test_rows(builder: Builder) -> list[dict]:
    rows, seen = [], set()
    for name in ("test", "test_audit", "test_mirip"):
        for item in read_csv(INTENT_DATA / f"{name}.csv"):
            if normalize(item["text"]) in seen:
                continue
            seen.add(normalize(item["text"]))
            context = builder.context(TEST_PRODUCTS)
            if item["intent"] == "lainnya":
                rows.append(builder.refusal(item["text"], context, "tolak"))
            elif not should_search_documents(item["text"]):
                # Only the intent is labelled by people, so only that is scored.
                rows.append(
                    builder.business(
                        item["text"], item["intent"], context, "usaha", ("intent",)
                    )
                )
    for question in (*OUT_OF_SCOPE_QUESTIONS, *LOOKALIKE_QUESTIONS):
        if normalize(question) not in seen:
            seen.add(normalize(question))
            rows.append(
                builder.refusal(question, builder.context(TEST_PRODUCTS), "tolak")
            )
    for question, fragment in GUIDES.items():
        row = builder.guide(question, fragment, builder.context(TEST_PRODUCTS), False)
        if row:
            rows.append(row)
        else:
            print("no passage in test:", question)
    return rows + named_test_rows(builder)


def held_out_questions() -> set[str]:
    questions = [*GUIDES, *LOOKALIKE_QUESTIONS, *OUT_OF_SCOPE_QUESTIONS]
    for name in ("test", "test_audit", "test_mirip"):
        questions += [item["text"] for item in read_csv(INTENT_DATA / f"{name}.csv")]
    return {normalize(question) for question in questions}


def build(rag: RagIndex) -> dict:
    builder = Builder(rag)
    test = test_rows(builder)
    rows = train_rows(builder, held_out_questions())
    # Near copies of a test question would inflate the test scores. Questions made
    # from templates differ by product and store, so they are compared exactly.
    test_questions = {r["question"] for r in test if r["group"] != "sebut_nama"}
    copies = {
        question
        for question in {row["question"] for row in rows}
        if any(
            similarity(question, other) >= MAX_SIMILARITY for other in test_questions
        )
    }
    print(f"dropped {len(copies)} training questions that resemble test questions")
    rows = [row for row in rows if row["question"] not in copies]
    assert not {r["question"] for r in test} & {r["question"] for r in rows}
    # Split by question, so copies with another context stay on one side.
    questions = sorted({row["question"] for row in rows})
    builder.random.shuffle(questions)
    validation = set(questions[: round(len(questions) * VALIDATION_SHARE)])
    builder.random.shuffle(rows)
    return {
        "systems": builder.systems,
        "train": [row for row in rows if row["question"] not in validation],
        "validation": [row for row in rows if row["question"] in validation],
        "test": test,
    }


def main() -> None:
    env = {
        "LLM_PROVIDER": "openai-compatible",
        "LLM_BASE_URL": "https://example.invalid/v1",
        "LLM_MODEL": "none",
        "LLM_API_KEY": "none",
    }
    embedder = LocalEmbedder()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        path = Path(folder) / "index"
        build_index(Path("knowledge/byn"), path, embedder)
        with (
            closing(chromadb.PersistentClient(path=str(path))) as client,
            patch.dict(os.environ, env),
        ):
            data = build(RagIndex(client, embedder, embedder.default_threshold))
    OUTPUT.write_text(
        json.dumps(data, ensure_ascii=False, indent=0) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for split in ("train", "validation", "test"):
        groups = Counter((row["group"], row["kind"]) for row in data[split])
        print(split, len(data[split]), dict(groups))


if __name__ == "__main__":
    main()
