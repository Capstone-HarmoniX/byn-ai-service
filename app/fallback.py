"""Template answers from the request context, used when the LLM is unavailable.

Enabled with CHAT_FALLBACK=true. Only stock, sales, and receivable questions
that the context can answer get a reply; anything else keeps the LLM error.
"""

import os
import re
from datetime import date

from .chat_models import ChatReply, ChatRequest, Intent

MAX_ITEMS = 10
NOTE = "\n\nCatatan: dijawab langsung dari data aplikasi karena layanan AI sedang tidak tersedia."
NO_DATA = "Maaf, data tersebut tidak tersedia di aplikasi."
MONTHS = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "Mei",
    "Jun",
    "Jul",
    "Agu",
    "Sep",
    "Okt",
    "Nov",
    "Des",
]
TOPICS: dict[Intent, re.Pattern[str]] = {
    "stok": re.compile(
        r"stok|stock|persediaan|habis|minimum|menipis|kritis|sisa", re.IGNORECASE
    ),
    "penjualan": re.compile(
        r"jual|terjual|penjualan|laris|omzet|total dus", re.IGNORECASE
    ),
    "pembayaran": re.compile(
        r"\bbon\b|lunas|piutang|tempo|utang|hutang|bayar|tagih", re.IGNORECASE
    ),
}
LOW_STOCK = re.compile(r"habis|minimum|menipis|kritis|di bawah", re.IGNORECASE)


def fallback_enabled() -> bool:
    return os.getenv("CHAT_FALLBACK", "").strip().lower() in {"1", "true", "yes"}


def rupiah(amount: int) -> str:
    return f"Rp{amount:,}".replace(",", ".")


def short_date(value: date) -> str:
    return f"{value.day} {MONTHS[value.month - 1]} {value.year}"


def more(total: int) -> str:
    return f" dan {total - MAX_ITEMS} lainnya" if total > MAX_ITEMS else ""


def stock_answer(payload: ChatRequest) -> str | None:
    items = payload.context.stock
    if not items:
        return None
    question = payload.question.casefold()
    named = [
        item
        for item in items
        if item.productName.casefold() in question
        or item.productId.casefold() in question
    ]
    if named:
        return " ".join(
            f"Stok {item.productName}: {item.stockDus} dus "
            f"(stok minimum {item.minStockDus} dus)."
            for item in named[:MAX_ITEMS]
        )
    if LOW_STOCK.search(question):
        low = [item for item in items if item.stockDus < item.minStockDus]
        if not low:
            return "Tidak ada produk di bawah stok minimum."
        listed = ", ".join(
            f"{item.productName} ({item.stockDus} dus, minimum {item.minStockDus} dus)"
            for item in low[:MAX_ITEMS]
        )
        return f"Produk di bawah stok minimum: {listed}{more(len(low))}."
    listed = ", ".join(
        f"{item.productName} {item.stockDus} dus" for item in items[:MAX_ITEMS]
    )
    return f"Stok saat ini: {listed}{more(len(items))}."


def sales_answer(payload: ChatRequest) -> str | None:
    summary = payload.context.salesSummary
    if not summary:
        return None
    text = (
        f"Penjualan {short_date(summary.periodStart)} sampai "
        f"{short_date(summary.periodEnd)}: total {summary.totalDus} dus."
    )
    if summary.topProducts:
        top = ", ".join(
            f"{item.productName} {item.soldDus} dus"
            for item in summary.topProducts[:MAX_ITEMS]
        )
        text += f" Produk terlaris: {top}."
    return text


def receivables_answer(payload: ChatRequest) -> str | None:
    items = payload.context.receivables
    if not items:
        return None
    total = sum(item.totalBonRp for item in items)
    listed = ", ".join(
        f"{item.customerRef} {rupiah(item.totalBonRp)} "
        f"(sejak {short_date(item.oldestBonDate)})"
        for item in items[:MAX_ITEMS]
    )
    return (
        f"{len(items)} toko masih bon dengan total {rupiah(total)}: "
        f"{listed}{more(len(items))}."
    )


ANSWERS = {
    "stok": stock_answer,
    "penjualan": sales_answer,
    "pembayaran": receivables_answer,
}


def condition_question(question: str) -> bool:
    return re.search(r"\bkondisi(?:nya)?\b", question, re.IGNORECASE) is not None


def condition_reply(payload: ChatRequest) -> ChatReply | None:
    """Summary of whatever context is present, without the outage note."""
    parts: list[str] = []
    intent: Intent | None = None
    for name in ("stok", "penjualan", "pembayaran"):
        text = ANSWERS[name](payload)
        if text:
            parts.append(text)
            intent = intent or name
    if intent is None:
        return None
    return ChatReply(intent=intent, answerType="data", answer=" ".join(parts))


def fallback_reply(payload: ChatRequest) -> ChatReply | None:
    matched: list[Intent] = [
        intent for intent, pattern in TOPICS.items() if pattern.search(payload.question)
    ]
    if not matched:
        return None
    parts = [
        (intent, text)
        for intent in matched
        if (text := ANSWERS[intent](payload)) is not None
    ]
    if not parts:
        return ChatReply(intent=matched[0], answerType="no_data", answer=NO_DATA)
    answer = " ".join(text for _, text in parts) + NOTE
    return ChatReply(intent=parts[0][0], answerType="data", answer=answer)
