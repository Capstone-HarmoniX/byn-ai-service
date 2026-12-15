"""Render verified business data and optional outage replies from request context.

Enabled with CHAT_FALLBACK=true. Only stock, sales, and receivable questions
that the context can answer get a reply; anything else keeps the LLM error.
"""

import os
import re
from datetime import date

from .chat_models import MAX_ANSWER_LENGTH, ChatReply, ChatRequest, Intent, StockItem
from .intent_model import IntentModel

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
LOW_STOCK = re.compile(r"minimum|menipis|kritis|di bawah", re.IGNORECASE)
OUT_OF_STOCK = re.compile(r"\bhabis\b", re.IGNORECASE)
AFTER_SHIPMENT = re.compile(r"\bsetelah\s+(?:di)?kirim(?:kan)?\b", re.IGNORECASE)
SHIPMENT_QUANTITY = re.compile(r"(?<![\w.,+-])([0-9]+)\s+dus\b", re.IGNORECASE)
OLDEST_BILL = re.compile(r"\b(?:paling lama|tertua)\b", re.IGNORECASE)
BILL_AMOUNT = re.compile(r"\b(?:berapa|nominal|jumlah|total)\b", re.IGNORECASE)
MINIMUM_QUANTITY = re.compile(
    r"\bberapa\b.{0,40}\bstok minimum\b|\bstok minimum\b.{0,40}\bberapa\b",
    re.IGNORECASE,
)
PRODUCT_STOCK_QUERY = re.compile(
    r"\bberapa(?: dus)? (?:sisa )?stok "
    r"(?:(?:produk|barang)\s+|(?!(?:produk|barang)\b))"
    r"(?!(?:apa|mana|yang|ini|itu|semua|tersebut|saya|kita|saat|sekarang|kini|"
    r"hari|di|ada|tersedia|tersisa)\b)\w",
    re.IGNORECASE,
)


def bounded(text: str, suffix: str = "") -> str:
    limit = MAX_ANSWER_LENGTH - len(suffix)
    if len(text) > limit:
        text = text[: limit - 1].rsplit(" ", 1)[0] + "…"
    return text + suffix


def fallback_enabled() -> bool:
    return os.getenv("CHAT_FALLBACK", "").strip().lower() in {"1", "true", "yes"}


def rupiah(amount: int) -> str:
    return f"Rp{amount:,}".replace(",", ".")


def short_date(value: date) -> str:
    return f"{value.day} {MONTHS[value.month - 1]} {value.year}"


def more(total: int) -> str:
    return f" dan {total - MAX_ITEMS} lainnya" if total > MAX_ITEMS else ""


def mentions(question: str, value: str) -> bool:
    return bool(
        re.search(
            r"(?<!\w)" + re.escape(value.casefold()) + r"(?!\w)", question.casefold()
        )
    )


def named_stock(payload: ChatRequest) -> list[StockItem]:
    return [
        item
        for item in payload.context.stock or []
        if mentions(payload.question, item.productName)
        or mentions(payload.question, item.productId)
    ]


def stock_answer(payload: ChatRequest) -> str | None:
    items = payload.context.stock
    if not items:
        return None
    named = named_stock(payload)
    if not named and PRODUCT_STOCK_QUERY.search(payload.question):
        return None
    if MINIMUM_QUANTITY.search(payload.question):
        if not named:
            return None
        return " ".join(
            f"Stok minimum {item.productName}: {item.minStockDus} dus."
            for item in named[:MAX_ITEMS]
        )
    shipment = AFTER_SHIPMENT.search(payload.question)
    if shipment:
        quantities = SHIPMENT_QUANTITY.findall(payload.question[shipment.end() :])
        if len(named) != 1 or len(quantities) != 1:
            return None
        item = named[0]
        quantity = int(quantities[0])
        if quantity > item.stockDus:
            return f"Stok {item.productName} hanya {item.stockDus} dus. Pengiriman {quantity} dus melebihi stok."
        remaining = item.stockDus - quantity
        return f"Sisa stok {item.productName} setelah kirim {quantity} dus adalah {remaining} dus."
    if OUT_OF_STOCK.search(payload.question):
        empty = [item.productName for item in named or items if item.stockDus == 0]
        if not empty:
            return "Tidak ada produk yang stoknya habis pada data ini."
        return f"Stok habis: {', '.join(empty[:MAX_ITEMS])}{more(len(empty))}."
    if named:
        return " ".join(
            f"Stok {item.productName}: {item.stockDus} dus "
            f"(stok minimum {item.minStockDus} dus)."
            for item in named[:MAX_ITEMS]
        )
    if LOW_STOCK.search(payload.question):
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
    if not summary or re.search(r"\bom[zs]et\b", payload.question, re.IGNORECASE):
        return None
    named = [
        item
        for item in summary.topProducts
        if mentions(payload.question, item.productName)
    ]
    if named:
        sales = ", ".join(
            f"{item.productName} {item.soldDus} dus" for item in named[:MAX_ITEMS]
        )
        return (
            f"Penjualan {short_date(summary.periodStart)} sampai "
            f"{short_date(summary.periodEnd)}: {sales}{more(len(named))}."
        )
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
    bills = payload.context.receivables or []
    items = bills
    refs = set(re.findall(r"\btoko-\d+\b", payload.question.casefold()))
    refs.update(
        item.customerRef.casefold()
        for item in bills
        if mentions(payload.question, item.customerRef)
    )
    if refs:
        items = [item for item in bills if item.customerRef.casefold() in refs]
        if refs - {item.customerRef.casefold() for item in items}:
            return None
        if all(item.totalBonRp == 0 for item in items):
            stores = ", ".join(item.customerRef for item in items[:MAX_ITEMS])
            return f"Tidak ada bon tersisa untuk {stores}{more(len(items))}."
    items = [item for item in items if item.totalBonRp > 0]
    if not items:
        return None
    if OLDEST_BILL.search(payload.question):
        oldest = min(item.oldestBonDate for item in items)
        stores = [item.customerRef for item in items if item.oldestBonDate == oldest]
        return f"Bon tertua sejak {short_date(oldest)}: {', '.join(stores[:MAX_ITEMS])}{more(len(stores))}."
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


def verified_answer(payload: ChatRequest, reply: ChatReply) -> str | None:
    """Only emit facts constructed from the requested context, never free-form claims."""
    if condition_question(payload.question):
        summary = condition_reply(payload)
        return summary.answer if summary else None
    topics = [
        name for name, pattern in TOPICS.items() if pattern.search(payload.question)
    ]
    if len(topics) > 1:
        parts = [text for name in topics if (text := ANSWERS[name](payload))]
        return bounded(" ".join(parts)) if parts else None
    if topics and reply.intent not in topics:
        return None
    if reply.intent == "stok" and not (
        AFTER_SHIPMENT.search(payload.question)
        or OUT_OF_STOCK.search(payload.question)
        or MINIMUM_QUANTITY.search(payload.question)
    ):
        items = named_stock(payload)
        if not items and not PRODUCT_STOCK_QUERY.search(payload.question):
            items = payload.context.stock or []
        if len(items) == 1:
            item = items[0]
            compact = f"Stok {item.productName} {item.stockDus} dus."
            if reply.answer == compact:
                return compact
    elif reply.intent == "pembayaran" and not OLDEST_BILL.search(payload.question):
        bills = payload.context.receivables or []
        if len(bills) == 1 and bills[0].totalBonRp > 0 and receivables_answer(payload):
            bill = bills[0]
            amount = f"{bill.customerRef} memiliki bon {rupiah(bill.totalBonRp)}."
            status = f"{bill.customerRef} masih bon."
            if reply.answer == amount or (
                reply.answer == status and not BILL_AMOUNT.search(payload.question)
            ):
                return reply.answer
    render = ANSWERS.get(reply.intent)
    text = render(payload) if render else None
    return bounded(text) if text else None


def condition_question(question: str) -> bool:
    return bool(re.search(r"\bkondisi(?:nya)?\b", question, re.IGNORECASE)) and not any(
        pattern.search(question) for pattern in TOPICS.values()
    )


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
    return ChatReply(intent=intent, answerType="data", answer=bounded(" ".join(parts)))


def fallback_reply(
    payload: ChatRequest, classifier: IntentModel | None = None
) -> ChatReply | None:
    matched: list[Intent] = [
        intent for intent, pattern in TOPICS.items() if pattern.search(payload.question)
    ]
    if not matched and classifier:
        topic = classifier.business_topic(payload.question)
        matched = [topic] if topic else []
    if not matched:
        return None
    parts = [
        (intent, text)
        for intent in matched
        if (text := ANSWERS[intent](payload)) is not None
    ]
    if not parts:
        return ChatReply(intent=matched[0], answerType="no_data", answer=NO_DATA)
    answer = bounded(" ".join(text for _, text in parts), NOTE)
    return ChatReply(intent=parts[0][0], answerType="data", answer=answer)
