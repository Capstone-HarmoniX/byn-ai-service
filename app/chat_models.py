from datetime import date, datetime
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)

MAX_CONTEXT_ITEMS = 50
Quantity = Annotated[int, Field(strict=True, ge=0, le=9007199254740991)]
Name = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)
]
MAX_ANSWER_LENGTH = 2000
Intent = Literal["stok", "penjualan", "pembayaran", "lainnya"]
# What the service returns. The LLM schema keeps the four topics above, because the
# local model in training/llm was trained on them.
ChatIntent = Literal[
    "stok", "penjualan", "pembayaran", "pemesanan", "panduan", "lainnya"
]
AnswerType = Literal["data", "no_data", "out_of_scope"]


def parse_date(value: object) -> date:
    if isinstance(value, str):
        try:
            parsed = date.fromisoformat(value)
            if parsed.isoformat() == value:
                return parsed
        except ValueError:
            pass
    raise ValueError("Gunakan tanggal berformat YYYY-MM-DD.")


CalendarDate = Annotated[date, BeforeValidator(parse_date)]


class ChatInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StockItem(ChatInput):
    productId: Name
    productName: Name
    stockDus: Quantity
    minStockDus: Quantity


class Receivable(ChatInput):
    customerRef: Name
    totalBonRp: Quantity
    oldestBonDate: CalendarDate


class TopProduct(ChatInput):
    productName: Name
    soldDus: Quantity


class SalesSummary(ChatInput):
    periodStart: CalendarDate
    periodEnd: CalendarDate
    totalDus: Quantity
    topProducts: Annotated[list[TopProduct], Field(max_length=MAX_CONTEXT_ITEMS)]

    @model_validator(mode="after")
    def validate_period(self) -> Self:
        if self.periodEnd < self.periodStart:
            raise ValueError("Akhir periode tidak boleh sebelum awal periode.")
        return self


class ChatContext(ChatInput):
    stock: Annotated[list[StockItem], Field(max_length=MAX_CONTEXT_ITEMS)] | None = None
    receivables: (
        Annotated[list[Receivable], Field(max_length=MAX_CONTEXT_ITEMS)] | None
    ) = None
    salesSummary: SalesSummary | None = None

    @model_validator(mode="after")
    def require_context(self) -> Self:
        if (
            self.stock is None
            and self.receivables is None
            and self.salesSummary is None
        ):
            raise ValueError("Sertakan setidaknya satu bagian konteks.")
        return self


class ChatRequest(ChatInput):
    sessionId: UUID
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)
    ]
    context: ChatContext


class ChatReply(ChatInput):
    intent: Intent
    answerType: AnswerType
    answer: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=MAX_ANSWER_LENGTH
        ),
    ]


class ChatResponse(ChatReply):
    intent: ChatIntent
    sessionId: UUID
    generatedAt: datetime


class GroundedReply(ChatReply):
    referenceId: Annotated[int, Field(strict=True)] | None
