import os
from datetime import UTC, datetime
from hmac import compare_digest
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.security import APIKeyHeader

from .chat_models import MAX_ANSWER_LENGTH, ChatRequest, ChatResponse
from .contracts import ApiResponse, ContractError, JsonRoute
from .llm import ask_llm

router = APIRouter(
    prefix="/api/v1", tags=["AI Business Assistant"], route_class=JsonRoute
)
service_key = APIKeyHeader(name="X-API-Key", auto_error=False)
MAX_SOURCE_LENGTH = 500


def check_service_key(token: Annotated[str | None, Depends(service_key)]) -> None:
    expected = os.getenv("AI_SERVICE_API_KEY", "").strip()
    if not expected:
        raise ContractError(500, "99", "Autentikasi layanan AI belum dikonfigurasi.")
    if not token or not compare_digest(token.encode(), expected.encode()):
        raise ContractError(401, "16", "API key tidak valid.")


@router.post(
    "/chat",
    dependencies=[Depends(check_service_key)],
    responses={
        400: {
            "model": ApiResponse[None],
            "description": "Field wajib kosong atau format tidak valid",
        },
        401: {"model": ApiResponse[None], "description": "API key tidak valid"},
        415: {
            "model": ApiResponse[None],
            "description": "Content-Type harus application/json",
        },
        429: {"model": ApiResponse[None], "description": "Kuota LLM habis"},
        "4XX": {"model": ApiResponse[None]},
        500: {
            "model": ApiResponse[None],
            "description": "Kesalahan internal layanan AI",
        },
        503: {
            "model": ApiResponse[None],
            "description": "Layanan LLM tidak tersedia atau timeout",
        },
    },
)
def chat(payload: ChatRequest, request: Request) -> ApiResponse[ChatResponse]:
    reply, source = ask_llm(payload, getattr(request.app.state, "rag", None))
    relevant_context = {
        "stok": payload.context.stock,
        "penjualan": payload.context.salesSummary,
        "pembayaran": payload.context.receivables,
    }
    intent, answer_type, answer = reply.intent, reply.answerType, reply.answer
    if intent == "lainnya" or answer_type == "out_of_scope":
        intent = "lainnya"
        answer_type = "out_of_scope"
        answer = "Saya bisa membantu menjawab pertanyaan tentang stok, penjualan, dan pembayaran BYN."
    elif answer_type == "no_data" or (not relevant_context[intent] and source is None):
        answer_type = "no_data"
        answer = "Maaf, data tersebut tidak tersedia di aplikasi."
    elif source:
        if len(source) > MAX_SOURCE_LENGTH:
            source = f"…{source[-(MAX_SOURCE_LENGTH - 1) :]}"
        reference = f"\n\nSumber: {source}"
        answer = f"{answer[: MAX_ANSWER_LENGTH - len(reference)].rstrip()}{reference}"

    return ApiResponse(
        responseMessage="Jawaban berhasil dibuat.",
        responseCode="00",
        data=ChatResponse(
            sessionId=payload.sessionId,
            answer=answer,
            intent=intent,
            answerType=answer_type,
            generatedAt=datetime.now(UTC),
        ),
    )
