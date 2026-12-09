import logging
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, Request

from .chat_models import MAX_ANSWER_LENGTH, ChatRequest, ChatResponse
from .contracts import ApiResponse, ContractError, JsonRoute, check_service_key
from .fallback import fallback_enabled, fallback_reply
from .llm import ask_llm, read_llm_config

logger = logging.getLogger(__name__)
router = APIRouter(
    prefix="/api/v1", tags=["AI Business Assistant"], route_class=JsonRoute
)
MAX_SOURCE_LENGTH = 500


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
    try:
        reply, source = ask_llm(payload, getattr(request.app.state, "rag", None))
    except ContractError as error:
        # Only a configured LLM that is down or out of quota falls back; a missing
        # configuration must stay visible as an error.
        reply = None
        if (
            fallback_enabled()
            and error.body.responseCode in {"14", "15"}
            and read_llm_config() is not None
        ):
            reply = fallback_reply(payload)
        if reply is None:
            raise
        logger.warning(
            "LLM unavailable (code %s); answered from context", error.body.responseCode
        )
        source = None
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
