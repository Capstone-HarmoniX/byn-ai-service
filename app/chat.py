import logging
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, Request

from .chat_models import MAX_ANSWER_LENGTH, ChatReply, ChatRequest, ChatResponse
from .contracts import ApiResponse, ContractError, JsonRoute, check_service_key
from .fallback import (
    condition_question,
    condition_reply,
    fallback_enabled,
    fallback_reply,
)
from .llm import ask_llm, matching_documents, read_llm_chain, topic_intent
from .rag.chunking import RagDocument

logger = logging.getLogger(__name__)
router = APIRouter(
    prefix="/api/v1", tags=["AI Business Assistant"], route_class=JsonRoute
)
MAX_SOURCE_LENGTH = 500
OUT_OF_SCOPE = "Saya bisa membantu menjawab pertanyaan tentang stok, penjualan, dan pembayaran BYN."
NO_DATA = "Maaf, data tersebut tidak tersedia di aplikasi."


def cite(answer: str, source: str) -> str:
    if len(source) > MAX_SOURCE_LENGTH:
        source = f"…{source[-(MAX_SOURCE_LENGTH - 1) :]}"
    reference = f"\n\nSumber: {source}"
    return f"{answer[: MAX_ANSWER_LENGTH - len(reference)].rstrip()}{reference}"


def reply_from_document(question: str, document: RagDocument) -> ChatReply:
    text = document.text.strip()[:MAX_ANSWER_LENGTH].rstrip()
    return ChatReply(intent=topic_intent(question), answerType="data", answer=text)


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
    rag = getattr(request.app.state, "rag", None)
    document = None
    try:
        reply, document = ask_llm(payload, rag)
    except ContractError as error:
        # Only a configured LLM that is down or out of quota falls back. A missing
        # configuration must stay visible as an error.
        reply = None
        if error.body.responseCode in {"14", "15"} and read_llm_chain():
            found = matching_documents(payload.question, rag)
            if found:
                document = found[0]
                reply = reply_from_document(payload.question, document)
                logger.warning(
                    "LLM unavailable (code %s); answered from document",
                    error.body.responseCode,
                )
            elif fallback_enabled():
                reply = fallback_reply(payload)
                if reply is not None:
                    logger.warning(
                        "LLM unavailable (code %s); answered from context",
                        error.body.responseCode,
                    )
        if reply is None:
            raise
    relevant_context = {
        "stok": payload.context.stock,
        "penjualan": payload.context.salesSummary,
        "pembayaran": payload.context.receivables,
    }
    intent, answer_type, answer = reply.intent, reply.answerType, reply.answer
    if document is not None and answer_type == "data":
        answer = cite(answer, document.source)
    elif condition_question(payload.question) and (
        intent == "lainnya" or answer_type == "out_of_scope"
    ):
        summary = condition_reply(payload)
        if summary is None:
            intent = "lainnya"
            answer_type = "no_data"
            answer = NO_DATA
        else:
            intent, answer_type, answer = (
                summary.intent,
                summary.answerType,
                summary.answer,
            )
    elif intent == "lainnya" or answer_type == "out_of_scope":
        intent = "lainnya"
        answer_type = "out_of_scope"
        answer = OUT_OF_SCOPE
    elif answer_type == "no_data" or not relevant_context[intent]:
        answer_type = "no_data"
        answer = NO_DATA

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
