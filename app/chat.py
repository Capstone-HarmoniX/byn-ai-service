import logging
import re
import time
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, Request

from .chat_models import (
    MAX_ANSWER_LENGTH,
    AnswerType,
    ChatIntent,
    ChatReply,
    ChatRequest,
    ChatResponse,
)
from .complaints import forward_complaint
from .contracts import ApiResponse, ContractError, JsonRoute, check_service_key
from .fallback import (
    condition_question,
    condition_reply,
    fallback_enabled,
    fallback_reply,
    verified_answer,
)
from .intent_model import IntentModel, Route
from .llm import (
    LIVE_QUANTITY_QUESTION,
    ask_llm,
    matching_documents,
    read_llm_chain,
    search_documents,
    should_search_documents,
    topic_intent,
)
from .rag.chunking import RagDocument
from .rag.reranker import covers_question
from .rag.vectorstore import RagIndex

logger = logging.getLogger(__name__)
router = APIRouter(
    prefix="/api/v1", tags=["AI Business Assistant"], route_class=JsonRoute
)
MAX_SOURCE_LENGTH = 500
OUT_OF_SCOPE = "Saya bisa membantu menjawab pertanyaan tentang stok, penjualan, dan pembayaran BYN."
NO_DATA = "Maaf, data tersebut tidak tersedia di aplikasi."
ORDER_IN_APP = (
    "Chatbot belum bisa membuat atau mengecek pesanan. "
    "Silakan buka menu Pesanan di aplikasi BYN."
)
COMPLAINT_SENT = (
    "Keluhan Anda sudah diteruskan ke pemilik usaha. Mohon maaf atas kendalanya."
)
COMPLAINT_NOT_SENT = (
    "Maaf, keluhan belum berhasil diteruskan. Silakan hubungi pemilik usaha langsung."
)
COMPLAINT_HINT = (
    ' Jika ini keluhan, kirim ulang dengan awalan "Keluhan:" '
    "agar diteruskan ke pemilik usaha."
)
# Lets people forward a complaint that the classifier is not sure about.
COMPLAINT_PREFIX = re.compile(r"\s*(?:keluhan|komplain)\s*:\s*(?=\S)", re.IGNORECASE)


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
    started = time.perf_counter()
    try:
        return answer_chat(payload, request)
    finally:
        logger.info("chat duration_ms=%.1f", (time.perf_counter() - started) * 1000)


def response(
    payload: ChatRequest, mode: str, intent: ChatIntent, kind: AnswerType, answer: str
) -> ApiResponse[ChatResponse]:
    logger.info("chat mode=%s intent=%s type=%s", mode, intent, kind)
    return ApiResponse(
        responseMessage="Jawaban berhasil dibuat.",
        responseCode="00",
        data=ChatResponse(
            sessionId=payload.sessionId,
            answer=answer,
            intent=intent,
            answerType=kind,
            generatedAt=datetime.now(UTC),
        ),
    )


def find_route(
    question: str, classifier: IntentModel | None
) -> tuple[Route | None, bool]:
    if COMPLAINT_PREFIX.match(question):
        return "keluhan", True
    if classifier is None:
        return None, False
    route, sure = classifier.route(question)
    if route == "pemesanan" and LIVE_QUANTITY_QUESTION.search(question):
        return None, False
    return route, sure


def answer_order(
    payload: ChatRequest, rag: RagIndex | None
) -> ApiResponse[ChatResponse]:
    """Orders are not in the chat context, so only the guides can answer."""
    found = search_documents(payload.question, rag) if read_llm_chain() else []
    try:
        reply, document = ask_llm(payload, found)
    except ContractError:
        if not found or not covers_question(payload.question, found):
            raise
        reply, document = None, found[0]
        logger.warning("LLM unavailable; answered from document")
    if document is not None:
        answer = cite(document.text.strip(), document.source)
        return response(payload, "order_guide", "pemesanan", "data", answer)
    if reply is not None and reply.answerType == "out_of_scope":
        return response(payload, "llm", "lainnya", "out_of_scope", OUT_OF_SCOPE)
    return response(payload, "order", "pemesanan", "no_data", ORDER_IN_APP)


def answer_chat(payload: ChatRequest, request: Request) -> ApiResponse[ChatResponse]:
    rag = getattr(request.app.state, "rag", None)
    route, sure = find_route(
        payload.question, getattr(request.app.state, "intent", None)
    )
    if sure and route == "keluhan":
        if forward_complaint(COMPLAINT_PREFIX.sub("", payload.question, count=1)):
            return response(payload, "complaint", "keluhan", "data", COMPLAINT_SENT)
        return response(
            payload, "complaint_failed", "keluhan", "no_data", COMPLAINT_NOT_SENT
        )
    if sure and route == "pemesanan":
        return answer_order(payload, rag)

    found = matching_documents(payload.question, rag) if read_llm_chain() else []
    # The LLM sees every passage. Without its approval, only quote one that
    # covers the subject of the question.
    guides = found if found and covers_question(payload.question, found) else []
    document = None
    mode = "llm"
    try:
        reply, document = ask_llm(payload, found)
    except ContractError as error:
        # Only a configured LLM that is down or out of quota falls back. A missing
        # configuration must stay visible as an error.
        reply = None
        if error.body.responseCode in {"14", "15"} and read_llm_chain():
            if guides:
                mode = "guide_fallback"
                document = guides[0]
                reply = reply_from_document(payload.question, document)
                logger.warning(
                    "LLM unavailable (code %s); answered from document",
                    error.body.responseCode,
                )
            elif fallback_enabled() and not should_search_documents(payload.question):
                mode = "context_fallback"
                reply = fallback_reply(
                    payload, getattr(request.app.state, "intent", None)
                )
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
        mode = "guide" if mode == "llm" else mode
        answer = cite(answer, document.source)
    elif condition_question(payload.question) and (
        intent == "lainnya" or answer_type == "out_of_scope"
    ):
        mode = "summary"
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
    elif guides and answer_type == "data" and not relevant_context[intent]:
        mode = "guide"
        answer = cite(guides[0].text, guides[0].source)
    elif answer_type == "no_data" or not relevant_context[intent]:
        answer_type = "no_data"
        answer = NO_DATA
    elif mode == "llm":
        verified = verified_answer(payload, reply)
        if should_search_documents(payload.question) and verified != answer:
            if guides:
                answer = cite(guides[0].text, guides[0].source)
                mode = "guide"
            else:
                answer_type, answer = "no_data", NO_DATA
        elif verified:
            mode = "verified" if verified == answer else "context_rendered"
            answer = verified
        else:
            answer_type, answer = "no_data", NO_DATA

    if route == "keluhan" and answer_type != "data":
        answer += COMPLAINT_HINT
    return response(payload, mode, intent, answer_type, answer)
