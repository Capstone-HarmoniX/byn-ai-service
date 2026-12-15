import logging
import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .chat import router as chat_router
from .contracts import ApiResponse, ContractError, check_service_key
from .dashboard import router as dashboard_router
from .forecast_model import load_forecast_model
from .intent_model import load_intent_model
from .llm import read_llm_chain
from .predict import router as predict_router
from .rag.embeddings import LocalEmbedder
from .rag.vectorstore import open_rag_index
from .security import TrafficGuard, docs_enabled, environment, validate_settings

logger = logging.getLogger(__name__)


def configure_logging() -> None:
    app_logger = logging.getLogger("app")
    if not app_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        app_logger.addHandler(handler)
    level = os.getenv("LOG_LEVEL", "INFO").strip().upper()
    app_logger.setLevel(logging.getLevelNamesMapping().get(level, logging.INFO))


@asynccontextmanager
async def lifespan(service: FastAPI):
    configure_logging()
    service.state.forecast = load_forecast_model(
        verify=service.state.mode != "development"
    )
    service.state.intent = load_intent_model()
    index = open_rag_index()
    service.state.rag = index
    try:
        yield
    finally:
        if index:
            index.close()


class HealthStatus(BaseModel):
    status: Literal["ok"] = "ok"
    modelLoaded: bool
    llmConfigured: bool
    ragLoaded: bool
    embeddingProvider: Literal["local", "gemini"] | None


async def contract_error(_request: Request, error: ContractError) -> JSONResponse:
    return JSONResponse(status_code=error.status, content=error.body.model_dump())


async def validation_error(
    request: Request, error: RequestValidationError
) -> JSONResponse:
    item = error.errors()[0]
    path = item["loc"][1:]
    if item["type"] == "extra_forbidden":
        path = path[:-1]
    field = ".".join(str(part) for part in path) or "request body"
    if item["type"] in {"missing", "string_too_short", "too_short"}:
        return await contract_error(
            request, ContractError(400, "11", f"{field} tidak boleh kosong.")
        )
    return await contract_error(
        request, ContractError(400, "12", f"Format {field} tidak valid.")
    )


async def unexpected_error(request: Request, error: Exception) -> JSONResponse:
    logger.error("Unhandled error: %s", type(error).__name__)
    return await contract_error(
        request, ContractError(500, "99", "Kesalahan internal layanan AI.")
    )


async def health() -> dict[str, str]:
    return {"status": "ok"}


async def service_health(request: Request) -> ApiResponse[HealthStatus]:
    rag = getattr(request.app.state, "rag", None)
    ready = bool(rag and rag.limit)
    return ApiResponse(
        responseMessage="Layanan aktif.",
        responseCode="00",
        data=HealthStatus(
            modelLoaded=getattr(request.app.state, "forecast", None) is not None,
            llmConfigured=bool(read_llm_chain()),
            ragLoaded=ready,
            embeddingProvider=(
                "local" if isinstance(rag.embedder, LocalEmbedder) else "gemini"
            )
            if ready
            else None,
        ),
    )


def create_app() -> FastAPI:
    mode = environment()
    enabled = docs_enabled(mode)
    service = FastAPI(
        title="BYN AI Service",
        lifespan=lifespan,
        openapi_url="/openapi.json" if enabled else None,
        docs_url="/docs" if enabled else None,
        redoc_url="/redoc" if enabled else None,
        swagger_ui_parameters={"validatorUrl": None, "persistAuthorization": False},
    )
    service.state.mode = mode
    service.state.dashboard_users = validate_settings(mode)
    service.add_middleware(TrafficGuard, mode=mode)
    service.add_exception_handler(ContractError, contract_error)
    service.add_exception_handler(RequestValidationError, validation_error)
    service.add_exception_handler(Exception, unexpected_error)
    for router in (chat_router, predict_router, dashboard_router):
        service.include_router(router)
    service.add_api_route("/health", health, include_in_schema=False)
    service.add_api_route(
        "/api/v1/health",
        service_health,
        tags=["Health"],
        dependencies=[Depends(check_service_key)] if mode == "production" else [],
    )
    return service


app = create_app()
