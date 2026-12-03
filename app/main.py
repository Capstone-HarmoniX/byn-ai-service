import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .chat import router as chat_router
from .contracts import ApiResponse, ContractError
from .llm import read_llm_config
from .predict import router as predict_router
from .rag.vectorstore import open_rag_index

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(service: FastAPI):
    index = open_rag_index()
    service.state.rag = index
    try:
        yield
    finally:
        if index:
            index.close()


app = FastAPI(title="BYN AI Service", lifespan=lifespan)
app.include_router(chat_router)
app.include_router(predict_router)


class HealthStatus(BaseModel):
    status: Literal["ok"] = "ok"
    modelLoaded: bool
    llmConfigured: bool


@app.exception_handler(ContractError)
async def contract_error(_request: Request, error: ContractError) -> JSONResponse:
    return JSONResponse(status_code=error.status, content=error.body.model_dump())


@app.exception_handler(RequestValidationError)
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


@app.exception_handler(Exception)
async def unexpected_error(request: Request, error: Exception) -> JSONResponse:
    logger.error("Unhandled error: %s", type(error).__name__)
    return await contract_error(
        request, ContractError(500, "99", "Kesalahan internal layanan AI.")
    )


@app.get("/health", include_in_schema=False)
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/v1/health", tags=["Health"])
async def service_health() -> ApiResponse[HealthStatus]:
    return ApiResponse(
        responseMessage="Layanan aktif.",
        responseCode="00",
        data=HealthStatus(
            modelLoaded=False, llmConfigured=read_llm_config() is not None
        ),
    )
