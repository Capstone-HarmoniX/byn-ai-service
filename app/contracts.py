import os
from collections.abc import Awaitable, Callable
from hmac import compare_digest
from typing import Annotated, Generic, TypeVar

from fastapi import Depends, Request, Response
from fastapi.routing import APIRoute
from fastapi.security import APIKeyHeader
from pydantic import BaseModel

Data = TypeVar("Data")
service_key = APIKeyHeader(name="X-API-Key", auto_error=False)


class ApiResponse(BaseModel, Generic[Data]):
    responseMessage: str
    responseCode: str
    data: Data


class ContractError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.body = ApiResponse[None](
            responseCode=code, responseMessage=message, data=None
        )


class JsonRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Awaitable[Response]]:
        handler = super().get_route_handler()

        async def require_json(request: Request) -> Response:
            media_type = request.headers.get("content-type", "").partition(";")[0]
            if media_type.strip().lower() != "application/json":
                raise ContractError(415, "12", "Gunakan Content-Type application/json.")
            return await handler(request)

        return require_json


def check_service_key(token: Annotated[str | None, Depends(service_key)]) -> None:
    expected = os.getenv("AI_SERVICE_API_KEY", "").strip()
    if not expected:
        raise ContractError(500, "99", "Autentikasi layanan AI belum dikonfigurasi.")
    previous = os.getenv("AI_SERVICE_PREVIOUS_KEY", "").strip()
    supplied = (token or "").encode()
    current_ok = compare_digest(supplied, expected.encode())
    previous_ok = bool(previous) and compare_digest(supplied, previous.encode())
    if not (current_ok or previous_ok):
        raise ContractError(401, "16", "API key tidak valid.")
