from collections.abc import Awaitable, Callable
from typing import Generic, TypeVar

from fastapi import Request, Response
from fastapi.routing import APIRoute
from pydantic import BaseModel

Data = TypeVar("Data")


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
