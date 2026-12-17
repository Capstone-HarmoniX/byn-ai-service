import asyncio
import logging
import os
from collections import OrderedDict
from time import monotonic
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .complaints import TELEGRAM_URL, telegram_settings
from .llm import read_llm_chain

logger = logging.getLogger(__name__)
MAX_BODY = 2 * 1024 * 1024


def environment() -> str:
    mode = os.getenv("APP_ENV", "development").strip().lower()
    if mode not in {"development", "demo", "production"}:
        raise ValueError("Invalid APP_ENV")
    return mode


def docs_enabled(mode: str) -> bool:
    value = os.getenv("ENABLE_DOCS", "").strip().lower()
    if value not in {"", "true", "false"}:
        raise ValueError("Invalid ENABLE_DOCS")
    return value == "true" if value else mode != "production"


def validate_settings(mode: str) -> frozenset[UUID]:
    if mode == "development":
        return frozenset()
    key = os.getenv("AI_SERVICE_API_KEY", "").strip()
    if not key or (mode == "production" and (len(key) < 32 or len(set(key)) < 8)):
        raise ValueError(
            "Configure a random AI_SERVICE_API_KEY (32+ characters in production)"
        )
    previous = os.getenv("AI_SERVICE_PREVIOUS_KEY", "").strip()
    if (
        mode == "production"
        and previous
        and (len(previous) < 32 or len(set(previous)) < 8)
    ):
        raise ValueError("Invalid AI_SERVICE_PREVIOUS_KEY")
    hosts = {
        h.strip().lower() for h in os.getenv("ALLOWED_UPSTREAM_HOSTS", "").split(",")
    }
    urls = [
        c.completions_url or "https://generativelanguage.googleapis.com"
        for c in read_llm_chain()
        if not c.is_local  # fixed address on the private Docker network
    ]
    if (
        os.getenv("RAG_INDEX_PATH", "").strip()
        and (os.getenv("RAG_EMBEDDING_PROVIDER", "").strip().lower() or "gemini")
        == "gemini"
    ):
        urls.append("https://generativelanguage.googleapis.com")
    supabase = os.getenv("SUPABASE_URL", "").strip()
    if supabase:
        urls.append(supabase)
    if telegram_settings():
        urls.append(TELEGRAM_URL)
    for url in urls:
        parsed = urlsplit(url)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.port not in (None, 443)
            or parsed.query
            or parsed.fragment
            or parsed.netloc.lower() not in {parsed.hostname, parsed.hostname + ":443"}
        ):
            raise ValueError(
                "Expected trusted HTTPS upstream on port 443. Check ALLOWED_UPSTREAM_HOSTS"
            )
        if mode == "production" and parsed.hostname not in hosts:
            raise ValueError(
                f"Add {parsed.hostname} to ALLOWED_UPSTREAM_HOSTS (comma-separated)"
            )
    return frozenset(
        UUID(s.strip())
        for s in os.getenv("DASHBOARD_USER_IDS", "").split(",")
        if s.strip()
    )


class TrafficGuard:
    """Single event-loop counters per worker. Never parse forwarded headers here."""

    def __init__(self, app: ASGIApp, mode: str):
        self.app = app
        self.rpm = int(os.getenv("API_RPM", "60")) if mode != "development" else 0
        self.capacity = int(os.getenv("API_CONCURRENCY", "16"))
        if self.capacity < 1 or (mode != "development" and self.rpm < 1):
            raise ValueError("API limits must be positive")
        self.active = 0
        self.clients: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def admit(self, ip: str) -> bool:
        now = monotonic()
        tokens, last = self.clients.pop(ip, (self.rpm, now))
        tokens = min(self.rpm, tokens + (now - last) * self.rpm / 60)
        accepted = tokens >= 1
        self.clients[ip] = (tokens - int(accepted), now)
        if len(self.clients) > 4096:
            self.clients.popitem(last=False)
        return accepted

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = uuid4().hex

        async def secure(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["Cache-Control"] = "no-store"
                headers["X-Content-Type-Options"] = "nosniff"
                headers["X-Frame-Options"] = "DENY"
                headers["Referrer-Policy"] = "no-referrer"
                headers["X-Request-ID"] = request_id
                if message["status"] >= 400:
                    route = getattr(scope.get("route"), "path", "unknown")
                    logger.warning(
                        "request_id=%s route=%s status=%d",
                        request_id,
                        route,
                        message["status"],
                    )
            await send(message)

        async def reject(status: int, code: str, reason: str) -> None:
            body = {"responseCode": code, "responseMessage": reason, "data": None}
            if scope["path"].startswith("/api/v1/dashboard/"):
                body = {
                    "error": {
                        "code": "RATE_LIMITED" if status == 429 else "UNAVAILABLE",
                        "message": reason,
                    }
                }
            response = JSONResponse(
                body,
                status,
                headers={"Retry-After": str(max(1, (60 + self.rpm - 1) // self.rpm))}
                if status == 429
                else None,
            )
            await response(scope, receive, secure)

        if scope["path"] == "/health":
            await self.app(scope, receive, secure)
            return
        if self.rpm and not self.admit((scope.get("client") or ("unknown",))[0]):
            return await reject(429, "15", "Terlalu banyak permintaan.")
        if self.active >= self.capacity:
            return await reject(503, "14", "Layanan sedang sibuk.")
        self.active += 1
        try:
            if scope["method"] == "POST":
                length = Headers(scope=scope).get("content-length")
                if length is not None:
                    if (
                        not length.isdecimal()
                        or not length.isascii()
                        or len(length) > 16
                    ):
                        return await reject(400, "12", "Content-Length tidak valid.")
                    if int(length) > MAX_BODY:
                        return await reject(413, "12", "Permintaan terlalu besar.")
                data = bytearray()
                try:
                    async with asyncio.timeout(15):
                        while True:
                            part = await receive()
                            if part["type"] == "http.disconnect":
                                return
                            chunk = part.get("body", b"")
                            if len(data) + len(chunk) > MAX_BODY:
                                return await reject(
                                    413, "12", "Permintaan terlalu besar."
                                )
                            data.extend(chunk)
                            if not part.get("more_body"):
                                break
                except TimeoutError:
                    return await reject(408, "12", "Waktu pengiriman habis.")

                async def replay() -> Message:
                    nonlocal data
                    if data is None:
                        return await receive()
                    body, data = bytes(data), None
                    return {"type": "http.request", "body": body, "more_body": False}

                await self.app(scope, replay, secure)
            else:
                await self.app(scope, receive, secure)
        finally:
            self.active -= 1
