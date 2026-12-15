"""Run inside the built image with stdin redirected from this file."""

import json
import os
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def get(path, authenticated=False):
    headers = {"X-API-Key": os.environ["AI_SERVICE_API_KEY"]} if authenticated else {}
    try:
        with urlopen(
            Request("http://127.0.0.1:8000" + path, headers=headers), timeout=4
        ) as response:
            return response.status, response.read()
    except HTTPError as error:
        return error.code, b""


def check():
    mode = os.environ["APP_ENV"]
    assert mode in ("demo", "production")
    for _ in range(60):
        try:
            if get("/health")[0] == 200:
                break
        except URLError:
            pass
        time.sleep(1)
    else:
        raise RuntimeError("Container startup failed")
    for path in ["/docs", "/openapi.json", "/redoc"]:
        assert get(path)[0] == (200 if mode == "demo" else 404), path
    assert get("/api/v1/health")[0] == (200 if mode == "demo" else 401)
    status, body = get("/api/v1/health", authenticated=True)
    assert status == 200
    details = json.loads(body)["data"]
    assert details["modelLoaded"] and details["ragLoaded"]
    assert details["embeddingProvider"] == "local"
    from app.intent_model import load_intent_model

    assert load_intent_model()
    print(mode, "OK", details)


if __name__ == "__main__":
    assert os.getuid() != 0
    with subprocess.Popen(["uvicorn", "app.main:app", "--no-access-log"]) as server:
        try:
            check()
        finally:
            server.terminate()
