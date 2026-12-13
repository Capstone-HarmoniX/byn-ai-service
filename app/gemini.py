import logging

import httpx2
from google import genai
from google.genai import errors, types

from .chat_models import ChatReply
from .contracts import ContractError

logger = logging.getLogger(__name__)
DEFAULT_MODEL = "gemini-4-hydrogen"


def generate_reply(
    *,
    api_key: str,
    model: str,
    prompt: str,
    instruction: str,
    schema: type[ChatReply],
    timeout: float = 10.0,
) -> str:
    try:
        with genai.Client(
            api_key=api_key,
            vertexai=False,
            http_options=types.HttpOptions(
                base_url="https://generativelanguage.googleapis.com",
                timeout=int(timeout * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        ) as client:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=instruction,
                    max_output_tokens=2048,
                    response_mime_type="application/json",
                    response_json_schema=schema.model_json_schema(),
                ),
            )
        return response.text or ""
    except (httpx2.TimeoutException, TimeoutError) as error:
        raise ContractError(503, "14", "Layanan LLM terlalu lama merespons.") from error
    except errors.APIError as error:
        logger.warning("Gemini request failed with HTTP status %s", error.code)
        if error.code == 429:
            raise ContractError(
                429, "15", "Kuota LLM habis, coba lagi nanti."
            ) from error
        raise ContractError(
            503, "14", "Layanan LLM tidak tersedia, coba lagi nanti."
        ) from error
    except httpx2.RequestError as error:
        logger.warning("Gemini request failed (%s)", type(error).__name__)
        raise ContractError(503, "14", "Layanan LLM belum dapat menjawab.") from error
