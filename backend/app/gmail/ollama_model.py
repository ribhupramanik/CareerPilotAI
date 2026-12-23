from typing import Any

import httpx

from app.gmail.application_extraction import (
    ApplicationExtractionModelError,
)
from app.gmail.classification import EmailClassificationModelError

OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"

OLLAMA_CLASSIFICATION_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
OLLAMA_APPLICATION_EXTRACTION_MODEL = OLLAMA_CLASSIFICATION_MODEL

OLLAMA_CONNECT_TIMEOUT = 5.0
OLLAMA_INFERENCE_TIMEOUT = 120.0

OLLAMA_CONTEXT_LENGTH = 8192
OLLAMA_MAX_OUTPUT_TOKENS = 96

OLLAMA_EXTRACTION_CONTEXT_LENGTH = 16384
OLLAMA_EXTRACTION_MAX_OUTPUT_TOKENS = 2048


class _OllamaStructuredModel:
    _model_name: str
    _context_length: int
    _max_output_tokens: int
    _task_name: str
    _error_type: type[RuntimeError]

    def __init__(
        self,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._transport = transport

    def generate_json(
        self,
        *,
        system_prompt: str,
        input_json: str,
        response_schema: dict[str, Any],
    ) -> str:
        payload = {
            "model": self._model_name,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": input_json,
                },
            ],
            "format": response_schema,
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0,
                "num_predict": self._max_output_tokens,
                "num_ctx": self._context_length,
            },
        }

        try:
            with httpx.Client(
                timeout=httpx.Timeout(
                    OLLAMA_INFERENCE_TIMEOUT,
                    connect=OLLAMA_CONNECT_TIMEOUT,
                ),
                follow_redirects=False,
                trust_env=False,
                transport=self._transport,
            ) as client:
                response = client.post(
                    OLLAMA_CHAT_URL,
                    json=payload,
                )

        except httpx.RequestError:
            raise self._error_type(
                f"Unable to communicate with local {self._task_name} model"
            ) from None

        if response.status_code != 200:
            raise self._error_type(f"Local {self._task_name} model request failed")

        try:
            document = response.json()

        except ValueError:
            raise self._error_type(f"Invalid local {self._task_name} model response") from None

        if (
            not isinstance(document, dict)
            or document.get("model") != self._model_name
            or document.get("done") is not True
            or document.get("done_reason") != "stop"
        ):
            raise self._error_type(f"Invalid or incomplete local {self._task_name} response")

        message = document.get("message")

        if (
            not isinstance(message, dict)
            or message.get("role") != "assistant"
            or message.get("tool_calls")
        ):
            raise self._error_type(f"Invalid local {self._task_name} model message")

        content = message.get("content")

        if not isinstance(content, str) or not content.strip():
            raise self._error_type(f"Empty or invalid local {self._task_name} output")

        return content


class OllamaEmailClassificationModel(_OllamaStructuredModel):
    _model_name = OLLAMA_CLASSIFICATION_MODEL
    _context_length = OLLAMA_CONTEXT_LENGTH
    _max_output_tokens = OLLAMA_MAX_OUTPUT_TOKENS
    _task_name = "classification"
    _error_type = EmailClassificationModelError


class OllamaApplicationExtractionModel(_OllamaStructuredModel):
    _model_name = OLLAMA_APPLICATION_EXTRACTION_MODEL
    _context_length = OLLAMA_EXTRACTION_CONTEXT_LENGTH
    _max_output_tokens = OLLAMA_EXTRACTION_MAX_OUTPUT_TOKENS
    _task_name = "application extraction"
    _error_type = ApplicationExtractionModelError
