from typing import Any

import httpx

from app.gmail.classification import EmailClassificationModelError

OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_CLASSIFICATION_MODEL = "qwen3:4b-instruct-2507-q4_K_M"

OLLAMA_CONNECT_TIMEOUT = 5.0
OLLAMA_INFERENCE_TIMEOUT = 120.0

OLLAMA_CONTEXT_LENGTH = 8192
OLLAMA_MAX_OUTPUT_TOKENS = 96


class OllamaEmailClassificationModel:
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
            "model": OLLAMA_CLASSIFICATION_MODEL,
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
                "num_predict": OLLAMA_MAX_OUTPUT_TOKENS,
                "num_ctx": OLLAMA_CONTEXT_LENGTH,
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
            raise EmailClassificationModelError(
                "Unable to communicate with local classification model"
            ) from None

        if response.status_code != 200:
            raise EmailClassificationModelError("Local classification model request failed")

        try:
            document = response.json()

        except ValueError:
            raise EmailClassificationModelError(
                "Invalid local classification model response"
            ) from None

        if (
            not isinstance(document, dict)
            or document.get("model") != OLLAMA_CLASSIFICATION_MODEL
            or document.get("done") is not True
            or document.get("done_reason") != "stop"
        ):
            raise EmailClassificationModelError(
                "Invalid or incomplete local classification response"
            )

        message = document.get("message")

        if (
            not isinstance(message, dict)
            or message.get("role") != "assistant"
            or message.get("tool_calls")
        ):
            raise EmailClassificationModelError("Invalid local classification model message")

        content = message.get("content")

        if not isinstance(content, str) or not content.strip():
            raise EmailClassificationModelError("Empty or invalid local classification output")

        return content
