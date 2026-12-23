import json
from datetime import UTC, datetime
from unittest.mock import Mock

import httpx
import pytest

from app.gmail.application_extraction import (
    ApplicationExtraction,
    ApplicationExtractionModelError,
    ApplicationExtractor,
)
from app.gmail.content import GmailEmailContent
from app.gmail.ollama_model import (
    OllamaApplicationExtractionModel,
)

MODEL_NAME = "qwen3:4b-instruct-2507-q4_K_M"
MODEL_URL = "http://127.0.0.1:11434/api/chat"

SYSTEM_PROMPT = "Extract job application information."

INPUT_JSON = json.dumps(
    {
        "subject": "Application received - Junior AI Engineer",
        "body_text": "Thank you for applying to Nova Analytics.",
    }
)

MODEL_RESPONSE = json.dumps(
    {
        "company_name": {
            "value": "Nova Analytics",
            "source": "body_text",
            "quote": "Thank you for applying to Nova Analytics.",
        },
        "job_title": {
            "value": "Junior AI Engineer",
            "source": "subject",
            "quote": "Application received - Junior AI Engineer",
        },
        "application_reference": None,
    }
)


def response_payload(**overrides):
    payload = {
        "model": MODEL_NAME,
        "done": True,
        "done_reason": "stop",
        "message": {
            "role": "assistant",
            "content": MODEL_RESPONSE,
        },
    }

    payload.update(overrides)

    return payload


def create_model(handler):
    return OllamaApplicationExtractionModel(transport=httpx.MockTransport(handler))


def generate(model):
    return model.generate_json(
        system_prompt=SYSTEM_PROMPT,
        input_json=INPUT_JSON,
        response_schema=(ApplicationExtraction.model_json_schema()),
    )


def test_model_sends_structured_extraction_request():
    requests = []

    def handler(request):
        requests.append(request)

        assert request.method == "POST"
        assert str(request.url) == MODEL_URL

        payload = json.loads(request.content)

        assert payload == {
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": INPUT_JSON,
                },
            ],
            "format": (ApplicationExtraction.model_json_schema()),
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0,
                "num_predict": 2048,
                "num_ctx": 16384,
            },
        }

        timeout = request.extensions["timeout"]

        assert timeout["connect"] == 5.0
        assert timeout["read"] == 120.0

        return httpx.Response(
            200,
            json=response_payload(
                message={
                    "role": "assistant",
                    "content": MODEL_RESPONSE,
                    "thinking": "sensitive-test-detail",
                }
            ),
        )

    result = generate(create_model(handler))

    assert result == MODEL_RESPONSE
    assert "sensitive-test-detail" not in result
    assert len(requests) == 1


def test_model_disables_environment_proxies_and_redirects(
    monkeypatch,
):
    client = Mock(wraps=httpx.Client)

    monkeypatch.setattr(
        "app.gmail.ollama_model.httpx.Client",
        client,
    )

    def handler(request):
        return httpx.Response(
            200,
            json=response_payload(),
        )

    generate(create_model(handler))

    client.assert_called_once()

    arguments = client.call_args.kwargs

    assert arguments["trust_env"] is False
    assert arguments["follow_redirects"] is False


def test_model_integrates_with_application_extractor():
    def handler(request):
        payload = json.loads(request.content)

        email = json.loads(payload["messages"][1]["content"])

        assert email["subject"] == ("Application received - Junior AI Engineer")

        assert payload["format"] == (ApplicationExtraction.model_json_schema())

        return httpx.Response(
            200,
            json=response_payload(),
        )

    extractor = ApplicationExtractor(model=create_model(handler))

    content = GmailEmailContent(
        message_id="synthetic-message",
        thread_id="synthetic-thread",
        received_at=datetime(2026, 12, 23, 9, 0, tzinfo=UTC),
        label_ids=("INBOX",),
        subject="Application received - Junior AI Engineer",
        sender="Recruitment <jobs@example.com>",
        body_text="Thank you for applying to Nova Analytics.",
        snippet="Application received",
        body_truncated=False,
    )

    result = extractor.extract(content)

    assert result.company_name.value == "Nova Analytics"
    assert result.job_title.value == "Junior AI Engineer"
    assert result.application_reference is None


@pytest.mark.parametrize(
    "status_code",
    [400, 404, 429, 500, 503],
)
def test_model_handles_http_errors(status_code):
    def handler(request):
        return httpx.Response(
            status_code,
            json={
                "error": "sensitive-test-detail",
            },
        )

    with pytest.raises(ApplicationExtractionModelError) as error:
        generate(create_model(handler))

    assert "sensitive-test-detail" not in str(error.value)


def test_model_does_not_follow_redirects():
    requested_urls = []

    def handler(request):
        requested_urls.append(str(request.url))

        return httpx.Response(
            307,
            headers={
                "Location": "https://untrusted.example/api/chat",
            },
        )

    with pytest.raises(ApplicationExtractionModelError):
        generate(create_model(handler))

    assert requested_urls == [MODEL_URL]


@pytest.mark.parametrize(
    "error_type",
    [
        httpx.ConnectError,
        httpx.ReadTimeout,
    ],
)
def test_model_handles_transport_failures(error_type):
    def handler(request):
        raise error_type(
            "sensitive-test-detail",
            request=request,
        )

    with pytest.raises(ApplicationExtractionModelError) as error:
        generate(create_model(handler))

    assert "sensitive-test-detail" not in str(error.value)


def test_model_rejects_invalid_json_response():
    def handler(request):
        return httpx.Response(
            200,
            text="sensitive-test-detail",
        )

    with pytest.raises(ApplicationExtractionModelError) as error:
        generate(create_model(handler))

    assert "sensitive-test-detail" not in str(error.value)


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {},
        response_payload(
            model="unexpected-model",
        ),
        response_payload(
            done=False,
        ),
        response_payload(
            done="true",
        ),
        response_payload(
            done_reason="length",
        ),
        response_payload(
            message=None,
        ),
        response_payload(
            message={
                "role": "user",
                "content": MODEL_RESPONSE,
            },
        ),
        response_payload(
            message={
                "role": "assistant",
                "content": 123,
            },
        ),
        response_payload(
            message={
                "role": "assistant",
                "content": "",
            },
        ),
        response_payload(
            message={
                "role": "assistant",
                "content": MODEL_RESPONSE,
                "tool_calls": [
                    {
                        "function": {
                            "name": "unauthorized_tool",
                            "arguments": {},
                        },
                    },
                ],
            },
        ),
        response_payload(
            message={
                "role": "assistant",
                "content": " ",
            },
        ),
    ],
)
def test_model_rejects_malformed_responses(payload):
    def handler(request):
        return httpx.Response(
            200,
            json=payload,
        )

    with pytest.raises(ApplicationExtractionModelError):
        generate(create_model(handler))
