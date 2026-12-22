import json
from datetime import UTC, datetime

import httpx
import pytest

from app.gmail.classification import (
    EmailCategory,
    EmailClassification,
    EmailClassificationModelError,
    EmailClassifier,
)
from app.gmail.content import GmailEmailContent
from app.gmail.ollama_model import OllamaEmailClassificationModel

MODEL_NAME = "qwen3:4b-instruct-2507-q4_K_M"
MODEL_URL = "http://127.0.0.1:11434/api/chat"

MODEL_RESPONSE = '{"category":"interview_invitation"}'

SYSTEM_PROMPT = "Classify the supplied email."
INPUT_JSON = '{"subject":"Interview invitation"}'


def _response_payload(**overrides):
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


def _model(handler):
    return OllamaEmailClassificationModel(transport=httpx.MockTransport(handler))


def _generate(model):
    return model.generate_json(
        system_prompt=SYSTEM_PROMPT,
        input_json=INPUT_JSON,
        response_schema=EmailClassification.model_json_schema(),
    )


def test_model_sends_local_structured_classification_request():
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
            "format": EmailClassification.model_json_schema(),
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0,
                "num_predict": 96,
                "num_ctx": 8192,
            },
        }

        timeout = request.extensions["timeout"]

        assert timeout["connect"] == 5.0
        assert timeout["read"] == 120.0

        return httpx.Response(
            200,
            json=_response_payload(
                message={
                    "role": "assistant",
                    "content": MODEL_RESPONSE,
                    "thinking": "sensitive-test-detail",
                }
            ),
        )

    model = _model(handler)

    result = _generate(model)

    assert result == MODEL_RESPONSE
    assert "sensitive-test-detail" not in result
    assert len(requests) == 1


def test_model_integrates_with_email_classifier():
    def handler(request):
        payload = json.loads(request.content)

        email = json.loads(payload["messages"][1]["content"])

        assert email["subject"] == "Technical interview"

        return httpx.Response(
            200,
            json=_response_payload(),
        )

    classifier = EmailClassifier(model=_model(handler))

    content = GmailEmailContent(
        message_id="synthetic-message",
        thread_id="synthetic-thread",
        received_at=datetime(2026, 12, 22, 10, 0, tzinfo=UTC),
        label_ids=("INBOX",),
        subject="Technical interview",
        sender="Recruitment <jobs@example.com>",
        body_text="Please attend your technical interview.",
        snippet="Technical interview scheduled",
        body_truncated=False,
    )

    result = classifier.classify(content)

    assert result.category is EmailCategory.INTERVIEW_INVITATION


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

    with pytest.raises(EmailClassificationModelError) as error:
        _generate(_model(handler))

    assert "sensitive-test-detail" not in str(error.value)


def test_model_does_not_follow_http_redirects():
    requested_urls = []

    def handler(request):
        requested_urls.append(str(request.url))

        return httpx.Response(
            307,
            headers={
                "Location": "https://untrusted.example/api/chat",
            },
        )

    with pytest.raises(EmailClassificationModelError):
        _generate(_model(handler))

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

    with pytest.raises(EmailClassificationModelError) as error:
        _generate(_model(handler))

    assert "sensitive-test-detail" not in str(error.value)


def test_model_rejects_invalid_json_response():
    def handler(request):
        return httpx.Response(
            200,
            text="sensitive-test-detail",
        )

    with pytest.raises(EmailClassificationModelError) as error:
        _generate(_model(handler))

    assert "sensitive-test-detail" not in str(error.value)


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {},
        _response_payload(
            model="unexpected-model",
        ),
        _response_payload(
            done=False,
        ),
        _response_payload(
            done="true",
        ),
        _response_payload(
            done_reason="length",
        ),
        _response_payload(
            message=None,
        ),
        _response_payload(
            message={
                "role": "user",
                "content": MODEL_RESPONSE,
            },
        ),
        _response_payload(
            message={
                "role": "assistant",
                "content": 123,
            },
        ),
        _response_payload(
            message={
                "role": "assistant",
                "content": "",
            },
        ),
        _response_payload(
            message={
                "role": "assistant",
                "content": MODEL_RESPONSE,
                "tool_calls": [
                    {
                        "function": {
                            "name": "unauthorized_tool",
                            "arguments": {},
                        }
                    }
                ],
            },
        ),
        _response_payload(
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

    with pytest.raises(EmailClassificationModelError):
        _generate(_model(handler))
