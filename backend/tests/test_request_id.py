import logging
from unittest.mock import Mock
from uuid import UUID

import pytest
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from app.middleware.request_id import RequestIdMiddleware


@pytest.fixture
def client():
    application = FastAPI()
    application.add_middleware(RequestIdMiddleware)

    @application.get("/example")
    def example(request: Request):
        return {"request_id": request.state.request_id}

    @application.get("/existing-header")
    def existing_header(request: Request):
        return JSONResponse(
            content={"request_id": request.state.request_id},
            headers={"X-Request-ID": "existing-id"},
        )

    @application.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        await websocket.accept()
        await websocket.send_json({"request_id": getattr(websocket.state, "request_id", None)})
        await websocket.close()

    @application.get("/failure")
    def failure():
        raise RuntimeError("Synthetic failure")

    with TestClient(application) as test_client:
        yield test_client


def test_request_id_is_valid_uuid4_and_matches_request_state(client):
    response = client.get("/example")

    request_id = response.headers["X-Request-ID"]

    assert response.status_code == 200
    assert UUID(request_id).version == 4
    assert response.json()["request_id"] == request_id


def test_request_ids_are_unique_between_requests(client):
    first_response = client.get("/example")
    second_response = client.get("/example")

    assert first_response.headers["X-Request-ID"] != second_response.headers["X-Request-ID"]


def test_client_provided_request_id_is_ignored(client):
    supplied_id = "11111111-1111-4111-8111-111111111111"

    response = client.get(
        "/example",
        headers={"X-Request-ID": supplied_id},
    )

    request_id = response.headers["X-Request-ID"]

    assert request_id != supplied_id
    assert UUID(request_id).version == 4


def test_request_id_is_present_on_not_found_response(client):
    response = client.get("/nonexistent")

    assert response.status_code == 404
    assert UUID(response.headers["X-Request-ID"]).version == 4


def test_existing_response_request_id_is_replaced(client):
    response = client.get("/existing-header")

    assert response.headers["X-Request-ID"] != "existing-id"
    assert response.headers["X-Request-ID"] == response.json()["request_id"]


def test_websocket_connection_passes_through_unchanged(client):
    with client.websocket_connect("/ws") as websocket:
        assert websocket.receive_json() == {"request_id": None}


@pytest.mark.parametrize(
    ("path", "expected_status"),
    [
        ("/example", 200),
        ("/nonexistent", 404),
    ],
)
def test_middleware_logs_completed_http_requests(
    client,
    monkeypatch,
    path,
    expected_status,
):
    logger_mock = Mock()
    timer_mock = Mock(side_effect=[10.0, 10.125])

    monkeypatch.setattr(
        "app.middleware.request_id.logger",
        logger_mock,
        raising=False,
    )
    monkeypatch.setattr(
        "app.middleware.request_id.perf_counter",
        timer_mock,
        raising=False,
    )

    response = client.get(f"{path}?token=private-test-value")

    assert response.status_code == expected_status

    logger_mock.log.assert_called_once_with(
        logging.INFO,
        "Request completed",
        extra={
            "request_id": response.headers["X-Request-ID"],
            "method": "GET",
            "status_code": expected_status,
            "duration_ms": 125.0,
        },
    )


def test_middleware_logs_failed_http_requests(client, monkeypatch):
    logger_mock = Mock()
    timer_mock = Mock(side_effect=[10.0, 10.125])

    monkeypatch.setattr(
        "app.middleware.request_id.logger",
        logger_mock,
        raising=False,
    )
    monkeypatch.setattr(
        "app.middleware.request_id.perf_counter",
        timer_mock,
        raising=False,
    )

    with pytest.raises(RuntimeError, match="Synthetic failure"):
        client.get("/failure")

    logger_mock.log.assert_called_once()

    args, kwargs = logger_mock.log.call_args

    assert args == (logging.ERROR, "Request failed")

    metadata = kwargs["extra"]

    assert UUID(metadata["request_id"]).version == 4
    assert metadata["method"] == "GET"
    assert metadata["status_code"] == 500
    assert metadata["duration_ms"] == 125.0


def test_middleware_does_not_log_websocket_requests(client, monkeypatch):
    logger_mock = Mock()

    monkeypatch.setattr(
        "app.middleware.request_id.logger",
        logger_mock,
        raising=False,
    )

    with client.websocket_connect("/ws") as websocket:
        assert websocket.receive_json() == {"request_id": None}

    logger_mock.log.assert_not_called()
