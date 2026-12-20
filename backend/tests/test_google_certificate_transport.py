import httpx
import pytest
from google.auth.exceptions import TransportError
from google.auth.transport import Request, Response

from app.auth.google_certificate_transport import (
    MAX_CERTIFICATE_RESPONSE_BYTES,
    GoogleCertificateRequest,
)

CERTIFICATE_URL = "https://www.googleapis.com/oauth2/v1/certs"


def test_certificate_transport_returns_google_auth_response():
    requests = []

    def handler(request):
        requests.append(request)

        return httpx.Response(
            200,
            headers={
                "Cache-Control": "public, max-age=3600",
            },
            content=b'{"test-key":"sample-certificate"}',
        )

    with httpx.Client(
        transport=httpx.MockTransport(handler),
    ) as client:
        certificate_request = GoogleCertificateRequest(client)

        response = certificate_request(
            CERTIFICATE_URL,
            method="GET",
        )

    assert isinstance(certificate_request, Request)
    assert isinstance(response, Response)

    assert response.status == 200
    assert response.data == b'{"test-key":"sample-certificate"}'
    assert response.headers["cache-control"] == "public, max-age=3600"

    assert len(requests) == 1
    assert requests[0].method == "GET"
    assert str(requests[0].url) == CERTIFICATE_URL

    assert requests[0].extensions["timeout"] == {
        "connect": 10.0,
        "read": 10.0,
        "write": 10.0,
        "pool": 10.0,
    }


def test_certificate_transport_does_not_inherit_client_credentials():
    def handler(request):
        assert "authorization" not in request.headers
        assert "cookie" not in request.headers
        assert "x-api-key" not in request.headers
        assert str(request.url) == CERTIFICATE_URL

        return httpx.Response(
            200,
            content=b"{}",
        )

    with httpx.Client(
        transport=httpx.MockTransport(handler),
        headers={
            "Authorization": "Bearer sample-private-token",
            "Cookie": "sample-session=private-value",
            "X-API-Key": "sample-private-api-key",
        },
        params={
            "private_parameter": "private-value",
        },
        auth=("test-username", "test-password"),
    ) as client:
        certificate_request = GoogleCertificateRequest(client)

        response = certificate_request(CERTIFICATE_URL)

    assert response.status == 200


@pytest.mark.parametrize(
    ("requested_timeout", "expected_timeout"),
    [
        (2.0, 2.0),
        (50.0, 10.0),
    ],
)
def test_certificate_transport_enforces_timeout_limit(
    requested_timeout,
    expected_timeout,
):
    def handler(request):
        assert request.extensions["timeout"] == {
            "connect": expected_timeout,
            "read": expected_timeout,
            "write": expected_timeout,
            "pool": expected_timeout,
        }

        return httpx.Response(200, content=b"{}")

    with httpx.Client(
        transport=httpx.MockTransport(handler),
    ) as client:
        certificate_request = GoogleCertificateRequest(client)

        certificate_request(
            CERTIFICATE_URL,
            timeout=requested_timeout,
        )


@pytest.mark.parametrize(
    "invalid_timeout",
    [
        0,
        -1,
        True,
        float("nan"),
        float("inf"),
        "10",
    ],
)
def test_certificate_transport_rejects_invalid_timeout(
    invalid_timeout,
):
    def handler(request):
        pytest.fail("Unexpected certificate request")

    with httpx.Client(
        transport=httpx.MockTransport(handler),
    ) as client:
        certificate_request = GoogleCertificateRequest(client)

        with pytest.raises(TransportError):
            certificate_request(
                CERTIFICATE_URL,
                timeout=invalid_timeout,
            )


@pytest.mark.parametrize(
    "invalid_url",
    [
        "http://www.googleapis.com/oauth2/v1/certs",
        "https://untrusted.example/certs",
        "https://www.googleapis.com/oauth2/v1/certs?unexpected=true",
        "https://www.googleapis.com/oauth2/v1/certs#fragment",
        "https://www.googleapis.com/oauth2/v3/certs",
    ],
)
def test_certificate_transport_rejects_unapproved_endpoint(
    invalid_url,
):
    def handler(request):
        pytest.fail("Unexpected certificate request")

    with httpx.Client(
        transport=httpx.MockTransport(handler),
    ) as client:
        certificate_request = GoogleCertificateRequest(client)

        with pytest.raises(TransportError):
            certificate_request(invalid_url)


@pytest.mark.parametrize(
    "request_overrides",
    [
        {"method": "POST"},
        {"body": b"unexpected-request-body"},
        {
            "headers": {
                "Authorization": "Bearer private-token",
            }
        },
        {"verify": False},
    ],
)
def test_certificate_transport_rejects_unsupported_request_options(
    request_overrides,
):
    def handler(request):
        pytest.fail("Unexpected certificate request")

    with httpx.Client(
        transport=httpx.MockTransport(handler),
    ) as client:
        certificate_request = GoogleCertificateRequest(client)

        with pytest.raises(TransportError):
            certificate_request(
                CERTIFICATE_URL,
                **request_overrides,
            )


@pytest.mark.parametrize(
    "redirect_status",
    [
        307,
        308,
    ],
)
def test_certificate_transport_does_not_follow_redirects(
    redirect_status,
):
    requests = []

    def handler(request):
        requests.append(request)

        assert str(request.url) == CERTIFICATE_URL

        return httpx.Response(
            redirect_status,
            headers={
                "Location": "https://untrusted.example/certs",
            },
        )

    with httpx.Client(
        transport=httpx.MockTransport(handler),
        follow_redirects=True,
    ) as client:
        certificate_request = GoogleCertificateRequest(client)

        response = certificate_request(CERTIFICATE_URL)

    assert response.status == redirect_status
    assert len(requests) == 1


def test_certificate_transport_preserves_http_error_status():
    def handler(request):
        return httpx.Response(
            503,
            content=b"Service unavailable",
        )

    with httpx.Client(
        transport=httpx.MockTransport(handler),
    ) as client:
        certificate_request = GoogleCertificateRequest(client)

        response = certificate_request(CERTIFICATE_URL)

    assert response.status == 503
    assert response.data == b"Service unavailable"


@pytest.mark.parametrize(
    "exception_type",
    [
        httpx.ConnectError,
        httpx.ReadTimeout,
        httpx.RemoteProtocolError,
    ],
)
def test_certificate_transport_handles_network_failures(
    exception_type,
):
    def handler(request):
        raise exception_type(
            "Sample private network error details",
            request=request,
        )

    with httpx.Client(
        transport=httpx.MockTransport(handler),
    ) as client:
        certificate_request = GoogleCertificateRequest(client)

        with pytest.raises(TransportError) as error:
            certificate_request(CERTIFICATE_URL)

    assert "Sample private network error details" not in str(error.value)


def test_certificate_transport_accepts_response_at_size_limit():
    content = b"x" * MAX_CERTIFICATE_RESPONSE_BYTES

    def handler(request):
        return httpx.Response(
            200,
            content=content,
        )

    with httpx.Client(
        transport=httpx.MockTransport(handler),
    ) as client:
        certificate_request = GoogleCertificateRequest(client)

        response = certificate_request(CERTIFICATE_URL)

    assert response.data == content


def test_certificate_transport_rejects_oversized_response():
    content = b"x" * (MAX_CERTIFICATE_RESPONSE_BYTES + 1)

    def handler(request):
        return httpx.Response(
            200,
            content=content,
        )

    with httpx.Client(
        transport=httpx.MockTransport(handler),
    ) as client:
        certificate_request = GoogleCertificateRequest(client)

        with pytest.raises(TransportError):
            certificate_request(CERTIFICATE_URL)
