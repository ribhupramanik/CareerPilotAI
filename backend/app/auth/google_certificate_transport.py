from collections.abc import Mapping
from typing import Any

import httpx
from google.auth.exceptions import TransportError
from google.auth.transport import Request, Response

GOOGLE_CERTIFICATE_URL = "https://www.googleapis.com/oauth2/v1/certs"
MAX_CERTIFICATE_REQUEST_TIMEOUT = 10.0
MAX_CERTIFICATE_RESPONSE_BYTES = 256 * 1024
CERTIFICATE_RESPONSE_CHUNK_SIZE = 16 * 1024


class GoogleCertificateResponse(Response):
    def __init__(
        self,
        *,
        status: int,
        data: bytes,
        headers: Mapping[str, str],
    ) -> None:
        self._status = status
        self._data = data
        self._headers = headers

    @property
    def status(self) -> int:
        return self._status

    @property
    def data(self) -> bytes:
        return self._data

    @property
    def headers(self) -> Mapping[str, str]:
        return self._headers


class GoogleCertificateRequest(Request):
    def __init__(
        self,
        client: httpx.Client,
    ) -> None:
        self._client = client

    def __call__(
        self,
        url: str,
        method: str = "GET",
        body: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> GoogleCertificateResponse:
        if url != GOOGLE_CERTIFICATE_URL:
            raise TransportError("Unapproved Google certificate endpoint")

        if method != "GET" or body is not None or headers or kwargs:
            raise TransportError("Unsupported Google certificate request options")

        request_timeout = MAX_CERTIFICATE_REQUEST_TIMEOUT

        if timeout is not None:
            if (
                isinstance(timeout, bool)
                or not isinstance(timeout, (int, float))
                or not 0 < timeout < float("inf")
            ):
                raise TransportError("Invalid Google certificate request timeout")

            request_timeout = float(
                min(
                    timeout,
                    MAX_CERTIFICATE_REQUEST_TIMEOUT,
                )
            )

        request = httpx.Request(
            method="GET",
            url=GOOGLE_CERTIFICATE_URL,
            headers={
                "Accept": "application/json",
                "Accept-Encoding": "identity",
            },
            extensions={
                "timeout": httpx.Timeout(request_timeout).as_dict(),
            },
        )

        try:
            response = self._client.send(
                request,
                auth=None,
                follow_redirects=False,
                stream=True,
            )

            try:
                data = bytearray()

                for chunk in response.iter_bytes(
                    chunk_size=CERTIFICATE_RESPONSE_CHUNK_SIZE,
                ):
                    if len(data) + len(chunk) > MAX_CERTIFICATE_RESPONSE_BYTES:
                        raise TransportError("Google certificate response exceeds size limit")

                    data.extend(chunk)

                return GoogleCertificateResponse(
                    status=response.status_code,
                    data=bytes(data),
                    headers=httpx.Headers(response.headers),
                )
            finally:
                response.close()

        except httpx.RequestError:
            raise TransportError("Google certificate request failed") from None
