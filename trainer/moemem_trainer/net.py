"""Small stdlib-only HTTP helpers (urllib) used by the trainer.

No external HTTP library is required.  Non-2xx HTTP statuses are returned as
normal :class:`HttpResponse` objects so callers can implement status-specific
handling (e.g. 404 from ``/v1/memory/status``); transport failures raise
:class:`HttpConnectionError`.
"""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Mapping

USER_AGENT = "moemem-trainer/0.1"


class HttpConnectionError(RuntimeError):
    """Transport-level failure (DNS, connection refused, timeout, ...)."""


@dataclass
class HttpResponse:
    """An HTTP response with a raw byte body."""

    status: int
    body: bytes = b""
    url: str = ""
    headers: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")

    def json(self) -> Any | None:
        """Parse the body as JSON, returning ``None`` when it is not JSON."""

        try:
            return json.loads(self.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None

    def error_message(self) -> str:
        """Best-effort extraction of an error message from the body."""

        payload = self.json()
        if isinstance(payload, dict):
            err = payload.get("error")
            if isinstance(err, dict):
                msg = err.get("message") or err.get("msg") or err.get("type")
                if msg:
                    return str(msg)
            elif isinstance(err, str) and err:
                return err
            for key in ("message", "detail", "msg"):
                if payload.get(key):
                    return str(payload[key])
        text = self.text().strip()
        if not text:
            return f"HTTP {self.status}"
        return text[:500]


def url_join(api_base: str, path: str) -> str:
    """Join an API base URL and an absolute path."""

    return api_base.rstrip("/") + "/" + path.lstrip("/")


def http_request(
    method: str,
    url: str,
    payload: Any | None = None,
    *,
    api_key: str = "",
    timeout: float = 30.0,
    headers: Mapping[str, str] | None = None,
) -> HttpResponse:
    """Perform an HTTP request and return the response.

    JSON request bodies are encoded automatically when ``payload`` is not
    ``None``.  Non-2xx statuses are returned (not raised); connection errors
    and timeouts raise :class:`HttpConnectionError`.
    """

    data: bytes | None = None
    req_headers = {
        "Accept": "application/json",
        "User-Agent": USER_AGENT,
    }
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req_headers["Content-Type"] = "application/json"
    if api_key:
        req_headers["Authorization"] = f"Bearer {api_key}"
    if headers:
        req_headers.update(headers)
    request = urllib.request.Request(url, data=data, headers=req_headers, method=method.upper())
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            body = resp.read()
            status = int(getattr(resp, "status", resp.getcode()))
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return HttpResponse(status=status, body=body, url=url, headers=resp_headers)
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read()
        except Exception:  # pragma: no cover - defensive
            body = b""
        resp_headers = {}
        try:
            resp_headers = {k.lower(): v for k, v in exc.headers.items()}
        except Exception:  # pragma: no cover - defensive
            pass
        return HttpResponse(status=int(exc.code), body=body, url=url, headers=resp_headers)
    except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise HttpConnectionError(f"{method.upper()} {url} failed: {reason}") from exc
