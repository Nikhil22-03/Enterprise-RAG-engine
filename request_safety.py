"""What every request goes through: size limit, private logs and errors, and visitor hashing."""

import hmac
import ipaddress
import logging
import secrets
from pathlib import Path
from time import perf_counter
from traceback import walk_tb

import groq
from fastapi import Request
from fastapi.responses import JSONResponse
from langchain_core.callbacks import UsageMetadataCallbackHandler

from answering import UnusableReply
from models import ANSWER_MODEL, FALLBACK_MODEL

logger = logging.getLogger("rag_engine")

BUSY = "The service is busy. Please try again later."
BODY_LIMIT = 16 * 1024


class ModelUsage(UsageMetadataCallbackHandler):
    model = None

    def on_chat_model_start(self, serialized, messages, **kwargs):
        # The usage callback only receives usage from completed model calls.
        model = kwargs.get("metadata", {}).get("ls_model_name")
        if model in (ANSWER_MODEL, FALLBACK_MODEL):
            self.model = model


def network_hash(request, hops, key):
    """A keyed hash of the visitor's address, so the address itself is never stored."""
    address = request.client.host if request.client else ""
    if hops > 0:
        forwarded = ",".join(request.headers.getlist("x-forwarded-for")).split(",")
        if len(forwarded) >= hops:
            try:
                # Counted from the right: entries further left were sent by the client and can be forged.
                address = ipaddress.ip_address(forwarded[-hops].strip())
            except ValueError:
                pass
    try:
        address = ipaddress.ip_address(address)
    except ValueError:
        address = "unknown"
    if isinstance(address, ipaddress.IPv6Address):
        address = address.ipv4_mapped or ipaddress.ip_network((address, 64), strict=False).network_address
    return hmac.digest(key, str(address).encode("ascii"), "sha256").hex()


def error_details(error):
    """Error types and code locations only: the messages can contain chat text."""
    details = []
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        name = type(error).__name__
        if isinstance(error, groq.APIError) and hasattr(error, "status_code"):
            name += f"({error.status_code})"
        frames = [f"{Path(frame.f_code.co_filename).name}:{line}" for frame, line in walk_tb(error.__traceback__)]
        details.append(" ".join([name, *frames]))
        error = error.__cause__ or error.__context__
    return " <- ".join(details)


def observe(client, state, status, duration, model, usage, error):
    """Send Langfuse these fields and nothing else, so chat text cannot reach it."""
    if client is None:
        return
    try:
        timings = state.get("timings", {})
        client.start_observation(
            name="rag.request", as_type="generation", model=model,
            usage_details={name: sum(counts.get(name, 0) for counts in usage.values())
                           for name in ("input_tokens", "output_tokens", "total_tokens")} if usage else None,
            metadata={
                "tokens_by_model": {name: counts.get("total_tokens", 0) for name, counts in usage.items()},
                "total_seconds": duration,
                "resolve_seconds": timings.get("resolve_seconds", 0),
                "search_seconds": timings.get("search_seconds", 0),
                "generate_seconds": timings.get("generate_seconds", 0),
                "refused": state.get("refused"),
                "status": status,
                "error_class": type(error).__name__ if error is not None else state.get("error_class"),
            },
        ).end()
    except Exception:
        pass  # Telemetry must not affect the response.


class RequestMiddleware:
    """Limits the body size, hides error details from visitors and logs one line per request."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        start = perf_counter()
        state = scope.setdefault("state", {})
        status, error, error_id = None, None, None

        async def send_response(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                if "session_cookie" in state:
                    message["headers"].append((b"set-cookie", state["session_cookie"]))
            await send(message)

        try:
            headers = Request(scope).headers
            length = headers.get("content-length", "")
            # Strip leading zeros and bound the conversion for very long lengths.
            length = length.lstrip("0")
            if length.isascii() and length.isdecimal() and (len(length) > 5 or int(length) > BODY_LIMIT):
                await JSONResponse({"detail": "The request is too large."}, 413)(scope, receive, send_response)
                return

            body = bytearray()
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                chunk = message.get("body", b"")
                if len(body) + len(chunk) > BODY_LIMIT:
                    await JSONResponse({"detail": "The request is too large."}, 413)(scope, receive, send_response)
                    return
                body.extend(chunk)
                if not message.get("more_body", False):
                    break

            data = bytes(body)

            async def replay_body():
                nonlocal data
                if data is None:
                    return await receive()
                message = {"type": "http.request", "body": data, "more_body": False}
                data = None
                return message

            await self.app(scope, replay_body, send_response)
        except Exception as exc:
            error = exc
            if status is None:
                code = getattr(exc, "status_code", 0) if isinstance(exc, groq.APIError) else 0
                if isinstance(exc, (groq.APIConnectionError, UnusableReply)) or code == 429 or 500 <= code <= 599:
                    response = JSONResponse({"detail": BUSY}, 503)
                else:
                    error_id = secrets.token_hex(4)
                    response = JSONResponse({"detail": "Something went wrong. Please try again.", "error_id": error_id}, 500)
                await response(scope, receive, send_response)
        finally:
            duration = perf_counter() - start
            callback = state.get("usage")
            usage = callback.usage_metadata if callback else {}
            model = callback.model if callback else None
            status = status if status is not None else 499
            # The route pattern, not the URL, because a visitor can type anything into a URL.
            route = getattr(scope.get("route"), "path", "-")
            logger.log(logging.ERROR if error else logging.INFO,
                       "%s %s status=%s duration=%.3fs refused=%s model=%s%s",
                       scope["method"], route, status, duration, state.get("refused"), model,
                       f" error_id={error_id} error={error_details(error)}" if error else "")
            if route == "/ask":
                observe(getattr(scope["app"].state, "langfuse", None), state, status, duration, model, usage, error)
