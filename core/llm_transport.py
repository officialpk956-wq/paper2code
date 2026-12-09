"""Provider boundary with bounded calls and privacy-preserving provenance."""

import hashlib
import json
import os
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic
from typing import Any

_trace: ContextVar[list[dict] | None] = ContextVar("llm_trace", default=None)
_observer: ContextVar[Callable | None] = ContextVar("llm_observer", default=None)
_preflight: ContextVar[Callable | None] = ContextVar("llm_preflight", default=None)
_reserve: ContextVar[Callable | None] = ContextVar("llm_reserve", default=None)
_settle: ContextVar[Callable | None] = ContextVar("llm_settle", default=None)
PROMPT_VERSION = "p2c-v1"


@contextmanager
def capture_llm_trace(*, observer=None, preflight=None, reserve=None, settle=None):
    records: list[dict] = []
    token = _trace.set(records)
    observer_token = _observer.set(observer)
    preflight_token = _preflight.set(preflight)
    reserve_token = _reserve.set(reserve)
    settle_token = _settle.set(settle)
    try:
        yield records
    finally:
        _settle.reset(settle_token)
        _reserve.reset(reserve_token)
        _preflight.reset(preflight_token)
        _observer.reset(observer_token)
        _trace.reset(token)


def _options(kwargs: dict[str, Any]) -> dict[str, Any]:
    trace = _trace.get()
    if trace is not None and len(trace) >= int(os.getenv("LLM_MAX_CALLS_PER_JOB", "100")):
        raise RuntimeError("LLM job call budget exhausted")
    check = _preflight.get()
    if check is not None:
        check()
    options = dict(kwargs)
    options.setdefault("timeout", float(os.getenv("LLM_REQUEST_TIMEOUT_SECONDS", "60")))
    options.setdefault("max_tokens", int(os.getenv("LLM_MAX_COMPLETION_TOKENS", "16384")))
    options.setdefault("num_retries", 0)
    if options["timeout"] <= 0 or options["max_tokens"] <= 0:
        raise ValueError("LLM timeout and token ceiling must be positive")
    return options


def _record(options, started, response=None, error=None, reservation=None):
    trace = _trace.get()
    if trace is None:
        return
    # Hash only; do not store prompts, document text, response text or credentials.
    messages = json.dumps(options.get("messages", []), sort_keys=True, default=str)
    usage = getattr(response, "usage", None)
    record = {
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": hashlib.sha256(messages.encode()).hexdigest(),
        "requested_model": options.get("model"),
        "served_model": getattr(response, "model", None),
        "duration_ms": round((monotonic() - started) * 1000),
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "error_type": type(error).__name__ if error else None,
        "cost_usd": getattr(response, "_hidden_params", {}).get("response_cost")
        if isinstance(getattr(response, "_hidden_params", None), dict)
        else None,
    }
    settle = _settle.get()
    if settle is not None and reservation is not None:
        settle(reservation, record)
    trace.append(record)
    observer = _observer.get()
    if observer is not None:
        observer(record)


class ProviderUnavailableError(RuntimeError):
    pass


TRANSIENT_ERRORS = frozenset(
    {
        "ConnectionError",
        "APIConnectionError",
        "Timeout",
        "TimeoutError",
        "ServiceUnavailableError",
        "InternalServerError",
        "RateLimitError",
    }
)


def _fallback_options(kwargs):
    options = dict(kwargs)
    if _reserve.get() is None:
        yield options
        return
    fallbacks = options.pop("fallbacks", []) or []
    options["num_retries"] = 0
    yield options
    for model in dict.fromkeys(
        m for m in fallbacks if isinstance(m, str) and m != options.get("model")
    ):
        yield {**options, "model": model}


def _can_fallback(exc):
    return isinstance(exc, ProviderUnavailableError) or type(exc).__name__ in TRANSIENT_ERRORS


def complete(*, provider=None, **kwargs):
    attempts = iter(_fallback_options(kwargs))
    options = next(attempts)
    while True:
        try:
            return _complete_once(provider=provider, **options)
        except Exception as exc:
            if not _can_fallback(exc):
                raise
            options = next(attempts, None)
            if options is None:
                raise


async def complete_async(*, provider=None, **kwargs):
    attempts = iter(_fallback_options(kwargs))
    options = next(attempts)
    while True:
        try:
            return await _complete_async_once(provider=provider, **options)
        except Exception as exc:
            if not _can_fallback(exc):
                raise
            options = next(attempts, None)
            if options is None:
                raise


def _complete_once(*, provider: Callable | None = None, **kwargs):
    if provider is None:
        from litellm import completion as provider
    options = _options(kwargs)
    reserve = _reserve.get()
    reservation = reserve(options) if reserve else None
    started = monotonic()
    try:
        response = provider(**options)
    except Exception as exc:
        _record(options, started, error=exc, reservation=reservation)
        raise
    _record(options, started, response=response, reservation=reservation)
    return response


async def _complete_async_once(*, provider: Callable | None = None, **kwargs):
    if provider is None:
        from litellm import acompletion as provider
    options = _options(kwargs)
    reserve = _reserve.get()
    reservation = reserve(options) if reserve else None
    started = monotonic()
    try:
        response = await provider(**options)
    except BaseException as exc:
        _record(options, started, error=exc, reservation=reservation)
        raise
    if options.get("stream") and reserve:
        return _accounted_stream(response, options, started, reservation)
    _record(options, started, response=response, reservation=reservation)
    return response


async def _accounted_stream(response, options, started, reservation):
    """Keep the reservation active until consumption finishes or disconnects."""
    last_usage = None
    error = None
    try:
        async for chunk in response:
            if getattr(chunk, "usage", None) is not None:
                last_usage = chunk
            yield chunk
    except BaseException as exc:
        error = exc
        raise
    finally:
        try:
            close = getattr(response, "aclose", None)
            if close:
                await close()
        finally:
            _record(options, started, response=last_usage, error=error, reservation=reservation)
