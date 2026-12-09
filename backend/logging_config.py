import contextvars
import json
import logging
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware

request_id_ctx = contextvars.ContextVar("request_id", default=None)


def method_label(method):
    return (
        method
        if method
        in {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS", "TRACE", "CONNECT"}
        else "OTHER"
    )


def route_label(request):
    return getattr(request.scope.get("route"), "path", None) or "unmatched"


class JSONFormatter(logging.Formatter):
    def format(self, record):
        data = {
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "time": self.formatTime(record),
            "request_id": getattr(record, "request_id", None) or request_id_ctx.get(),
        }
        for field in ("method", "route", "status_code", "duration_ms"):
            if hasattr(record, field):
                data[field] = getattr(record, field)
        return json.dumps(data)


class RequestIDMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        request_id = str(uuid.uuid4())
        request.state.request_id = request.state.trace_id = request_id
        token = request_id_ctx.set(request_id)
        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request_id
            response.headers["X-Trace-ID"] = request_id
            return response
        finally:
            logging.getLogger(__name__).info(
                "request_completed",
                extra={
                    "method": method_label(request.method),
                    "route": route_label(request),
                    "status_code": status,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                },
            )
            request_id_ctx.reset(token)
