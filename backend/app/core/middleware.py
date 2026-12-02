import uuid
import time
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from app.core.diagnostics import context, logger
from app.core.observability import runtime_metrics, span_recorder


class RequestContextMiddleware(BaseHTTPMiddleware):
    """
    Middleware that assigns a unique request_id, logs allowlisted structured
    request telemetry, and updates bounded per-route runtime metrics.
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        request_id = str(uuid.uuid4())
        request.state.request_id = request_id

        started = time.perf_counter()
        token = context.set({"request_id": request_id})
        try:
            try:
                response = await call_next(request)
            except Exception as exc:
                duration_ms = round((time.perf_counter() - started) * 1000, 2)
                matched = request.scope.get("route")
                route_template = getattr(matched, "path", None) or "unmatched"
                runtime_metrics.record(request.method, route_template, 500, duration_ms)
                logger.error(
                    "http_request_failed",
                    extra={
                        "method": request.method,
                        "route": route_template,
                        "status_code": 500,
                        "duration_ms": duration_ms,
                        "exception_type": type(exc).__name__,
                    },
                )
                span_recorder.record_span(
                    name=f"{request.method} {route_template}",
                    kind="server",
                    duration_ms=duration_ms,
                    status="error",
                    attributes={
                        "method": request.method,
                        "route": route_template,
                        "status_code": 500,
                        "exception_type": type(exc).__name__,
                    },
                )
                raise

            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            matched = request.scope.get("route")
            route_template = getattr(matched, "path", None) or "unmatched"
            runtime_metrics.record(
                request.method, route_template, response.status_code, duration_ms
            )
            logger.info(
                "http_request_completed",
                extra={
                    "method": request.method,
                    "route": route_template,
                    "status_code": response.status_code,
                    "duration_ms": duration_ms,
                },
            )
            span_recorder.record_span(
                name=f"{request.method} {route_template}",
                kind="server",
                duration_ms=duration_ms,
                status="error" if response.status_code >= 500 else "ok",
                attributes={
                    "method": request.method,
                    "route": route_template,
                    "status_code": response.status_code,
                },
            )
        finally:
            context.reset(token)

        response.headers["X-Request-ID"] = request_id
        return response
