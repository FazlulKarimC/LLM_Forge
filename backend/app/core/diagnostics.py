"""Allow-listed platform diagnostics, distinct from application telemetry."""

import json
import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone

context = ContextVar("platform_diagnostic_context", default=None)
FIELDS = {
    "request_id",
    "project_id",
    "method",
    "route",
    "run_id",
    "attempt",
    "stage",
    "duration_ms",
    "outcome",
    "status_code",
    "exception_type",
    "case_index",
    "sqlstate",
    "retry_attempt",
}


def bind_context(**fields) -> None:
    """Attach allowlisted diagnostic fields to the current request context."""
    active = context.get()
    if active is None:
        active = {}
        context.set(active)
    for key, value in fields.items():
        if key in FIELDS and value is not None:
            active[key] = str(value) if key.endswith("_id") else value


class PlatformFormatter(logging.Formatter):
    def format(self, record):
        active = context.get() or {}
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "event": record.msg,
            **{key: value for key, value in active.items() if key in FIELDS},
        }
        payload.update(
            {
                key: str(value) if key.endswith("_id") else value
                for key, value in record.__dict__.items()
                if key in FIELDS
            }
        )
        return json.dumps(payload, default=str)


logger = logging.getLogger("app.platform")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(PlatformFormatter())
    logger.addHandler(handler)
    logger.propagate = False
logger.setLevel(logging.INFO)


@contextmanager
def timed_stage(stage, **identifiers):
    """Measure an operational span, retaining only formatter-allowlisted fields."""
    started = time.perf_counter()
    outcome = "completed"
    failure = {}
    try:
        yield
    except BaseException as exc:
        outcome = "interrupted"
        failure = {"exception_type": type(exc).__name__}
        raise
    finally:
        logger.info(
            "evaluation_timing",
            extra={
                **identifiers,
                **failure,
                "stage": stage,
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                "outcome": outcome,
            },
        )


def sanitize_sentry_event(event, hint):
    """Keep operational types/identifiers; discard bodies, values and breadcrumbs."""
    values = event.get("exception", {}).get("values", [])
    safe = {
        key: event[key]
        for key in (
            "event_id",
            "timestamp",
            "level",
            "platform",
            "environment",
            "release",
        )
        if key in event
    }
    if values:
        safe["exception"] = {
            "values": [{"type": item.get("type", "Exception")} for item in values]
        }
    safe["tags"] = {
        key: value for key, value in event.get("tags", {}).items() if key in FIELDS
    }
    return safe
