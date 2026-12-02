"""Lightweight, zero-infra runtime metrics, DB pool telemetry, and optional tracing."""

from __future__ import annotations

import json
import math
import secrets
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

from sqlalchemy import event
from sqlalchemy.pool import QueuePool

from app.core.config import settings
from app.core.diagnostics import FIELDS, context


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 2)
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lo = int(math.floor(rank))
    hi = min(len(sorted_values) - 1, lo + 1)
    frac = rank - lo
    value = sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])
    return round(value, 2)


@dataclass
class _RouteStats:
    method: str
    route: str
    durations: deque[float]
    requests: int = 0
    errors_4xx: int = 0
    errors_5xx: int = 0


class RuntimeMetricsCollector:
    """In-process rolling latency and status collector bounded per matched route."""

    def __init__(self, window_size: int = 256):
        self._window_size = window_size
        self._lock = Lock()
        self._started_at = time.monotonic()
        self._routes: dict[tuple[str, str], _RouteStats] = {}

    def reset(self) -> None:
        with self._lock:
            self._started_at = time.monotonic()
            self._routes.clear()

    def record(self, method: str, route: str, status_code: int, duration_ms: float) -> None:
        key = (method.upper(), route)
        with self._lock:
            stats = self._routes.get(key)
            if stats is None:
                stats = _RouteStats(
                    method=key[0],
                    route=key[1],
                    durations=deque(maxlen=self._window_size),
                )
                self._routes[key] = stats
            stats.requests += 1
            if 400 <= status_code < 500:
                stats.errors_4xx += 1
            elif status_code >= 500:
                stats.errors_5xx += 1
            stats.durations.append(max(0.0, float(duration_ms)))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            routes_out: list[dict[str, Any]] = []
            total_requests = 0
            total_errors_4xx = 0
            total_errors_5xx = 0
            for stats in self._routes.values():
                samples = sorted(stats.durations)
                total_requests += stats.requests
                total_errors_4xx += stats.errors_4xx
                total_errors_5xx += stats.errors_5xx
                routes_out.append(
                    {
                        "method": stats.method,
                        "route": stats.route,
                        "requests": stats.requests,
                        "errors_4xx": stats.errors_4xx,
                        "errors_5xx": stats.errors_5xx,
                        "p50_ms": _percentile(samples, 50.0),
                        "p95_ms": _percentile(samples, 95.0),
                        "avg_ms": round(sum(samples) / len(samples), 2) if samples else 0.0,
                        "max_ms": round(max(samples), 2) if samples else 0.0,
                    }
                )
            routes_out.sort(key=lambda item: (-item["requests"], item["route"], item["method"]))
            return {
                "uptime_seconds": round(time.monotonic() - self._started_at, 2),
                "total_requests": total_requests,
                "total_errors_4xx": total_errors_4xx,
                "total_errors_5xx": total_errors_5xx,
                "routes": routes_out,
            }


def get_db_pool_stats(db_engine) -> dict[str, Any]:
    """Inspect SQLAlchemy engine pool state without opening a DB connection."""
    sync_engine = getattr(db_engine, "sync_engine", db_engine)
    pool = getattr(sync_engine, "pool", None)
    pool_class = type(pool).__name__ if pool is not None else "unknown"
    if isinstance(pool, QueuePool):
        return {
            "pool_class": pool_class,
            "pool_size": int(pool.size()),
            "checked_in": int(pool.checkedin()),
            "checked_out": int(pool.checkedout()),
            "overflow": int(pool.overflow()),
            "max_overflow": int(settings.DB_MAX_OVERFLOW),
        }
    return {
        "pool_class": pool_class,
        "pool_size": None,
        "checked_in": None,
        "checked_out": None,
        "overflow": None,
        "max_overflow": None,
    }


def _sql_verb(statement: str | None) -> str:
    if not statement:
        return "UNKNOWN"
    first = statement.lstrip().split(None, 1)[0].upper()
    return first if first.isalpha() else "SQL"


class LocalSpanRecorder:
    """Bounded in-memory + optional JSONL span recorder containing zero secrets or payloads."""

    def __init__(self, max_spans: int = 200):
        self._spans: deque[dict[str, Any]] = deque(maxlen=max_spans)
        self._lock = Lock()
        self._otlp_tracer: Any = None

    def reset(self) -> None:
        with self._lock:
            self._spans.clear()

    def recent(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._spans)

    def record_span(
        self,
        *,
        name: str,
        kind: str,
        duration_ms: float,
        status: str = "ok",
        attributes: dict[str, Any] | None = None,
    ) -> None:
        if not settings.OTEL_ENABLED:
            return
        ctx = context.get() or {}
        trace_id = (ctx.get("request_id") or "").replace("-", "")[:32].ljust(32, "0")
        safe_attrs = {
            key: str(val) if key.endswith("_id") else val
            for key, val in (attributes or {}).items()
            if key in FIELDS and val is not None
        }
        if "project_id" not in safe_attrs and ctx.get("project_id"):
            safe_attrs["project_id"] = str(ctx["project_id"])
        span = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "trace_id": trace_id,
            "span_id": secrets.token_hex(8),
            "name": name,
            "kind": kind,
            "duration_ms": round(max(0.0, float(duration_ms)), 2),
            "status": status,
            "attributes": safe_attrs,
        }
        with self._lock:
            self._spans.append(span)
            if settings.OTEL_EXPORTER == "jsonl" and settings.OTEL_JSONL_PATH:
                target = Path(settings.OTEL_JSONL_PATH)
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(span) + "\n")

        if self._otlp_tracer is not None:
            with self._otlp_tracer.start_as_current_span(name) as otel_span:
                for key, value in safe_attrs.items():
                    otel_span.set_attribute(key, value)


runtime_metrics = RuntimeMetricsCollector()
span_recorder = LocalSpanRecorder()


def configure_tracing(app, db_engine) -> bool:
    """Attach lightweight SQLAlchemy/HTTP tracing only when OTEL_ENABLED is true."""
    if not settings.OTEL_ENABLED:
        return False

    sync_engine = getattr(db_engine, "sync_engine", db_engine)
    if not getattr(sync_engine, "_llmforge_tracing_hooked", False):

        @event.listens_for(sync_engine, "before_cursor_execute")
        def _before_cursor(conn, cursor, statement, parameters, context_, executemany):
            starts = conn.info.setdefault("_llmforge_sql_starts", [])
            starts.append((time.perf_counter(), _sql_verb(statement)))

        @event.listens_for(sync_engine, "after_cursor_execute")
        def _after_cursor(conn, cursor, statement, parameters, context_, executemany):
            starts = conn.info.get("_llmforge_sql_starts")
            if not starts:
                return
            started, verb = starts.pop()
            span_recorder.record_span(
                name=f"db.{verb}",
                kind="client",
                duration_ms=(time.perf_counter() - started) * 1000,
                attributes={"stage": "sql"},
            )

        sync_engine._llmforge_tracing_hooked = True

    if settings.OTEL_EXPORTER == "otlp" and span_recorder._otlp_tracer is None:
        try:
            from opentelemetry import trace  # type: ignore
            from opentelemetry.sdk.resources import Resource  # type: ignore
            from opentelemetry.sdk.trace import TracerProvider  # type: ignore
            from opentelemetry.sdk.trace.export import BatchSpanProcessor  # type: ignore
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (  # type: ignore
                OTLPSpanExporter,
            )

            provider = TracerProvider(
                resource=Resource.create({"service.name": settings.PROJECT_NAME})
            )
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
            trace.set_tracer_provider(provider)
            span_recorder._otlp_tracer = trace.get_tracer(__name__)
        except Exception:
            # Optional OpenTelemetry packages may not be installed in minimal deploys.
            span_recorder._otlp_tracer = None

    return True
