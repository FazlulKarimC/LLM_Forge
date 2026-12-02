"""Bounded hosted execution, independent of any queue or permanent worker."""

from __future__ import annotations

import asyncio
import concurrent.futures
from datetime import datetime, timedelta, timezone
from threading import Event, Lock
import time
from weakref import WeakKeyDictionary

from fastapi import HTTPException
from sqlalchemy import delete, select, update

from app.core.config import settings
from app.models.benchmark_reservation import BenchmarkReservation
from app.models.evaluation_execution import EvaluationCapacity


class ExecutionInterrupted(Exception):
    """An attempt no longer owns execution permission."""


class BenchmarkBudgetExceeded(Exception):
    """The attempt reached its explicit call or time budget."""


_ADMISSION_LOCKS: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = (
    WeakKeyDictionary()
)


def admission_lock() -> asyncio.Lock:
    """Serialize in-process benchmark admission across both Postgres and SQLite."""
    loop = asyncio.get_running_loop()
    lock = _ADMISSION_LOCKS.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _ADMISSION_LOCKS[loop] = lock
    return lock


async def run_blocking(function, *args):
    """Keep ownership until an issued synchronous call exits on cancellation."""
    task = asyncio.create_task(asyncio.to_thread(function, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError as cancellation:
        owner = getattr(function, "__self__", None)
        cancel_pending = getattr(owner, "cancel_pending", None)
        if cancel_pending:
            cancel_pending()
        # Cancelling to_thread does not stop its thread or its HTTP request.
        # Drain the bounded transport call before releasing the reservation.
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue  # Repeated cancellation still cannot stop the thread.
            except Exception:
                break
        if task.done() and not task.cancelled():
            task.exception()  # Consume an error received while draining.
        raise cancellation


def utcnow():
    return datetime.now(timezone.utc)


def aware(value):
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value


async def reserve_execution(db, *, project_id, kind, resource_id, attempt=None):
    """Claim the single global slot atomically in the caller's transaction.

    The existing capacity row is a mutex, held only during admission. Core-table
    queries deliberately count reservations across projects; no case data leaves
    this internal function. PostgreSQL serializes contenders on the mutex.
    """
    capacity = await db.scalar(
        select(EvaluationCapacity).where(EvaluationCapacity.id == 1).with_for_update()
    )
    if capacity is None:
        raise RuntimeError("Execution capacity is missing; apply database migrations")
    now = utcnow()
    table = BenchmarkReservation.__table__
    active = await db.scalar(
        select(table.c.id)
        .where(table.c.released_at.is_(None), table.c.expires_at > now)
        .limit(1)
    )
    if active is not None:
        raise HTTPException(
            429,
            "Server is busy with another benchmark or model job. Try again after it finishes.",
            headers={"Retry-After": "30"},
        )
    await db.execute(delete(table).where(table.c.expires_at < now - timedelta(days=1)))
    deadline = now + timedelta(seconds=settings.BENCHMARK_MAX_SECONDS)
    reservation = BenchmarkReservation(
        project_id=project_id,
        kind=kind,
        resource_id=str(resource_id),
        attempt=attempt,
        deadline_at=deadline,
        # Allow an issued call to finish before an abandoned slot can be reused.
        expires_at=deadline
        + timedelta(seconds=settings.BENCHMARK_CALL_TIMEOUT_SECONDS + 30),
    )
    db.add(reservation)
    await db.flush()
    return reservation


async def release_execution(db, *, kind, resource_id, attempt=None):
    query = update(BenchmarkReservation).where(
        BenchmarkReservation.kind == kind,
        BenchmarkReservation.resource_id == str(resource_id),
        BenchmarkReservation.released_at.is_(None),
    )
    if attempt is not None:
        query = query.where(BenchmarkReservation.attempt == attempt)
    await db.execute(query.values(released_at=utcnow()))


async def execution_deadline(db, *, kind, resource_id, attempt=None):
    query = select(BenchmarkReservation).where(
        BenchmarkReservation.kind == kind,
        BenchmarkReservation.resource_id == str(resource_id),
        BenchmarkReservation.released_at.is_(None),
    )
    if attempt is not None:
        query = query.where(BenchmarkReservation.attempt == attempt)
    row = await db.scalar(query)
    if row is None or aware(row.deadline_at) <= utcnow():
        raise BenchmarkBudgetExceeded(
            "Execution reservation expired; start a new attempt explicitly"
        )
    return aware(row.deadline_at)


async def reconcile_stranded_benchmarks(db) -> int:
    """Mark active benchmarks failed when their reservation is missing, released, or expired."""
    from app.models.experiment import Experiment
    from app.models.experiment_attempt import ExperimentAttempt
    from app.schemas.experiment import ExperimentStatus

    now = utcnow()
    try:
        # Acquire capacity mutex when present so concurrent startups serialize cleanly.
        await db.scalar(
            select(EvaluationCapacity)
            .where(EvaluationCapacity.id == 1)
            .with_for_update()
        )
        active_experiments = (
            await db.scalars(
                select(Experiment).where(
                    Experiment.deleted_at.is_(None),
                    Experiment.status.in_((ExperimentStatus.QUEUED, ExperimentStatus.RUNNING)),
                )
            )
        ).all()
        reconciled = 0
        for exp in active_experiments:
            reservation = await db.scalar(
                select(BenchmarkReservation).where(
                    BenchmarkReservation.kind == "benchmark",
                    BenchmarkReservation.resource_id == str(exp.id),
                    BenchmarkReservation.attempt == exp.current_attempt,
                )
            )
            is_stranded = (
                reservation is None
                or reservation.released_at is not None
                or aware(reservation.expires_at) <= now
            )
            if not is_stranded:
                continue
            exp.status = ExperimentStatus.FAILED
            exp.completed_at = now
            exp.error_message = "Execution interrupted by server restart; completed cases were kept"
            attempt_row = await db.get(ExperimentAttempt, (exp.id, exp.current_attempt))
            if attempt_row is not None:
                attempt_row.status = "failed"
                attempt_row.completed_at = now
            if reservation is not None and reservation.released_at is None:
                reservation.released_at = now
            reconciled += 1
        if reconciled:
            await db.commit()
        return reconciled
    except Exception:
        await db.rollback()
        raise


class BudgetedEngine:
    """Serialize generation and check ownership before every provider call.

    Calls happen on a worker thread; ownership checks run on the API event loop.
    A batch is deliberately sequential here, and never replays a partial batch.
    The underlying HTTP clients also have timeouts and no automatic retries.
    """

    def __init__(self, engine, *, deadline_at, ensure_active=None, max_calls=None):
        self.engine = engine
        self.loop = asyncio.get_running_loop()
        self.ensure_active = ensure_active
        self.max_calls = (
            max_calls if max_calls is not None else settings.BENCHMARK_MAX_CALLS
        )
        self.calls = 0
        self.deadline = time.monotonic() + max(
            0, (aware(deadline_at) - utcnow()).total_seconds()
        )
        self.lock = Lock()
        self.stop_requested = Event()
        self.call_log = []

    def cancel_pending(self):
        self.stop_requested.set()

    def check(self):
        if self.stop_requested.is_set():
            raise ExecutionInterrupted("Execution was cancelled")
        if time.monotonic() >= self.deadline:
            raise BenchmarkBudgetExceeded(
                "Benchmark time budget reached; completed cases were kept"
            )
        if self.ensure_active:
            if self.loop.is_closed() or not self.loop.is_running():
                raise ExecutionInterrupted("Execution event loop is no longer running")
            future = asyncio.run_coroutine_threadsafe(self.ensure_active(), self.loop)
            try:
                future.result(timeout=10)
            except concurrent.futures.TimeoutError as exc:
                future.cancel()
                raise ExecutionInterrupted(
                    "Timed out verifying active benchmark attempt"
                ) from exc
            except (concurrent.futures.CancelledError, RuntimeError) as exc:
                raise ExecutionInterrupted("Execution event loop interrupted") from exc

    def generate(self, prompt, config):
        # Verify active state outside self.lock so cross-thread checks never stall callers.
        self.check()
        with self.lock:
            if self.stop_requested.is_set():
                raise ExecutionInterrupted("Execution was cancelled")
            if time.monotonic() >= self.deadline:
                raise BenchmarkBudgetExceeded(
                    "Benchmark time budget reached; completed cases were kept"
                )
            if len(prompt.encode()) > 8 * 1024:
                raise BenchmarkBudgetExceeded("Compiled prompt exceeds the 8 KiB hosted input budget")
            if self.calls >= self.max_calls:
                raise BenchmarkBudgetExceeded(
                    "Benchmark call budget reached; completed cases were kept"
                )
            self.calls += 1  # An ambiguous response still consumes the call budget.
            result = self.engine.generate(prompt, config)
            self.call_log.append({
                "served_provider": result.served_provider,
                "served_model": result.served_model,
                "backend_provider": result.backend_provider,
                "requested_model": getattr(self.engine, "model_name", None),
                "usage_source": result.usage_source,
                "cost_source": result.cost_source,
                "tokens_input": result.tokens_input, "tokens_output": result.tokens_output,
                "cost_usd": result.cost_usd, "latency_ms": result.latency_ms,
                "latency_kind": result.latency_kind,
            })
            return result

    def __getattr__(self, name):
        return getattr(self.engine, name)
