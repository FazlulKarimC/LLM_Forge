"""Actor-scoped dispatch tokens. All fingerprints exclude provider credentials."""

import asyncio
from contextlib import asynccontextmanager
import hashlib
import json
from datetime import timedelta
from weakref import WeakKeyDictionary
from fastapi import HTTPException
from sqlalchemy import delete, select
from app.models.evaluation_execution import EvaluationIdempotency
from app.models.evaluation import EvaluationRun
from app.models.prompt import now

_KEY_LOCKS: WeakKeyDictionary[asyncio.AbstractEventLoop, dict[tuple, asyncio.Lock]] = (
    WeakKeyDictionary()
)


@asynccontextmanager
async def idempotency_guard(project_id, token):
    """Serialize identical in-process idempotency keys cleanly before DB commit."""
    if token is None:
        yield
        return
    actor, operation, key = token
    loop = asyncio.get_running_loop()
    locks = _KEY_LOCKS.setdefault(loop, {})
    lock_key = (str(project_id), actor, operation, key)
    lock = locks.get(lock_key)
    if lock is None:
        lock = asyncio.Lock()
        locks[lock_key] = lock
    async with lock:
        yield


def fingerprint(data):
    public = data.model_dump(mode="json")
    return hashlib.sha256(
        json.dumps(public, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


async def replay(db, token, data):
    if token is None:
        return None
    actor, operation, key = token
    if (
        not key
        or len(key) > 128
        or not key.isascii()
        or any(ord(c) < 33 or ord(c) > 126 for c in key)
    ):
        raise HTTPException(
            422, "Idempotency-Key must contain 1–128 visible ASCII characters"
        )
    await db.execute(
        delete(EvaluationIdempotency).where(EvaluationIdempotency.expires_at <= now())
    )
    row = await db.scalar(
        select(EvaluationIdempotency).where(
            EvaluationIdempotency.actor == actor,
            EvaluationIdempotency.operation == operation,
            EvaluationIdempotency.key == key,
        )
    )
    if row:
        if row.fingerprint != fingerprint(data):
            raise HTTPException(
                409, "Idempotency-Key was already used for a different request"
            )
        return await db.scalar(
            select(EvaluationRun).where(EvaluationRun.id == row.run_id)
        )
    return None


def remember(db, token, data, run):
    if token:
        actor, operation, key = token
        db.add(
            EvaluationIdempotency(
                project_id=run.project_id,
                actor=actor,
                operation=operation,
                key=key,
                fingerprint=fingerprint(data),
                run_id=run.id,
                expires_at=now() + timedelta(hours=24),
            )
        )
