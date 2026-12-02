"""Persist SDK-reported summaries and per-case submissions without hosted datasets."""

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from app.models.prompt import Prompt
from app.models.prompt_version import PromptVersion
from app.models.evaluation import EvaluationRun
from app.schemas.evaluation import run_response
from app.services.evaluation_runs import lock_project
from app.services.evaluation_idempotency import idempotency_guard, replay, remember


async def submit_local(data, db, token=None):
    project_id = db.info["project_id"]
    async with idempotency_guard(project_id, token):
        await lock_project(db, project_id)
        prior = await replay(db, token, data)
        if prior:
            return run_response(prior)
        version = await db.scalar(
            select(PromptVersion).where(PromptVersion.id == data.prompt_version_id)
        )
        prompt = (
            await db.scalar(select(Prompt).where(Prompt.id == version.prompt_id))
            if version
            else None
        )
        if not prompt or prompt.archived:
            raise HTTPException(404, "Prompt version not found")
        run = EvaluationRun(
            prompt_version_id=version.id,
            status=data.status,
            total=data.total,
            completed=data.completed,
            passed=data.passed,
            errors=data.errors,
            config={
                "source": "sdk_local",
                "provider": "external",
                "model": data.model,
                "prompt_name": prompt.name,
                "prompt_version": version.version,
                "dataset_name": data.dataset_name,
                "dataset_fingerprint": data.dataset_fingerprint,
                "scoring_fingerprint": data.scoring_fingerprint,
                "reporting": "summary",
                "metrics": data.metrics,
            },
        )
        db.add(run)
        await db.flush()
        remember(db, token, data, run)
        try:
            await db.commit()
        except IntegrityError:
            await db.rollback()
            if token is not None:
                prior = await replay(db, token, data)
                if prior:
                    return run_response(prior)
            raise
        return run_response(run)


def compatible(candidate, reference):
    c_source = candidate.config.get("source")
    r_source = reference.config.get("source")
    if c_source == "sdk_local" or r_source == "sdk_local":
        return (
            c_source == r_source == "sdk_local"
            and candidate.config.get("dataset_fingerprint")
            == reference.config.get("dataset_fingerprint")
            and candidate.config.get("scoring_fingerprint")
            == reference.config.get("scoring_fingerprint")
        )
    if c_source != "sdk_submission" or r_source != "sdk_submission":
        return False
    if candidate.config.get("dataset_name") != reference.config.get("dataset_name"):
        return False
    if candidate.total != reference.total:
        return False
    c_fp = candidate.config.get("dataset_fingerprint")
    r_fp = reference.config.get("dataset_fingerprint")
    if c_fp or r_fp:
        return c_fp == r_fp
    return True
