"""Persisted SDK evaluation lifecycle shared by dashboard and project-key APIs."""

from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.evaluation import EvaluationResult, EvaluationRun
from app.models.prompt import Prompt
from app.models.prompt_version import PromptVersion
from app.models.workspace import Project
from app.schemas.evaluation import EvaluationSubmission, run_response


async def lock_project(db, project_id):
    # Serialize admissions without blocking FK KEY SHARE checks from progress inserts.
    await db.scalar(
        select(Project).where(Project.id == project_id).with_for_update(key_share=True)
    )


async def find_run(db, run_id: UUID):
    run = await db.scalar(select(EvaluationRun).where(EvaluationRun.id == run_id))
    if run is None:
        raise HTTPException(404, "Evaluation not found")
    return run


def score_summary(results, total, config=None):
    """Aggregate per-check pass counts and means from EvaluationResult rows."""
    summaries = {}
    for result in results:
        for index, check in enumerate(result.get("checks", [])):
            key = (
                check.get("assignment", f"inline:{index}"),
                check.get("name", check["kind"]),
            )
            metric = summaries.setdefault(
                key,
                {
                    "assignment": key[0],
                    "name": key[1],
                    "evaluator_name": check.get("evaluator_name"),
                    "evaluator_version_id": check.get("evaluator_version_id"),
                    "data_type": check.get(
                        "data_type", "numeric" if check.get("score") is not None else "boolean"
                    ),
                    "required": check.get("required", True),
                    "count": 0,
                    "errors": 0,
                    "passed": 0,
                    "sum": 0.0,
                    "categories": {},
                },
            )
            if check.get("error"):
                metric["errors"] += 1
                continue
            value = check.get("value", check.get("score", check["passed"]))
            metric["count"] += 1
            metric["passed"] += int(check["passed"])
            if metric["data_type"] == "categorical":
                metric["categories"][value] = metric["categories"].get(value, 0) + 1
            else:
                metric["sum"] += float(value)
    for metric in summaries.values():
        metric["missing"] = max(0, total - metric["count"] - metric["errors"])
        summed = metric.pop("sum")
        metric["mean"] = (
            summed / metric["count"]
            if metric["count"] and metric["data_type"] != "categorical"
            else None
        )
    return list(summaries.values())


async def list_runs(
    db: AsyncSession,
    offset: int = 0,
    limit: int = 50,
    search: str = "",
    status: str | None = None,
    reference_run_id: UUID | None = None,
):
    query = select(EvaluationRun)
    if reference_run_id:
        reference = await find_run(db, reference_run_id)
        source = reference.config.get("source")
        if source == "sdk_local":
            query = query.where(
                EvaluationRun.config["source"].as_string() == "sdk_local",
                EvaluationRun.config["dataset_fingerprint"].as_string()
                == reference.config.get("dataset_fingerprint"),
                EvaluationRun.config["scoring_fingerprint"].as_string()
                == reference.config.get("scoring_fingerprint"),
            )
        elif source == "sdk_submission":
            query = query.where(
                EvaluationRun.config["source"].as_string() == "sdk_submission",
                EvaluationRun.config["dataset_name"].as_string()
                == reference.config.get("dataset_name"),
                EvaluationRun.total == reference.total,
            )
            if reference.config.get("dataset_fingerprint"):
                query = query.where(
                    EvaluationRun.config["dataset_fingerprint"].as_string()
                    == reference.config["dataset_fingerprint"]
                )
        else:
            query = query.where(EvaluationRun.id == None)  # noqa: E711
    if status:
        query = query.where(EvaluationRun.status == status)
    if search:
        escaped = search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        query = query.where(
            EvaluationRun.config["prompt_name"]
            .as_string()
            .ilike(f"%{escaped}%", escape="\\")
        )
    total = await db.scalar(select(func.count()).select_from(query.subquery()))
    items = (
        await db.scalars(
            query.order_by(EvaluationRun.created_at.desc(), EvaluationRun.id)
            .offset(offset)
            .limit(limit)
        )
    ).all()
    response = {"items": [run_response(run) for run in items], "total": total}
    await db.commit()
    return response


async def get_run(run_id: UUID, db: AsyncSession):
    run = await find_run(db, run_id)
    results = (
        await db.scalars(
            select(EvaluationResult)
            .where(EvaluationResult.run_id == run.id)
            .order_by(EvaluationResult.case_index)
        )
    ).all()
    result_rows = [{"case_index": result.case_index, **result.data} for result in results]
    response = {
        "run": run_response(run),
        "results": result_rows,
        "score_summary": score_summary(result_rows, run.total, run.config),
    }
    await db.commit()
    return response


async def submit_results(data: EvaluationSubmission, db: AsyncSession, token=None):
    from app.services.evaluation_idempotency import replay, remember

    await lock_project(db, db.info["project_id"])
    prior = await replay(db, token, data)
    if prior:
        return run_response(prior)
    version = await db.scalar(
        select(PromptVersion).where(PromptVersion.id == data.prompt_version_id)
    )
    if version is None:
        raise HTTPException(404, "Prompt version not found")
    prompt = await db.scalar(select(Prompt).where(Prompt.id == version.prompt_id))
    if prompt is None or prompt.archived:
        raise HTTPException(409, "Restore the prompt before submitting results")
    if sorted(result.case_index for result in data.results) != list(
        range(len(data.results))
    ):
        raise HTTPException(
            422, "Submit sequential case_index values starting from 0 with no duplicates"
        )
    for result in data.results:
        if result.error is None and (result.output is None or not result.checks):
            raise HTTPException(
                422, "Successful cases require an output and at least one check"
            )
    config = {
        "source": "sdk_submission",
        "provider": "external",
        "model": data.model,
        "prompt_name": prompt.name,
        "prompt_version": version.version,
        "dataset_name": data.dataset_name,
        "dataset_version": None,
        "dataset_fingerprint": data.dataset_fingerprint,
        "scoring_fingerprint": data.scoring_fingerprint,
        "reporting": "cases",
        "is_mock": False,
        "assertions": [],
        "metrics": data.metrics,
    }
    run = EvaluationRun(
        config=config,
        prompt_version_id=version.id,
        status="completed",
        total=len(data.results),
        completed=len(data.results),
        passed=0,
        errors=0,
    )
    db.add(run)
    await db.flush()
    for result in data.results:
        passed = result.error is None and all(check.passed for check in result.checks)
        run.passed += int(passed)
        run.errors += int(result.error is not None)
        record = {
            "name": result.name or f"Case {result.case_index + 1}",
            "inputs": result.inputs,
            "expected_output": result.expected_output,
            "output": result.output,
            "error": result.error,
            "passed": passed,
            "checks": [
                {
                    "kind": "external:" + check.name,
                    "name": check.name,
                    **check.model_dump(exclude={"name"}, exclude_none=True),
                }
                for check in result.checks
            ],
            "latency_ms": result.latency_ms,
            "tokens_input": result.tokens_input,
            "tokens_output": result.tokens_output,
        }
        db.add(
            EvaluationResult(run_id=run.id, case_index=result.case_index, data=record)
        )
    remember(db, token, data, run)
    await db.commit()
    return run_response(run)
