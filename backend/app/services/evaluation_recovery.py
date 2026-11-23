"""Compact analytical reads and case comparison for persisted SDK evaluations."""

from fastapi import HTTPException
from sqlalchemy import select
from app.models.evaluation import EvaluationResult
from app.schemas.evaluation import run_response
from app.services.evaluation_runs import find_run, score_summary


async def summary(db, run_id):
    run = await find_run(db, run_id)
    results = (
        await db.scalars(
            select(EvaluationResult)
            .where(EvaluationResult.run_id == run.id)
            .order_by(EvaluationResult.case_index)
        )
    ).all()
    checks = [
        check
        for result in results
        for check in (result.data.get("checks") or [])
    ]
    result = {
        "run": run_response(run),
        "results": [],
        "score_summary": score_summary([{"checks": checks}], run.total, run.config),
        "usage": {
            "generation": {
                "tokens_input": sum((r.data.get("tokens_input") or 0) for r in results),
                "tokens_output": sum((r.data.get("tokens_output") or 0) for r in results),
            },
            "judging": {
                "tokens_input": sum(
                    check.get("tokens_input") or 0
                    for check in checks
                ),
                "tokens_output": sum(
                    check.get("tokens_output") or 0
                    for check in checks
                ),
            },
        },
    }
    await db.commit()
    return result


async def cases(db, run_id, offset, limit, filter, reference_id=None):
    from app.repositories.evaluation_reads import case_rows

    run = await find_run(db, run_id)
    if run.config.get("source") == "sdk_local":
        if reference_id or filter != "all":
            raise HTTPException(
                409,
                "Per-case comparisons require uploaded case results; this is a summary-only report",
            )
        return {"items": [], "total": 0, "offset": offset, "limit": limit}
    if reference_id:
        reference = await find_run(db, reference_id)
        from app.services.local_evaluations import compatible

        if not compatible(run, reference):
            raise HTTPException(422, "Compare runs using compatible datasets")
    elif filter in ("improved", "regressed", "unchanged", "comparison_errors"):
        raise HTTPException(422, "Select a reference run for comparison filters")
    payload = await case_rows(db, run.id, offset, limit, filter, reference_id)
    if reference_id:
        payload["comparison_totals"] = {
            name: (await case_rows(db, run.id, 0, 1, name, reference_id))["total"]
            for name in ("improved", "regressed", "unchanged", "comparison_errors")
        }
    await db.commit()
    return payload


async def case_detail(db, run_id, case_index):
    run = await find_run(db, run_id)
    if run.config.get("source") == "sdk_local":
        raise HTTPException(404, "Case content is retained in the local SDK report")
    result = await db.scalar(
        select(EvaluationResult).where(
            EvaluationResult.run_id == run_id, EvaluationResult.case_index == case_index
        )
    )
    if result is None:
        raise HTTPException(404, "Case result not found")
    await db.commit()
    return {"case_index": result.case_index, **result.data}
