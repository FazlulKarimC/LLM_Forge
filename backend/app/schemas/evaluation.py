import math
from typing import Literal
from uuid import UUID

from pydantic import Field, field_validator, model_validator

from app.schemas.prompt import CompileRequest, StrictModel
from app.core.request_limits import LOCAL_REPORT_MAX_BYTES

EvaluationProvider = Literal["mock", "groq", "openrouter", "openai"]
JudgeProvider = Literal["groq", "openrouter", "openai"]


class DatasetCase(StrictModel):
    inputs: dict[str, str] = Field(default_factory=dict, max_length=100)
    expected_output: str | None = Field(default=None, max_length=32_000)
    name: str = Field(default="", max_length=200)

    @field_validator("inputs")
    @classmethod
    def bounded(cls, value):
        return CompileRequest.bounded_variables(value)


class SubmittedCheck(StrictModel):
    name: str = Field(min_length=1, max_length=120)
    passed: bool
    score: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    reason: str = Field(default="", max_length=2000)


class SubmittedResult(StrictModel):
    case_index: int = Field(ge=0, le=99)
    name: str = Field(default="", max_length=200)
    inputs: dict[str, str] = Field(default_factory=dict, max_length=100)
    expected_output: str | None = Field(default=None, max_length=32_000)
    output: str | None = Field(default=None, max_length=32_000)
    error: str | None = Field(default=None, min_length=1, max_length=2000)
    checks: list[SubmittedCheck] = Field(default_factory=list, max_length=10)
    latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    tokens_input: int | None = Field(default=None, ge=0, le=1_000_000)
    tokens_output: int | None = Field(default=None, ge=0, le=1_000_000)

    @field_validator("inputs")
    @classmethod
    def bounded_inputs(cls, value):
        return CompileRequest.bounded_variables(value)


class EvaluationSubmission(StrictModel):
    prompt_version_id: UUID
    dataset_name: str = Field(min_length=1, max_length=200)
    dataset_fingerprint: str | None = Field(default=None, pattern=r"^sha256:[a-f0-9]{64}$")
    scoring_fingerprint: str | None = Field(default=None, pattern=r"^sha256:[a-f0-9]{64}$")
    model: str = Field(min_length=1, max_length=255)
    results: list[SubmittedResult] = Field(min_length=1, max_length=100)
    metrics: dict[str, float] = Field(default_factory=dict, max_length=20)

    @model_validator(mode="after")
    def bounded_payload(self):
        if len(self.model_dump_json().encode()) > 1_000_000:
            raise ValueError("Evaluation submissions are limited to 1 MB")
        return self

    @field_validator("metrics")
    @classmethod
    def bounded_metrics(cls, value):
        if any(
            not key.strip() or len(key) > 100 or not math.isfinite(score)
            for key, score in value.items()
        ):
            raise ValueError(
                "Metrics require names up to 100 characters and finite numbers"
            )
        return value


def run_response(run):
    return {
        key: getattr(run, key)
        for key in (
            "id",
            "prompt_version_id",
            "config",
            "status",
            "total",
            "completed",
            "passed",
            "errors",
            "error",
            "created_at",
            "updated_at",
        )
    }


class LocalEvaluationSubmission(StrictModel):
    """Bounded content-free report; no dataset rows or provider execution."""
    prompt_version_id: UUID
    dataset_name: str = Field(min_length=1, max_length=200)
    dataset_fingerprint: str = Field(pattern=r"^sha256:[a-f0-9]{64}$")
    scoring_fingerprint: str = Field(pattern=r"^sha256:[a-f0-9]{64}$")
    model: str = Field(min_length=1, max_length=255)
    total: int = Field(ge=1, le=1_000_000, strict=True)
    completed: int = Field(ge=0, strict=True)
    passed: int = Field(ge=0, strict=True)
    errors: int = Field(ge=0, strict=True)
    status: Literal["completed", "failed", "cancelled"] = "completed"
    metrics: dict[str, float] = Field(default_factory=dict, max_length=20)

    @model_validator(mode="after")
    def valid_report(self):
        if not self.passed + self.errors <= self.completed <= self.total:
            raise ValueError("Invalid evaluation counts")
        if self.status == "completed" and self.completed != self.total:
            raise ValueError("Completed reports must cover every case")
        if any(not name.strip() or len(name) > 100 or not math.isfinite(value)
               for name, value in self.metrics.items()):
            raise ValueError("Metrics require bounded names and finite values")
        if len(self.model_dump_json().encode()) > LOCAL_REPORT_MAX_BYTES:
            raise ValueError("Normalized local reports are limited to 64,000 bytes")
        return self
