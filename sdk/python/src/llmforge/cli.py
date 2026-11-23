"""CI exit codes: 0 pass, 1 quality regression, 2 configuration/runtime failure."""

import argparse
import json
from pathlib import Path

from .client import LLMForge, LLMForgeError
from .models import Evaluation


def write_report(path, result):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(result.to_dict(), indent=2, allow_nan=False), encoding="utf-8"
    )


def gate(result, minimum):
    run = result.run
    counts = [run.get(key) for key in ("total", "completed", "passed", "errors")]
    if any(type(value) is not int or value < 0 for value in counts):
        raise ValueError("Invalid evaluation counts")
    total, completed, passed, errors = counts
    if total == 0 or not passed + errors <= completed <= total:
        raise ValueError("Invalid evaluation counts")
    if (
        result.status not in ("completed", "failed", "cancelled")
        or result.status == "completed"
        and completed != total
    ):
        raise ValueError("Evaluation has not finished")
    print(
        f"{result.id}: {result.status}; {passed}/{total} passed ({result.pass_rate:.1%}); {errors} errors"
    )
    if result.status != "completed":
        return 2
    return 0 if result.meets_threshold(minimum) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="llmforge",
        description="Evaluate prompts locally and gate CI on evaluation quality",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    local = sub.add_parser(
        "evaluate-local",
        help="Evaluate local JSON/JSONL cases with an echo task; use Python callbacks for live models",
    )
    local.add_argument("--prompt", required=True)
    local.add_argument("--version", required=True, type=int)
    local.add_argument("--dataset", required=True, help="Local JSON/JSONL path")
    local.add_argument(
        "--upload",
        action="store_true",
        help="Upload summary only with an evaluation-enabled key",
    )
    local.add_argument("--output", default="artifacts/evaluation.json")
    local.add_argument("--min-pass-rate", type=float, default=1.0)
    check = sub.add_parser(
        "check", help="Gate a previously exported evaluation JSON report"
    )
    check.add_argument("report")
    check.add_argument("--min-pass-rate", type=float, default=1.0)
    args = parser.parse_args(argv)
    try:
        if not 0 <= args.min_pass_rate <= 1:
            raise ValueError("Minimum pass rate must be between 0 and 1")
        if args.command == "evaluate-local":
            with LLMForge() as client:
                prompt = client.get_prompt(args.prompt, version=args.version)
                result = client.evaluate_local(
                    prompt,
                    args.dataset,
                    task=lambda compiled: compiled,
                    evaluators={
                        "exact_match": lambda output, case: output
                        == case.get("expected_output")
                    },
                    scoring_version="exact-match-v1",
                    model="local-echo-demo",
                    upload=args.upload,
                    report_path=args.output,
                )
            return gate(result, args.min_pass_rate)
        data = json.loads(Path(args.report).read_text(encoding="utf-8"))
        result = Evaluation(run=data["run"], results=data["results"])
        return gate(result, args.min_pass_rate)
    except (LLMForgeError, ValueError, OSError, KeyError, TypeError) as exc:
        # LLMForgeError is already sanitized; local errors contain no provider bodies.
        print(f"Evaluation gate failed: {exc}")
        return 2
