import json

import pytest
from llmforge import Evaluation
from llmforge.cli import gate, main


@pytest.mark.parametrize(
    "changes,minimum,code",
    [
        ({}, 1, 0),
        ({"passed": 1}, 1, 1),
        ({"passed": 1}, 0.5, 0),
        ({"errors": 1, "passed": 1}, 0.5, 1),
        ({"status": "cancelled"}, 0, 2),
    ],
)
def test_gate(changes, minimum, code, completed_run):
    assert gate(Evaluation({**completed_run, **changes}, []), minimum) == code


def test_offline_cli_report_and_bad_counts(tmp_path, completed_run):
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"run": completed_run, "results": []}))
    assert main(["check", str(report)]) == 0
    report.write_text(
        json.dumps({"run": {**completed_run, "passed": 100}, "results": []})
    )
    assert main(["check", str(report)]) == 2
    assert main(["check", str(report), "--min-pass-rate", "NaN"]) == 2
