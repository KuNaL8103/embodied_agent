"""Unit tests for the user-facing instruction CLI (no ROS runtime required)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
CLI_PATH = ROOT / "scripts/instruction_cli.py"


def _load_cli():
    spec = importlib.util.spec_from_file_location("instruction_cli_under_test", CLI_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cli = _load_cli()
pytestmark = pytest.mark.unit


def test_parse_args_validates_safe_bounded_instruction_contract(capsys):
    args = cli.parse_args(["Pick up the red cube.", "--timeout", "60", "--json"])
    assert args.instruction == "Pick up the red cube."
    assert args.timeout == 60.0
    assert args.json is True
    assert args.instruction_id.startswith("cli-")
    args2 = cli.parse_args(
        ["--instruction", "Place it.", "--instruction-id", "user-1", "--save-result", "/tmp/x.json"]
    )
    assert args2.instruction == "Place it."
    assert args2.instruction_id == "user-1"
    assert args2.timeout == cli.MAX_TIMEOUT_S
    for bad in (
        ["--timeout", "0", "x"],
        ["--timeout", "1501", "x"],
        ["--timeout", "nan", "x"],
        ["x", "--instruction", "y"],
        [""],
    ):
        with pytest.raises(SystemExit) as excinfo:
            cli.parse_args(bad)
        assert excinfo.value.code == 64
    # No unsafe overrides are exposed.
    help_text = cli.build_parser().format_help()
    for forbidden in (
        "--validator",
        "--recovery",
        "--closed-loop",
        "--allow-unsafe",
        "--safety",
        "--privileged",
        "--execution-options",
        "--raw-command",
    ):
        assert forbidden not in help_text
    assert "Exit codes" in help_text
    capsys.readouterr()


def test_status_exit_codes_are_distinct_and_structured():
    expected = {
        "SUCCESS": 0,
        "NEEDS_CLARIFICATION": 2,
        "INFEASIBLE": 3,
        "PERCEPTION_NEEDED": 4,
        "FAILED": 5,
        "TIMEOUT": 6,
        "CANCELLED": 7,
        "ESTOPPED": 8,
        "SCENE_CHANGED": 9,
        "UNKNOWN": 10,
    }
    for status, code in expected.items():
        assert cli.exit_code_for_status(status) == code
    assert len(set(expected.values())) == len(expected)


def test_result_to_payload_parses_all_structured_fields_and_formats_human_output():
    message = SimpleNamespace(
        success=True,
        task_id="task-1",
        instruction_id="iid-1",
        status="SUCCESS",
        error_code="",
        message="placed inside container",
        clarification_question="",
        clarification_json="{}",
        plan_json=json.dumps({"status": "PLAN", "steps": [{"skill": "pick"}]}),
        steps_json=json.dumps([{"skill": "pick", "final_outcome": "SUCCESS"}]),
        goal_verification_json=json.dumps({"status": "VERIFIED", "message": "inside verified"}),
        safety_outcome_json=json.dumps(
            {
                "estop_auto_cleared": False,
                "final_safety_state": {"state": "NOMINAL", "monitor_state": "NOMINAL"},
            }
        ),
        timing_json=json.dumps({"wall_s": {"total_instruction_wall_s": 12.5}}),
        recovery_summary_json=json.dumps({"recovery_attempts": 1}),
        completed_steps=2,
        failed_steps=0,
        recovery_attempts=1,
        trace_id="exec-trace-1",
        trace_path="/tmp/trace/exec-trace-1",
    )
    payload = cli.result_to_payload(message)
    assert payload["status"] == "SUCCESS"
    assert payload["plan"]["steps"][0]["skill"] == "pick"
    assert payload["goal_verification"]["status"] == "VERIFIED"
    assert payload["safety_outcome"]["final_safety_state"]["state"] == "NOMINAL"
    assert payload["completed_steps"] == 2
    assert payload["recovery_attempts"] == 1
    assert payload["trace_id"] == "exec-trace-1"
    assert payload["trace_path"] == "/tmp/trace/exec-trace-1"
    text = cli.format_human_result(payload)
    for expected in (
        "Status: SUCCESS",
        "Goal verification: VERIFIED",
        "Trace ID: exec-trace-1",
        "Trace path: /tmp/trace/exec-trace-1",
        "Final safety: NOMINAL",
    ):
        assert expected in text


class _FakeClient:
    def __init__(self, *, ready_error=None, result=None, on_wait=None):
        self.ready_error = ready_error
        self.result = result or {
            "status": "SUCCESS",
            "success": True,
            "task_id": "t1",
            "instruction_id": "iid",
            "trace_id": "tr1",
            "trace_path": "/tmp/tr1",
        }
        self.on_wait = on_wait
        self.closed = False
        self.submitted = None

    def wait_ready(self, timeout_s):
        if self.ready_error is not None:
            raise self.ready_error
        self.ready_timeout = timeout_s
        return {"ready": True}

    def submit_instruction(self, **kwargs):
        self.submitted = kwargs
        return dict(self.result), []

    def close(self):
        self.closed = True


def _args(instruction="Pick up the red cube.", **overrides):
    args = cli.parse_args([instruction, "--timeout", "120"])
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


@pytest.mark.parametrize(
    ("status", "expected_code"),
    [
        ("SUCCESS", 0),
        ("NEEDS_CLARIFICATION", 2),
        ("INFEASIBLE", 3),
        ("PERCEPTION_NEEDED", 4),
        ("FAILED", 5),
        ("TIMEOUT", 6),
        ("CANCELLED", 7),
        ("ESTOPPED", 8),
        ("SCENE_CHANGED", 9),
    ],
)
def test_run_cli_maps_action_result_status_and_saves_result(tmp_path, status, expected_code):
    result = {
        "status": status,
        "success": status == "SUCCESS",
        "task_id": "task",
        "instruction_id": "iid",
        "error_code": "E" if status != "SUCCESS" else "",
        "message": f"status {status}",
        "trace_id": "trace-1",
        "trace_path": str(tmp_path / "trace"),
    }
    fake = _FakeClient(result=result)
    save_path = tmp_path / "out/result.json"
    args = _args(save_result=str(save_path))
    code, payload = cli.run_cli(args, client_factory=lambda: fake)
    assert code == expected_code
    assert payload["status"] == status
    assert payload["trace_id"] == "trace-1"
    assert fake.closed is True
    assert fake.submitted["instruction"] == "Pick up the red cube."
    assert fake.submitted["timeout_s"] == 120.0
    saved = json.loads(save_path.read_text(encoding="utf-8"))
    assert saved["status"] == status
    assert saved["instruction"] == "Pick up the red cube."
    assert saved["trace_path"] == str(tmp_path / "trace")


def test_run_cli_readiness_error_is_distinct_and_safe():
    fake = _FakeClient(ready_error=cli.CliReadinessError("interfaces unavailable"))
    code, payload = cli.run_cli(_args(), client_factory=lambda: fake)
    assert code == cli.EXIT_READINESS_OR_ERROR
    assert payload["status"] == "FAILED"
    assert payload["error_code"] == "SYSTEM_NOT_READY"
    assert "interfaces unavailable" in payload["message"]
    assert fake.submitted is None
    assert fake.closed is True


def test_cli_json_and_human_output_include_outcome_and_trace(tmp_path, capsys, monkeypatch):
    fake = _FakeClient(
        result={
            "status": "NEEDS_CLARIFICATION",
            "success": False,
            "instruction_id": "iid",
            "error_code": "",
            "message": "ambiguous",
            "clarification_question": "Which block?",
            "trace_id": "trace-c",
            "trace_path": "/tmp/trace-c",
        }
    )
    monkeypatch.setattr(cli, "InstructionCliClient", lambda: fake)
    code = cli.main(["Move the block.", "--json", "--quiet"])
    assert code == 2
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "NEEDS_CLARIFICATION"
    assert out["clarification_question"] == "Which block?"
    assert out["trace_id"] == "trace-c"
    fake2 = _FakeClient()
    monkeypatch.setattr(cli, "InstructionCliClient", lambda: fake2)
    code = cli.main(["Pick it up.", "--quiet"])
    assert code == 0
    text = capsys.readouterr().out
    assert "Status: SUCCESS" in text
    assert "Trace ID: tr1" in text
    assert "Trace path: /tmp/tr1" in text


def test_cli_has_no_dynamic_execution_or_privileged_imports():
    source = CLI_PATH.read_text(encoding="utf-8")
    for forbidden in (
        "embodied_eval",
        "fault_injection",
        "/sim_eval",
        "get_ground_truth",
        "GetGroundTruth",
        "--execution-options",
        "subprocess",
        "os.system",
        "eval(",
        "exec(",
        "/safety/reset",
    ):
        assert forbidden not in source
    assert 'goal.execution_options_json = ""' in source
    assert "signal.signal(signal.SIGINT" in source
