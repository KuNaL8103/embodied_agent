"""Unit tests for smoke-test result reporting helpers."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

import smoke_common

pytestmark = pytest.mark.unit


def valid_result(**overrides) -> dict:
    result = {
        "smoke_test": "smoke_xx_example",
        "dependency": "Example",
        "dependency_version": "1.0.0",
        "command": "python3 example.py",
        "device_backend": "CPU",
        "expected_behavior": "Example behavior",
        "observed_behavior": "Example observed",
        "runtime_sec": 1.25,
        "memory": {"peak_rss_mib": 123.4},
        "status": "PASS",
        "errors": [],
        "evidence": ["artifacts/validation/example/result.json"],
    }
    result.update(overrides)
    return result


def test_validate_result_accepts_valid_result():
    assert smoke_common.validate_result(valid_result()) == []
    assert smoke_common.validate_result(valid_result(status="NOT RUN", runtime_sec=None)) == []
    assert smoke_common.validate_result(valid_result(status="BLOCKED")) == []


def test_validate_result_rejects_missing_and_malformed_fields():
    result = valid_result()
    del result["command"]
    assert any("command" in error for error in smoke_common.validate_result(result))

    assert any(
        "invalid status" in e for e in smoke_common.validate_result(valid_result(status="OK"))
    )
    assert any("negative" in e for e in smoke_common.validate_result(valid_result(runtime_sec=-1)))
    assert any(
        "finite" in e for e in smoke_common.validate_result(valid_result(runtime_sec=math.nan))
    )
    assert any(
        "finite" in e for e in smoke_common.validate_result(valid_result(runtime_sec=math.inf))
    )
    assert any(
        "runtime_sec" in e for e in smoke_common.validate_result(valid_result(runtime_sec=True))
    )
    assert any("memory" in e for e in smoke_common.validate_result(valid_result(memory=[])))
    assert any("errors" in e for e in smoke_common.validate_result(valid_result(errors="none")))
    assert any("evidence" in e for e in smoke_common.validate_result(valid_result(evidence="file")))
    assert any(
        "smoke_test" in e for e in smoke_common.validate_result(valid_result(smoke_test=" "))
    )


def test_write_result_validates_and_adds_timestamp(tmp_path):
    output = tmp_path / "nested" / "result.json"
    written = smoke_common.write_result(output, valid_result())
    assert written == output
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["status"] == "PASS"
    assert "tested_at_utc" in data

    with pytest.raises(ValueError, match="invalid smoke-test result"):
        smoke_common.write_result(tmp_path / "bad.json", valid_result(status="INVALID"))
    assert not (tmp_path / "bad.json").exists()


def test_aggregate_and_markdown_table(tmp_path):
    task_dir = tmp_path / "validation"
    smoke_common.write_result(
        task_dir / "first" / "result.json",
        valid_result(smoke_test="smoke_a", status="PASS", runtime_sec=0.5),
    )
    smoke_common.write_result(
        task_dir / "second" / "result.json",
        valid_result(smoke_test="smoke_b", status="FAIL", runtime_sec=None, errors=["boom"]),
    )
    summary = smoke_common.aggregate_results(task_dir)
    assert summary["total"] == 2
    assert summary["counts"] == {"PASS": 1, "FAIL": 1, "BLOCKED": 0, "NOT RUN": 0}
    by_name = {item["smoke_test"]: item for item in summary["results"]}
    assert by_name["smoke_a"]["status"] == "PASS"
    assert by_name["smoke_b"]["status"] == "FAIL"
    table = smoke_common.markdown_table(summary)
    assert "| smoke_a |" in table
    assert "| smoke_b |" in table
    assert "NOT MEASURED" in table


def test_aggregate_rejects_invalid_result_file(tmp_path):
    bad_dir = tmp_path / "validation" / "broken"
    bad_dir.mkdir(parents=True)
    (bad_dir / "result.json").write_text(json.dumps({"status": "PASS"}), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid result file"):
        smoke_common.aggregate_results(tmp_path / "validation")


def test_smoke_scripts_inventory():
    root = Path(__file__).resolve().parents[1]
    smoke_dir = root / "scripts/smoke"
    expected = [
        "smoke_01_ros_integration.py",
        "smoke_02_mujoco_franka.py",
        "smoke_03_mink_ik.py",
        "smoke_04_ompl.py",
        "smoke_05_foundation_models.py",
        "smoke_06_open3d_rgbd.py",
        "smoke_07_ollama_llm.py",
        "smoke_08_py_trees.py",
        "smoke_09_time_parameterization.py",
    ]
    for filename in expected:
        path = smoke_dir / filename
        assert path.is_file(), f"missing mandatory smoke test script: {filename}"
        assert path.stat().st_mode & 0o111, f"smoke test script not executable: {filename}"
