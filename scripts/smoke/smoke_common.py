"""Shared result schema and reporting helpers for Task 1 dependency smoke tests."""

from __future__ import annotations

import json
import math
import resource
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

STATUSES = ("PASS", "FAIL", "BLOCKED", "NOT RUN")
REQUIRED_FIELDS = (
    "smoke_test",
    "dependency",
    "dependency_version",
    "command",
    "device_backend",
    "expected_behavior",
    "observed_behavior",
    "runtime_sec",
    "memory",
    "status",
    "errors",
    "evidence",
)


def utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def peak_rss_mib() -> float:
    """Return the process peak resident set size in MiB (Linux ru_maxrss is KiB)."""
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def validate_result(result: dict[str, Any]) -> list[str]:
    """Return a list of schema errors for a smoke-test result mapping."""
    errors: list[str] = []
    if not isinstance(result, dict):
        return ["result must be a dictionary"]
    for field in REQUIRED_FIELDS:
        if field not in result:
            errors.append(f"missing required field: {field}")
    if result.get("status") not in STATUSES:
        errors.append(f"invalid status: {result.get('status')!r}; expected one of {STATUSES}")
    for field in (
        "smoke_test",
        "dependency",
        "expected_behavior",
        "observed_behavior",
        "device_backend",
    ):
        if field in result and (not isinstance(result[field], str) or not result[field].strip()):
            errors.append(f"{field} must be a non-empty string")
    if "command" in result and not isinstance(result["command"], (str, list)):
        errors.append("command must be a string or list of strings")
    if "dependency_version" in result and not isinstance(
        result["dependency_version"], (str, type(None))
    ):
        errors.append("dependency_version must be a string or null")
    if "runtime_sec" in result:
        runtime = result["runtime_sec"]
        if runtime is not None:
            if not isinstance(runtime, (int, float)) or isinstance(runtime, bool):
                errors.append("runtime_sec must be a number or null")
            elif not math.isfinite(runtime) or runtime < 0:
                errors.append("runtime_sec must be finite and non-negative")
    if "memory" in result and not isinstance(result["memory"], dict):
        errors.append("memory must be a dictionary")
    for field in ("errors", "evidence"):
        if field in result and not isinstance(result[field], list):
            errors.append(f"{field} must be a list")
    if "tested_at_utc" in result and not isinstance(result["tested_at_utc"], str):
        errors.append("tested_at_utc must be a string")
    return errors


def write_result(path: Path | str, result: dict[str, Any]) -> Path:
    """Validate and write a smoke-test result JSON file."""
    payload = dict(result)
    payload.setdefault("tested_at_utc", utc_now_iso())
    errors = validate_result(payload)
    if errors:
        raise ValueError("invalid smoke-test result: " + "; ".join(errors))
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output


def aggregate_results(task_dir: Path | str) -> dict[str, Any]:
    """Load all ``*/result.json`` artifacts beneath ``task_dir`` and summarize them."""
    root = Path(task_dir)
    results: list[dict[str, Any]] = []
    for result_path in sorted(root.glob("*/result.json")):
        data = json.loads(result_path.read_text(encoding="utf-8"))
        errors = validate_result(data)
        if errors:
            raise ValueError(f"invalid result file {result_path}: {'; '.join(errors)}")
        results.append(
            {
                "smoke_test": data["smoke_test"],
                "dependency": data["dependency"],
                "dependency_version": data["dependency_version"],
                "status": data["status"],
                "runtime_sec": data["runtime_sec"],
                "device_backend": data["device_backend"],
                "evidence": data["evidence"],
                "result_path": str(result_path.relative_to(root)),
            }
        )
    counts: dict[str, int] = {status: 0 for status in STATUSES}
    for item in results:
        counts[item["status"]] += 1
    return {"total": len(results), "counts": counts, "results": results}


def markdown_table(summary: dict[str, Any]) -> str:
    """Render an aggregate summary as a compact Markdown table."""
    lines = [
        "| Smoke test | Dependency | Device/backend | Status | Runtime (s) | Evidence |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for item in summary.get("results", []):
        evidence = ", ".join(str(e) for e in item.get("evidence", [])) or "-"
        runtime = item.get("runtime_sec")
        runtime_text = "NOT MEASURED" if runtime is None else f"{runtime:.3f}"
        lines.append(
            f"| {item.get('smoke_test')} | {item.get('dependency')} {item.get('dependency_version') or ''} "
            f"| {item.get('device_backend')} | {item.get('status')} | {runtime_text} | {evidence} |"
        )
    return "\n".join(lines) + "\n"
