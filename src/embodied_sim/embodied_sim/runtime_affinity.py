"""Optional CPU placement that ties safety-critical processes to one core.

On multi-core hosts the simulator's physics/publishing threads and the
independent safety monitor are placed on the same logical CPU, while CPU-heavy
rendering threads are kept off that CPU on the remaining cores.  This avoids an
asymmetric host scheduling pause where the simulator is descheduled long enough
to look stale while the monitor keeps running on another virtual CPU.  Hosts
with fewer than eight available logical CPUs are left unchanged.
"""

from __future__ import annotations

import os
from typing import Any

MIN_LOGICAL_CPUS_FOR_PLACEMENT = 8

_dedicated_safety_cpu: int | None = None
_render_cpus: tuple[int, ...] = ()


def configure_safety_core_affinity() -> dict[str, Any]:
    """Place the calling process on one dedicated safety CPU when available.

    Must be called before starting worker threads so physics, state publishing
    and the safety monitor share the same virtual CPU and experience host
    scheduling pauses together.  CPU-heavy rendering threads are moved back to
    the remaining CPUs later.
    """
    global _dedicated_safety_cpu, _render_cpus
    report: dict[str, Any] = {
        "enabled": False,
        "available_cpus": [],
        "safety_cpu": None,
        "render_cpus": [],
        "reason": "",
    }
    disabled = os.environ.get("EMBODIED_DISABLE_SAFETY_CORE_PLACEMENT", "").strip().lower()
    requested = os.environ.get("EMBODIED_SAFETY_CPU", "").strip().lower()
    if disabled in ("1", "true", "yes") or requested in ("disabled", "off", "false", "none"):
        report["reason"] = "disabled by EMBODIED_DISABLE_SAFETY_CORE_PLACEMENT"
        return report
    try:
        cpus = sorted(int(value) for value in os.sched_getaffinity(0))
    except Exception as exc:  # noqa: BLE001
        report["reason"] = f"affinity unavailable: {type(exc).__name__}: {exc}"
        return report
    report["available_cpus"] = list(cpus)
    if len(cpus) < MIN_LOGICAL_CPUS_FOR_PLACEMENT:
        report["reason"] = (
            f"only {len(cpus)} logical CPUs; need >= {MIN_LOGICAL_CPUS_FOR_PLACEMENT}"
        )
        return report
    safety_cpu = cpus[0]
    if requested not in ("", "auto"):
        try:
            candidate = int(requested)
        except ValueError:
            candidate = -1
        if candidate not in cpus:
            report["reason"] = f"EMBODIED_SAFETY_CPU={requested!r} is not an allowed CPU"
            return report
        safety_cpu = candidate
    render_cpus = tuple(cpu for cpu in cpus if cpu != safety_cpu)
    try:
        os.sched_setaffinity(0, {safety_cpu})
    except Exception as exc:  # noqa: BLE001
        report["reason"] = f"set affinity failed: {type(exc).__name__}: {exc}"
        return report
    _dedicated_safety_cpu = safety_cpu
    _render_cpus = render_cpus
    report.update(
        {
            "enabled": True,
            "safety_cpu": safety_cpu,
            "render_cpus": list(render_cpus),
            "reason": "dedicated safety CPU configured",
        }
    )
    return report


def configure_render_thread_affinity() -> dict[str, Any]:
    """Move the calling rendering thread (and its GL/llvmpipe threads) off the safety CPU."""
    report: dict[str, Any] = {"enabled": False, "cpus": []}
    if not _render_cpus:
        return report
    try:
        os.sched_setaffinity(0, set(_render_cpus))
    except Exception as exc:  # noqa: BLE001
        report["error"] = f"{type(exc).__name__}: {exc}"
        return report
    report.update({"enabled": True, "cpus": list(_render_cpus)})
    return report


def configured_safety_cpu() -> int | None:
    return _dedicated_safety_cpu


def render_process_cpus() -> list[int]:
    """Return CPU list for the isolated renderer process.

    When dedicated safety-core placement is active this explicitly excludes
    the reserved safety CPU.  On smaller hosts (placement disabled) or in
    standalone tests, fall back to the allowed process affinity.
    """

    if _render_cpus:
        return list(_render_cpus)
    try:
        return sorted(int(cpu) for cpu in os.sched_getaffinity(0))
    except Exception:  # noqa: BLE001
        return []
