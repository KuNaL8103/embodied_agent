"""Unit tests for optional safety-core CPU placement."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import embodied_sim.runtime_affinity as affinity

pytestmark = pytest.mark.unit


def _reset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(affinity, "_dedicated_safety_cpu", None)
    monkeypatch.setattr(affinity, "_render_cpus", ())


def test_placement_selects_lowest_cpu_and_renders_on_remaining_cpus(monkeypatch):
    _reset(monkeypatch)
    calls: list[set[int]] = []
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3, 4, 5, 6, 7})
    monkeypatch.setattr(os, "sched_setaffinity", lambda _pid, cpus: calls.append(set(cpus)))
    report = affinity.configure_safety_core_affinity()
    assert report["enabled"] is True
    assert report["safety_cpu"] == 0
    assert report["render_cpus"] == [1, 2, 3, 4, 5, 6, 7]
    assert calls == [{0}]
    render_report = affinity.configure_render_thread_affinity()
    assert render_report == {"enabled": True, "cpus": [1, 2, 3, 4, 5, 6, 7]}
    assert calls[-1] == {1, 2, 3, 4, 5, 6, 7}
    assert affinity.configured_safety_cpu() == 0


def test_placement_supports_explicit_safety_cpu_and_rejects_unavailable(monkeypatch):
    _reset(monkeypatch)
    calls: list[set[int]] = []
    monkeypatch.setenv("EMBODIED_SAFETY_CPU", "5")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3, 4, 5, 6, 7})
    monkeypatch.setattr(os, "sched_setaffinity", lambda _pid, cpus: calls.append(set(cpus)))
    report = affinity.configure_safety_core_affinity()
    assert report["enabled"] is True
    assert report["safety_cpu"] == 5
    assert report["render_cpus"] == [0, 1, 2, 3, 4, 6, 7]
    assert calls == [{5}]
    _reset(monkeypatch)
    calls.clear()
    monkeypatch.setenv("EMBODIED_SAFETY_CPU", "99")
    report = affinity.configure_safety_core_affinity()
    assert report["enabled"] is False
    assert "not an allowed CPU" in report["reason"]
    assert calls == []


def test_placement_disabled_on_small_hosts_and_never_changes_affinity(monkeypatch):
    _reset(monkeypatch)
    history: list[set[int]] = []

    class _FakeOS:
        environ = os.environ
        sched_getaffinity = staticmethod(lambda _pid: {0, 1, 2, 3})
        sched_setaffinity = staticmethod(lambda _pid, cpus: history.append(set(cpus)))

    monkeypatch.setattr(affinity, "os", _FakeOS)
    report = affinity.configure_safety_core_affinity()
    assert report["enabled"] is False
    assert report["safety_cpu"] is None
    assert report["render_cpus"] == []
    assert history == []
    assert affinity.configure_render_thread_affinity()["enabled"] is False


def test_new_sim_node_modules_are_packaged():
    root = Path(__file__).resolve().parents[1]
    assert (root / "src/embodied_sim/embodied_sim/runtime_affinity.py").is_file()
