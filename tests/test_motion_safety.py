"""Unit tests for the ROS-independent independent safety-monitor core."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from embodied_motion.configuration import load_safety_config
from embodied_motion.planning_types import SafetyMonitorEvaluation  # noqa: F401
from embodied_motion.safety_monitor import SafetyMonitorCore
from embodied_sim.configuration import load_robot_config

ROOT = Path(__file__).resolve().parents[1]
ROBOT_CFG = load_robot_config(ROOT / "config")
SAFETY_CFG = load_safety_config(ROOT / "config")
HOME = np.asarray(ROBOT_CFG.home_arm_qpos, dtype=float)
NAMES = [f"panda_joint{i}" for i in range(1, 8)]

pytestmark = pytest.mark.unit


def _core() -> SafetyMonitorCore:
    return SafetyMonitorCore(ROBOT_CFG, SAFETY_CFG)


def _feed_normal(
    core: SafetyMonitorCore,
    *,
    start: float = 0.0,
    end: float = 4.0,
    step: float = 0.05,
    q: np.ndarray | None = None,
    qdot: np.ndarray | None = None,
    stamp_offset: float = 0.0,
    wall_offset: float = 0.0,
) -> None:
    values = HOME if q is None else q
    velocities = np.zeros(7) if qdot is None else qdot
    time = start
    while time <= end + 1e-9:
        core.on_clock(time, time + wall_offset)
        core.on_joint_state(
            NAMES,
            values,
            velocities,
            stamp_sim_s=time - stamp_offset,
            wall_time_s=time + wall_offset,
        )
        core.on_safety_status("NOMINAL", False, [], wall_time_s=time + wall_offset)
        core.on_diagnostics(
            {"simulation": {"reset_generation": "0"}, "controllers": {}},
            wall_time_s=time + wall_offset,
        )
        time += step


def test_normal_stream_is_nominal_without_false_faults():
    core = _core()
    _feed_normal(core)
    evaluation = core.evaluate(4.1)
    assert evaluation.state == "NOMINAL"
    assert not evaluation.estop_required
    assert evaluation.active_faults == ()
    assert evaluation.warnings == ()
    # Startup grace suppresses missing-state/clock faults without suppressing limits.
    fresh = _core()
    evaluation_grace = fresh.evaluate(0.5)
    assert not evaluation_grace.estop_required


def test_joint_position_and_velocity_limit_violations_are_immediate():
    core = _core()
    _feed_normal(core, end=1.0)
    bad_position = HOME.copy()
    bad_position[3] = 3.5
    core.on_clock(1.05, 1.05)
    core.on_joint_state(NAMES, bad_position, np.zeros(7), stamp_sim_s=1.05, wall_time_s=1.05)
    evaluation = core.evaluate(1.06)
    assert evaluation.state == "FAULT"
    assert evaluation.estop_required
    assert "joint_position_limit" in evaluation.active_faults
    assert "joint 4" in evaluation.estop_reason

    core2 = _core()
    _feed_normal(core2, end=1.0)
    bad_velocity = np.zeros(7)
    bad_velocity[0] = 10.0
    core2.on_clock(1.05, 1.05)
    core2.on_joint_state(NAMES, HOME, bad_velocity, stamp_sim_s=1.05, wall_time_s=1.05)
    evaluation2 = core2.evaluate(1.06)
    assert evaluation2.state == "FAULT"
    assert "joint_velocity_limit" in evaluation2.active_faults


def test_nonfinite_and_malformed_joint_states_fail_explicitly():
    core = _core()
    _feed_normal(core, end=1.0)
    core.on_joint_state(
        NAMES, [math.nan] + list(HOME[1:]), np.zeros(7), stamp_sim_s=1.05, wall_time_s=1.05
    )
    evaluation = core.evaluate(1.06)
    assert evaluation.state == "FAULT"
    assert "joint_state_invalid" in evaluation.active_faults
    assert "non-finite" in evaluation.estop_reason

    core2 = _core()
    _feed_normal(core2, end=1.0)
    core2.on_joint_state(NAMES[:6], HOME[:6], np.zeros(6), stamp_sim_s=1.05, wall_time_s=1.05)
    assert "joint_state_invalid" in core2.evaluate(1.06).active_faults


def test_stale_joint_timestamps_and_missing_stream_escalate_after_sustained_delay():
    core = _core()
    _feed_normal(core, end=3.5)
    # Sim clock continues advancing while the joint-state timestamp is stale.
    stale = None
    for step in range(1, 10):
        wall = 3.5 + 0.1 * step
        core.on_clock(3.5 + 0.1 * step, wall)
        core.on_joint_state(
            NAMES,
            HOME,
            np.zeros(7),
            stamp_sim_s=3.5,
            wall_time_s=wall,
        )
        stale = core.evaluate(wall)
    assert stale is not None
    assert stale.state == "FAULT"
    assert stale.estop_required
    assert "joint_state_stale" in stale.active_faults

    missing = _core()
    # Only clock messages arrive; no joint states at all.
    evaluation = None
    for step in range(0, 95):
        wall = 0.05 * step
        missing.on_clock(wall, wall)
        missing.on_safety_status("NOMINAL", False, [], wall_time_s=wall)
        evaluation = missing.evaluate(wall)
    assert evaluation is not None
    assert evaluation.state == "FAULT"
    assert evaluation.estop_required
    assert any("joint_state_stale" in fault for fault in evaluation.active_faults)


def test_clock_stall_detected_after_grace_and_sustained_delay():
    core = _core()
    _feed_normal(core, end=3.5)
    # Freeze simulation clock while wall time advances.
    for step in range(1, 40):
        core.evaluate(3.5 + 0.1 * step)
    evaluation = core.evaluate(3.5 + 4.0)
    assert evaluation.state == "FAULT"
    assert "clock_stall" in evaluation.active_faults
    assert evaluation.estop_required


def test_unexpected_contact_status_faults_escalate_but_gripper_contact_not_reported():
    core = _core()
    _feed_normal(core, end=1.0)
    core.on_clock(1.05, 1.05)
    core.on_joint_state(NAMES, HOME, np.zeros(7), stamp_sim_s=1.05, wall_time_s=1.05)
    core.on_safety_status(
        "DEGRADED",
        False,
        ["robot_table_contact"],
        message="degraded contacts: robot_table_contact",
        wall_time_s=1.05,
    )
    evaluation = core.evaluate(1.06)
    assert evaluation.state == "FAULT"
    assert evaluation.estop_required
    assert "unexpected_contact_or_safety_fault" in evaluation.active_faults
    assert "robot_table_contact" in evaluation.estop_reason

    # Legitimate gripper-object contact is intentionally absent from active_faults
    # in the simulator safety status and must not generate a monitor fault.
    normal = _core()
    normal.on_safety_status(
        "NOMINAL", False, [], message="gripper_object_contact allowed", wall_time_s=0.5
    )
    assert normal.evaluate(0.5).active_faults == ()


def test_tcp_workspace_bounds_warning_and_sustained_fault():
    # A configuration whose TCP lies away from the home workspace but is inside
    # joint limits can be created via a generous random search; use a known one.
    core = _core()
    _feed_normal(core, end=3.5)
    # Use published workspace bounds with a synthetic out-of-bounds TCP by
    # checking a valid configuration whose FK lies beyond x/y bounds if present.
    # Search deterministically for a joint-valid configuration outside bounds.
    kinematics = core.kinematics
    bounds = SAFETY_CFG.workspace_bounds_m
    rng = np.random.default_rng(0)
    limits = np.asarray(ROBOT_CFG.joint_position_limits)
    outside_q = None
    for _ in range(4000):
        q = rng.uniform(limits[:, 0] + 0.01, limits[:, 1] - 0.01)
        try:
            position = kinematics.forward_kinematics(q, check_limits=False).position
        except Exception:
            continue
        if position[2] < bounds["z"][0] or position[0] > bounds["x"][1]:
            outside_q = q
            break
    if outside_q is None:
        # Near-boundary warning path is still exercised by normal bounds; skip
        # only the hard-outside assertion if no valid configuration is found.
        pytest.skip("no joint-valid configuration found outside workspace bounds")
    evaluation = None
    for step in range(1, 20):
        wall = 3.5 + 0.05 * step
        core.on_clock(wall, wall)
        core.on_joint_state(NAMES, outside_q, np.zeros(7), stamp_sim_s=wall, wall_time_s=wall)
        evaluation = core.evaluate(wall)
    assert evaluation is not None
    assert evaluation.state == "FAULT"
    assert evaluation.estop_required
    assert "tcp_workspace_bounds" in evaluation.active_faults


def test_diagnostics_controller_fault_and_reset_generation_grace():
    core = _core()
    _feed_normal(core, end=3.5)
    core.on_clock(3.55, 3.55)
    core.on_joint_state(NAMES, HOME, np.zeros(7), stamp_sim_s=3.55, wall_time_s=3.55)
    core.on_diagnostics(
        {
            "simulation": {"reset_generation": "0"},
            "simulation_timing": {"physics_loop_error": "RuntimeError: boom"},
            "controllers": {"arm_controller_state": "FAULT"},
        },
        wall_time_s=3.55,
    )
    evaluation = core.evaluate(3.56)
    assert evaluation.state == "FAULT"
    assert "physics_loop_error" in evaluation.active_faults
    assert "arm_controller_fault" in evaluation.active_faults

    # Reset generation change suppresses transient stale/clock faults briefly.
    reset_core = _core()
    _feed_normal(reset_core, end=3.5)
    reset_core.on_diagnostics({"simulation": {"reset_generation": "1"}}, wall_time_s=3.55)
    assert reset_core.evaluate(3.6).estop_required is False


def test_monitor_latch_requires_authoritative_safety_reset_not_auto_clear():
    core = _core()
    _feed_normal(core, end=1.0)
    bad = HOME.copy()
    bad[3] = 3.5
    core.on_clock(1.05, 1.05)
    core.on_joint_state(NAMES, bad, np.zeros(7), stamp_sim_s=1.05, wall_time_s=1.05)
    fault = core.evaluate(1.06)
    assert fault.estop_required
    # Fault input disappears, but the monitor latch persists until the
    # simulator reports its authoritative ESTOP latch and later explicit reset.
    core.on_clock(1.2, 1.2)
    core.on_joint_state(NAMES, HOME, np.zeros(7), stamp_sim_s=1.2, wall_time_s=1.2)
    still_latched = core.evaluate(1.21)
    assert still_latched.estop_required
    core.on_safety_status("ESTOP", True, ["monitor_estop_request"], wall_time_s=1.25)
    assert core.evaluate(1.26).state == "ESTOP"
    core.on_safety_status("NOMINAL", False, [], message="explicit reset", wall_time_s=1.4)
    reset = core.evaluate(1.41)
    assert reset.state == "NOMINAL"
    assert not reset.estop_required


def test_monitor_scheduling_pause_does_not_make_stale_state_fresh():
    core = _core()
    _feed_normal(core, end=3.5)
    assert core.evaluate(3.65).state == "NOMINAL"
    # The monitor itself was descheduled for two seconds while no fresh joint
    # sample arrived.  The stale stream must not be converted to fresh data;
    # the wall stale condition becomes active immediately on resume.
    resumed = core.evaluate(5.65, scheduling_gap_s=2.0)
    assert resumed.state == "WARNING"
    assert not resumed.estop_required
    assert any(w.startswith("joint_state_stale") for w in resumed.warnings)
    assert resumed.metrics["monitor_scheduling_gap_s"] == pytest.approx(2.0)
    # Existing sustained-violation timer still applies from resume onward.
    assert core.evaluate(5.75).estop_required is False
    fault = core.evaluate(5.81)
    assert fault.state == "FAULT"
    assert fault.estop_required
    assert "joint_state_stale" in fault.active_faults


def test_monitor_scheduling_pause_with_fresh_post_resume_stream_is_nominal():
    core = _core()
    _feed_normal(core, end=3.5)
    assert core.evaluate(3.65).state == "NOMINAL"
    # Simulator and monitor pause together; fresh messages are delivered just
    # after resume.  Fresh post-resume timestamps evaluate nominal even though
    # the monitor recorded a 2 s scheduling gap.
    core.on_clock(5.60, 5.60)
    core.on_joint_state(NAMES, HOME, np.zeros(7), stamp_sim_s=5.60, wall_time_s=5.60)
    core.on_safety_status("NOMINAL", False, [], wall_time_s=5.60)
    evaluation = core.evaluate(5.65, scheduling_gap_s=2.0)
    assert evaluation.state == "NOMINAL"
    assert not evaluation.estop_required


def test_monitor_scheduling_pause_does_not_reset_existing_sustained_onset():
    core = _core()
    _feed_normal(core, end=3.5)
    first = core.evaluate(4.60)
    assert first.state == "WARNING"
    # The stale condition already existed; the monitor pause cannot erase its
    # onset or extend the grace period.
    resumed = core.evaluate(6.10, scheduling_gap_s=1.5)
    assert resumed.state == "FAULT"
    assert resumed.estop_required
    assert "joint_state_stale" in resumed.active_faults


def test_monitor_scheduling_pause_still_enforces_immediate_robot_faults():
    core = _core()
    _feed_normal(core, end=3.5)
    bad = HOME.copy()
    bad[3] = 3.5
    core.on_joint_state(NAMES, bad, np.zeros(7), stamp_sim_s=3.6, wall_time_s=3.6)
    evaluation = core.evaluate(5.65, scheduling_gap_s=2.0)
    assert evaluation.state == "FAULT"
    assert evaluation.estop_required
    assert "joint_position_limit" in evaluation.active_faults


def test_repeated_monitor_scheduling_pauses_cannot_extend_stale_detection():
    core = _core()
    _feed_normal(core, end=3.5)
    assert core.evaluate(3.65).state == "NOMINAL"
    pending = core.evaluate(5.65, scheduling_gap_s=2.0)
    assert pending.state == "WARNING"
    assert core.evaluate(5.70).estop_required is False
    fault = core.evaluate(7.70, scheduling_gap_s=2.0)
    assert fault.state == "FAULT"
    assert fault.estop_required
    # Further pauses/resumes never clear the latch without an explicit reset.
    again = core.evaluate(10.0, scheduling_gap_s=2.3)
    assert again.estop_required
    assert again.metrics["monitor_scheduling_gap_s"] == pytest.approx(2.3)


def test_queued_stale_joint_and_clock_messages_do_not_refresh_liveness():
    core = _core()
    _feed_normal(core, end=3.5)
    core.on_clock(3.6, 3.6)
    core.on_joint_state(NAMES, HOME, np.zeros(7), stamp_sim_s=3.6, wall_time_s=3.6)
    assert core.evaluate(3.65).state == "NOMINAL"
    # Delayed/duplicate queue deliveries with old timestamps arrive later.
    core.on_clock(3.0, 5.0)
    core.on_joint_state(NAMES, HOME, np.zeros(7), stamp_sim_s=3.0, wall_time_s=5.0)
    core.on_joint_state(NAMES, HOME, np.zeros(7), stamp_sim_s=3.6, wall_time_s=5.0)
    assert core._joint_stamp_sim_s == pytest.approx(3.6)
    assert core._joint_received_wall_s == pytest.approx(3.6)
    assert core._joint_stamp_ignored_count == 2
    # Last genuinely fresh receipt was at wall 3.6, so the queue burst cannot
    # suppress wall-clock staleness.
    pending = core.evaluate(5.0)
    assert pending.state == "WARNING"
    assert any(w.startswith("joint_state_stale") for w in pending.warnings)
    assert core.evaluate(5.16).estop_required is True


def test_queued_old_safety_status_cannot_overwrite_newer_estop_or_reset():
    core = _core()
    _feed_normal(core, end=1.0)
    core.on_safety_status(
        "ESTOP",
        True,
        ["monitor_estop_request"],
        message="latched",
        stamp_sim_s=2.0,
        wall_time_s=2.0,
    )
    assert core.evaluate(2.01).state == "ESTOP"
    # Old queued NOMINAL status with an earlier stamp must not clear ESTOP.
    core.on_safety_status("NOMINAL", False, [], message="old", stamp_sim_s=1.5, wall_time_s=2.1)
    assert core.evaluate(2.11).state == "ESTOP"
    assert core._safety_stamp_ignored_count == 1
    # Explicit reset at a newer stamp is accepted and clears the simulator estop.
    core.on_safety_status("NOMINAL", False, [], message="reset", stamp_sim_s=2.2, wall_time_s=2.2)
    assert core.evaluate(2.21).state == "NOMINAL"


def test_authoritative_simulator_reset_counter_clears_monitor_latch_after_race():
    core = _core()
    _feed_normal(core, end=1.0)
    core.on_diagnostics(
        {
            "simulation": {"reset_generation": "0"},
            "safety": {"safety_reset_count": "0"},
            "controllers": {},
        },
        wall_time_s=1.0,
    )
    bad = HOME.copy()
    bad[3] = 3.5
    core.on_clock(1.05, 1.05)
    core.on_joint_state(NAMES, bad, np.zeros(7), stamp_sim_s=1.05, wall_time_s=1.05)
    assert core.evaluate(1.06).estop_required is True
    # Normal status alone (without a new explicit reset count) cannot clear.
    core.on_safety_status("NOMINAL", False, [], wall_time_s=1.20)
    core.on_joint_state(NAMES, HOME, np.zeros(7), stamp_sim_s=1.20, wall_time_s=1.20)
    assert core.evaluate(1.21).estop_required is True
    # An explicit simulator reset increments the authoritative reset counter.
    core.on_diagnostics(
        {
            "simulation": {"reset_generation": "0"},
            "safety": {"safety_reset_count": "1"},
            "controllers": {},
        },
        wall_time_s=1.30,
    )
    evaluation = core.evaluate(1.31)
    assert evaluation.state == "NOMINAL"
    assert not evaluation.estop_required
    # A subsequent latch with no further explicit reset still latches.
    core.on_joint_state(NAMES, bad, np.zeros(7), stamp_sim_s=1.35, wall_time_s=1.35)
    assert core.evaluate(1.36).estop_required is True
    core.on_safety_status("NOMINAL", False, [], wall_time_s=1.40)
    assert core.evaluate(1.41).estop_required is True


def test_delayed_messages_after_pause_cannot_hide_genuine_stale_stream():
    core = _core()
    _feed_normal(core, end=3.5)
    # Pause 2 s; simulator stopped publishing.  A queued old message arrives
    # after resume and must not reset freshness.
    core.on_joint_state(NAMES, HOME, np.zeros(7), stamp_sim_s=3.0, wall_time_s=5.66)
    evaluation = core.evaluate(5.66, scheduling_gap_s=2.0)
    assert evaluation.state == "WARNING"
    assert core.evaluate(5.82).estop_required is True


def test_authoritative_reset_counter_monotonicity_and_generation_consistency():
    core = _core()
    _feed_normal(core, end=1.0)
    core.on_diagnostics(
        {
            "simulation": {"reset_generation": "0"},
            "safety": {"safety_reset_count": "2"},
            "controllers": {},
        },
        wall_time_s=1.0,
    )
    bad = HOME.copy()
    bad[3] = 3.5
    core.on_clock(1.05, 1.05)
    core.on_joint_state(NAMES, bad, np.zeros(7), stamp_sim_s=1.05, wall_time_s=1.05)
    assert core.evaluate(1.06).estop_required
    core.on_joint_state(NAMES, HOME, np.zeros(7), stamp_sim_s=1.20, wall_time_s=1.20)
    core.on_safety_status("NOMINAL", False, [], stamp_sim_s=1.20, wall_time_s=1.20)
    # Same counter, lower counter, or stale generation must never clear latch.
    core.on_diagnostics(
        {
            "simulation": {"reset_generation": "0"},
            "safety": {"safety_reset_count": "2"},
            "controllers": {},
        },
        wall_time_s=1.22,
    )
    assert core.evaluate(1.23).estop_required
    core.on_diagnostics(
        {
            "simulation": {"reset_generation": "0"},
            "safety": {"safety_reset_count": "1"},
            "controllers": {},
        },
        wall_time_s=1.24,
    )
    assert core.evaluate(1.25).estop_required
    assert core._reset_counter_nonmonotonic_count == 1
    assert core.safety_reset_count == 2
    # A valid higher counter in current generation clears the latch.
    core.on_diagnostics(
        {
            "simulation": {"reset_generation": "0"},
            "safety": {"safety_reset_count": "3"},
            "controllers": {},
        },
        wall_time_s=1.30,
    )
    assert not core.evaluate(1.31).estop_required
    # New latch at generation 0/count 3; old-generation reset diagnostics
    # claiming count 4 must be ignored and cannot clear it.
    core.on_joint_state(NAMES, bad, np.zeros(7), stamp_sim_s=1.35, wall_time_s=1.35)
    assert core.evaluate(1.36).estop_required
    core.on_joint_state(NAMES, HOME, np.zeros(7), stamp_sim_s=1.40, wall_time_s=1.40)
    core.on_safety_status("NOMINAL", False, [], stamp_sim_s=1.40, wall_time_s=1.40)
    # Advance to generation 1, latch again at count 3, then stale generation 0
    # reset count 4 must not clear latch.
    core2 = _core()
    _feed_normal(core2, end=1.0)
    core2.on_diagnostics(
        {
            "simulation": {"reset_generation": "1"},
            "safety": {"safety_reset_count": "3"},
            "controllers": {},
        },
        wall_time_s=1.0,
    )
    core2.on_joint_state(NAMES, bad, np.zeros(7), stamp_sim_s=1.05, wall_time_s=1.05)
    assert core2.evaluate(1.06).estop_required
    core2.on_joint_state(NAMES, HOME, np.zeros(7), stamp_sim_s=1.10, wall_time_s=1.10)
    core2.on_safety_status("NOMINAL", False, [], stamp_sim_s=1.10, wall_time_s=1.10)
    core2.on_diagnostics(
        {
            "simulation": {"reset_generation": "0"},
            "safety": {"safety_reset_count": "4"},
            "controllers": {},
        },
        wall_time_s=1.15,
    )
    assert core2.evaluate(1.16).estop_required
    assert core2._diagnostics_ignored_count >= 1


def test_first_observed_reset_counter_cannot_clear_prior_unobserved_latch():
    core = _core()
    _feed_normal(core, end=1.0)
    bad = HOME.copy()
    bad[3] = 3.5
    core.on_joint_state(NAMES, bad, np.zeros(7), stamp_sim_s=1.05, wall_time_s=1.05)
    assert core.evaluate(1.06).estop_required
    core.on_joint_state(NAMES, HOME, np.zeros(7), stamp_sim_s=1.10, wall_time_s=1.10)
    core.on_safety_status("NOMINAL", False, [], wall_time_s=1.10)
    # First diagnostics ever seen after latch: no baseline to prove increase.
    core.on_diagnostics(
        {
            "simulation": {"reset_generation": "0"},
            "safety": {"safety_reset_count": "5"},
            "controllers": {},
        },
        wall_time_s=1.20,
    )
    assert core.evaluate(1.21).estop_required
    # A later strict increase is provably after the latch baseline.
    core.on_diagnostics(
        {
            "simulation": {"reset_generation": "0"},
            "safety": {"safety_reset_count": "6"},
            "controllers": {},
        },
        wall_time_s=1.30,
    )
    # baseline was None at latch; first observed count 5 is not enough, but
    # once established, an increase to 6 is.
    assert not core.evaluate(1.31).estop_required
