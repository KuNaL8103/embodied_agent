"""Runtime ROS 2 checks for the privileged evaluation boundary (eval_mode gating)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from diagnostic_msgs.msg import DiagnosticArray
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from tf2_msgs.msg import TFMessage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "src/embodied_eval"))
from sim_ros_test_utils import SimNodeHarness  # noqa: E402

from embodied_eval.client import GroundTruthClient  # noqa: E402

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def eval_harness():
    instance = SimNodeHarness(
        scenario="basic_pick_place",
        seed=1001,
        eval_mode=True,
        camera_rate=0.0,
        rtf=1.0,
        log_name="sim_node_eval_mode",
    )
    instance.start()
    yield instance
    instance.stop()
    log = instance.log_text()
    assert "Traceback" not in log
    assert "process has died" not in log


def test_privileged_service_exists_only_in_eval_mode_and_evaluator_client_works(eval_harness):
    harness = eval_harness
    node = harness.node
    service_names = {name for name, _ in node.get_service_names_and_types()}
    assert "/sim_eval/get_ground_truth" in service_names
    client = GroundTruthClient(node, "/sim_eval/get_ground_truth")
    assert client.available(timeout_s=3.0)
    result = client.call(timeout_s=5.0)
    assert result.success is True
    assert len(result.object_ids) == len(result.labels) == len(result.poses) == 3
    assert len(result.categories) == len(result.colors) == len(result.metadata) == len(result.poses)
    assert "cube_0" in result.object_ids and "cylinder_0" in result.object_ids
    assert any("cube" in label for label in result.labels)
    by_id = {object_id: index for index, object_id in enumerate(result.object_ids)}
    cube_index = by_id["cube_0"]
    container_index = by_id["container_0"]
    assert result.categories[cube_index] == "cube"
    assert result.colors[cube_index] == "red"
    assert result.categories[container_index] == "container"
    assert result.colors[container_index] == "blue"
    cube_metadata = result.metadata[cube_index]
    container_metadata = result.metadata[container_index]
    assert cube_metadata["static"] is False
    assert cube_metadata["geometry"]["kind"] == "box"
    assert len(cube_metadata["geometry"]["size"]) == 3
    assert container_metadata["static"] is False
    assert container_metadata["geometry"]["kind"] == "open_box"
    assert {"linear_m_s", "angular_rad_s"} <= set(cube_metadata["velocity"])
    regions = {region["name"]: region for region in result.target_regions}
    assert "goal_region" in regions
    assert regions["goal_region"]["color_name"] == "green"
    assert len(regions["goal_region"]["center_m"]) == 3
    assert len(regions["goal_region"]["size_m"]) == 2
    snapshot = result.to_evaluation_snapshot()
    assert snapshot["objects"][cube_index]["category"] == "cube"
    assert snapshot["objects"][cube_index]["color"] == "red"
    assert snapshot["objects"][cube_index]["geometry"]["kind"] == "box"
    assert snapshot["target_regions"][0]["name"] == "goal_region"
    for pose in result.poses:
        position = pose["position_m"]
        orientation = pose["orientation_xyzw"]
        assert all(np.isfinite(position))
        assert abs(float(np.linalg.norm(orientation)) - 1.0) < 1e-6
        assert 0.2 < position[2] < 0.5
    subset = client.call(["cube_0"], timeout_s=5.0)
    assert subset.success is True and subset.object_ids == ["cube_0"]
    unknown = client.call(["does_not_exist"], timeout_s=5.0)
    assert unknown.success is False
    assert "unknown object ids" in unknown.message
    client.destroy()


def test_eval_mode_is_fixed_at_startup_and_reset_scenario_enforces_match(eval_harness):
    harness = eval_harness
    response = harness.reset_scenario("basic_pick_place", 1005, enable_eval_mode=False)
    assert response.success is False
    assert "fixed at node startup" in response.message
    response = harness.reset_scenario("basic_pick_place", 1005, enable_eval_mode=True)
    assert response.success is True
    assert "generation" in response.message
    # Ordinary interfaces must not expose privileged object poses or identities.
    from embodied_interfaces.msg import SafetyStatus

    messages = {
        "joint": [],
        "tf": [],
        "diag": [],
        "safety": [],
    }
    qos_sensor = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
    qos_latched = QoSProfile(
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )
    node = harness.node
    subs = [
        node.create_subscription(JointState, "/joint_states", messages["joint"].append, qos_sensor),
        node.create_subscription(TFMessage, "/tf", messages["tf"].append, 100),
        node.create_subscription(DiagnosticArray, "/diagnostics", messages["diag"].append, 10),
        node.create_subscription(
            SafetyStatus, "/safety/status", messages["safety"].append, qos_latched
        ),
    ]
    harness.wait_until(
        lambda: all(messages[key] for key in ("joint", "tf", "diag", "safety")),
        8.0,
        "ordinary telemetry topics after reset",
    )
    for sub in subs:
        node.destroy_subscription(sub)
    for key in ("joint", "tf", "diag", "safety"):
        assert messages[key]
    serialized = "\n".join(
        [
            str(messages["joint"][-1]),
            str(messages["tf"][-1]),
            str(messages["diag"][-1]),
            str(messages["safety"][-1]),
        ]
    )
    for forbidden in (
        "cube_0",
        "cylinder_0",
        "container_0",
        "red cube",
        "blue cylinder",
        "blue container",
        "ground_truth",
    ):
        assert forbidden not in serialized
    frames = {t.child_frame_id for msg in messages["tf"] for t in msg.transforms}
    frames |= {"world"}  # root
    assert frames.isdisjoint({"cube_0", "cylinder_0", "container_0"})
    # Static + dynamic TF frame list is limited to robot/table/camera frames.
    assert frames <= {
        "world",
        "table",
        "panda_link0",
        "panda_link1",
        "panda_link2",
        "panda_link3",
        "panda_link4",
        "panda_link5",
        "panda_link6",
        "panda_link7",
        "panda_hand",
        "panda_hand_tcp",
        "panda_leftfinger",
        "panda_rightfinger",
        "camera_link",
        "camera_color_optical_frame",
    }
    # Ground truth differs between seeds, while ordinary telemetry has no poses.
    client = GroundTruthClient(node, "/sim_eval/get_ground_truth")
    result_a = client.call(timeout_s=5.0)
    harness.reset_scenario("basic_pick_place", 1006, enable_eval_mode=True)
    result_b = client.call(timeout_s=5.0)
    assert result_a.success and result_b.success
    assert result_a.poses != result_b.poses
    client.destroy()
