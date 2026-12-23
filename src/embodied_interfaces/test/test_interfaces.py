from embodied_interfaces.action import ExecuteInstruction, ExecuteSkill, PlanTask
from embodied_interfaces.msg import SafetyStatus, SceneGraph, TaskStatus
from embodied_interfaces.srv import (
    GetBehaviorTreeSnapshot,
    GetGroundTruth,
    GetSkillState,
    InjectSimFault,
    SolveIK,
)


def test_messages_constructible():
    assert SafetyStatus().state == ""
    assert TaskStatus().state == ""
    assert SceneGraph().scene_id == ""


def test_services_constructible():
    request = SolveIK.Request()
    request.frame_id = "world"
    assert request.frame_id == "world"
    assert GetGroundTruth.Response().success is False
    assert GetBehaviorTreeSnapshot.Response().available is False
    assert GetSkillState.Response().available is False
    assert InjectSimFault.Response().success is False


def test_actions_constructible():
    goal = ExecuteSkill.Goal()
    goal.skill_name = "reach"
    assert goal.skill_name == "reach"
    assert PlanTask.Goal().mode == ""
    assert ExecuteInstruction.Result().success is False
