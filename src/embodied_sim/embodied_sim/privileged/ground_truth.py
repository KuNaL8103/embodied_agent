"""Isolated privileged ground-truth provider for evaluation (decision D7).

Only the independent evaluator and isolated physics-validation fixtures may use
this module. Autonomous packages are statically forbidden from importing
``embodied_sim.privileged`` and ordinary simulation interfaces never expose the
privileged object state provided here.
"""

from __future__ import annotations

from typing import Any

from ..sim_world import SimWorld


class GroundTruthProvider:
    """Thin privileged view over a live SimWorld instance."""

    def __init__(self, world: SimWorld) -> None:
        self._world = world

    def get_ground_truth(self, object_ids: list[str] | None = None) -> dict[str, Any]:
        return self._world.ground_truth_snapshot(object_ids)

    def object_pose(self, object_id: str) -> tuple[list[float], list[float]] | None:
        snapshot = self._world.ground_truth_snapshot([object_id])
        objects = snapshot["objects"]
        if not objects:
            return None
        pose = objects[0]["pose"]
        return pose["position_m"], pose["orientation_xyzw"]

    def object_state(self, object_id: str) -> dict[str, Any] | None:
        snapshot = self._world.ground_truth_snapshot([object_id])
        objects = snapshot["objects"]
        return objects[0] if objects else None
