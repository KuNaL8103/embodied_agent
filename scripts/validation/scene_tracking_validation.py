#!/usr/bin/env python3
"""Deterministic adversarial tracking fixtures and metrics for SceneTracker.

These are synthetic unit-style fixtures reported separately from the genuine
recorded/live observation tracking sequence.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for relative in ("src/embodied_scene",):
    path = str(REPO_ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)

ARTIFACTS = REPO_ROOT / "artifacts/scene_understanding/tracking"


def _json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    from embodied_scene.configuration import load_scene_config
    from embodied_scene.tracking import SceneTracker, TrackObservation

    config = load_scene_config(REPO_ROOT / "config")

    def observation(
        center: tuple[float, float, float],
        *,
        label: str = "cube",
        size: tuple[float, float, float] = (0.05, 0.05, 0.05),
        color: str = "red",
        partial: bool = False,
        uncertainty: float = 0.01,
        unknown: bool = False,
    ) -> TrackObservation:
        return TrackObservation(
            label=label,
            center_xyz=center,
            size_xyz=size,
            color=color,
            color_confidence=0.9,
            color_unknown=False,
            aliases=(label,),
            is_unknown_obstacle=unknown,
            geometry_valid=True,
            geometry_quality=0.9,
            semantic_confidence=0.8 if not unknown else 0.0,
            identity_confidence=0.5,
            position_uncertainty_m=(uncertainty, uncertainty, uncertainty),
            dimension_uncertainty_m=(uncertainty, uncertainty, uncertainty),
            position_uncertainty_scalar_m=uncertainty,
            dimension_uncertainty_scalar_m=uncertainty,
            footprint_center_xy=(center[0], center[1]),
            footprint_yaw_rad=0.0,
            footprint_length_m=size[0],
            footprint_width_m=size[1],
            yaw_rad=0.0,
            yaw_observable=True,
            yaw_period_rad=3.141592653589793,
            orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
            partial_observation=partial,
            flags=(),
            payload={},
        )

    results: dict[str, Any] = {}
    rng = np.random.default_rng(1234)

    # 1. Stationary sequence with small measurement jitter.
    tracker = SceneTracker(config.tracking)
    ids: list[str] = []
    track_counts: list[int] = []
    for frame in range(10):
        jitter = rng.normal(0.0, 0.0015, size=3)
        result = tracker.update(
            [observation((0.5 + jitter[0], 0.0 + jitter[1], 0.285 + jitter[2]))],
            timestamp_s=float(frame),
            reset_generation=0,
        )
        ids.append(result.tracks[0].persistent_id)
        track_counts.append(len(result.tracks))
    results["stationary_sequence"] = {
        "frames": 10,
        "unique_track_ids": len(set(ids)),
        "persistent_id_stability": 1.0 if len(set(ids)) == 1 else 0.0,
        "duplicate_track_created": bool(max(track_counts) > 1),
        "final_tracking_state": result.tracks[0].tracking_state,
    }

    # 2. Steady translation sequence.
    tracker = SceneTracker(config.tracking)
    ids = []
    velocities: list[float] = []
    movement_confirmed = 0
    for frame in range(8):
        center = (0.45 + 0.03 * frame, 0.0, 0.285)
        result = tracker.update(
            [observation(center)],
            timestamp_s=float(frame),
            reset_generation=0,
        )
        track = result.tracks[0]
        ids.append(track.persistent_id)
        speeds = float(np.linalg.norm(track.velocity_m_s))
        velocities.append(speeds)
        if speeds > 0.005:
            movement_confirmed += 1
    results["moving_sequence"] = {
        "frames": 8,
        "unique_track_ids": len(set(ids)),
        "persistent_id_stability": 1.0 if len(set(ids)) == 1 else 0.0,
        "id_switch_count": 0 if len(set(ids)) == 1 else 1,
        "frames_with_confirmed_velocity": movement_confirmed,
        "mean_velocity_m_s": float(np.mean(velocities)),
        "object_moved": bool(velocities[-1] > 0.001),
    }

    # 3. Occlusion and reappearance.
    tracker = SceneTracker(config.tracking)
    object_a = observation((0.45, -0.10, 0.285))
    object_b = observation((0.45, 0.10, 0.285))
    first = tracker.update([object_a, object_b], timestamp_s=0.0, reset_generation=0)
    id_a = next(t.persistent_id for t in first.tracks if t.observation.center_xyz[1] < 0.0)
    id_b = next(t.persistent_id for t in first.tracks if t.observation.center_xyz[1] > 0.0)
    second = tracker.update([object_b], timestamp_s=1.0, reset_generation=0)
    hidden_uncertainty_1 = next(
        t.position_uncertainty_scalar_m for t in second.tracks if t.persistent_id == id_a
    )
    hidden_state = next(t for t in second.tracks if t.persistent_id == id_a).tracking_state
    third = tracker.update([object_a, object_b], timestamp_s=2.0, reset_generation=0)
    reappeared = next(t for t in third.tracks if t.persistent_id == id_a)
    results["occlusion_reappearance"] = {
        "object_a_id": id_a,
        "object_b_id": id_b,
        "hidden_state_after_1s": hidden_state,
        "uncertainty_growth_during_occlusion": bool(hidden_uncertainty_1 > 0.01),
        "id_preserved_after_reappearance": bool(reappeared.persistent_id == id_a),
        "reappearance_count": int(reappeared.reappearance_count),
        "visibility_after_reappearance": reappeared.visibility_state,
    }

    # 4. Multiple similar objects with deterministic shuffled observations.
    tracker = SceneTracker(config.tracking)
    initial_ids: dict[float, str] = {}
    id_switches = 0
    duplicates = 0
    for frame in range(6):
        obs_a = observation((0.45, 0.0, 0.285), color="red")
        obs_b = observation((0.45, 0.12, 0.285), color="red")
        obs_list = [obs_a, obs_b] if frame % 2 == 0 else [obs_b, obs_a]
        result = tracker.update(obs_list, timestamp_s=float(frame), reset_generation=0)
        if len(result.tracks) > 2:
            duplicates += 1
        if frame == 0:
            for track in result.tracks:
                y_key = round(float(track.observation.center_xyz[1]), 2)
                initial_ids[y_key] = track.persistent_id
        else:
            for y_key, track_id in initial_ids.items():
                matching = [track for track in result.tracks if track.persistent_id == track_id]
                if not matching or abs(matching[0].observation.center_xyz[1] - y_key) > 0.04:
                    id_switches += 1
    results["similar_objects_association"] = {
        "object_count": 2,
        "frames": 6,
        "duplicate_track_count": duplicates,
        "id_switch_count": id_switches,
        "stable_ids": bool(id_switches == 0 and duplicates == 0),
    }

    # 5. Visually identical exchange: document spatial continuity vs true re-ID.
    tracker = SceneTracker(config.tracking)
    first = tracker.update(
        [
            observation((0.45, 0.0, 0.285), color="red"),
            observation((0.45, 0.12, 0.285), color="red"),
        ],
        timestamp_s=0.0,
        reset_generation=0,
    )
    by_y = {round(t.observation.center_xyz[1], 2): t.persistent_id for t in first.tracks}
    second = tracker.update(
        [
            observation((0.45, 0.0, 0.285), color="red"),
            observation((0.45, 0.12, 0.285), color="red"),
        ],
        timestamp_s=1.0,
        reset_generation=0,
    )
    ids_after = {round(t.observation.center_xyz[1], 2): t.persistent_id for t in second.tracks}
    results["visually_identical_exchange"] = {
        "perfect_reidentification_claimed": False,
        "observed_behavior": (
            "identical red cubes are associated by nearest spatial continuity; if the physical "
            "objects are exchanged, persistent IDs follow spatial tracks rather than true object identity"
        ),
        "spatial_track_ids_preserved": bool(by_y == ids_after),
        "cannot_distinguish_physical_exchange": True,
    }

    # 6. Duplicate observations in one frame merge to one track.
    tracker = SceneTracker(config.tracking)
    duplicate = observation((0.5, 0.0, 0.285))
    result = tracker.update([duplicate, duplicate], timestamp_s=0.0, reset_generation=0)
    results["duplicate_observation_suppression"] = {
        "track_count": len(result.tracks),
        "merged_duplicate_count": int(result.merged_duplicate_count),
        "duplicate_prevented": bool(len(result.tracks) == 1),
    }

    # 7. Reset generation invalidation and non-reuse.
    tracker = SceneTracker(config.tracking)
    before = tracker.update([observation((0.5, 0.0, 0.285))], timestamp_s=0.0, reset_generation=0)
    old_id = before.tracks[0].persistent_id
    after = tracker.update([observation((0.5, 0.0, 0.285))], timestamp_s=0.0, reset_generation=1)
    new_id = after.tracks[0].persistent_id
    results["reset_generation"] = {
        "old_id": old_id,
        "new_id": new_id,
        "reset_performed": bool(after.reset_performed),
        "old_id_not_reused": bool(old_id != new_id),
    }

    # 8. Track expiration lifecycle.
    tracker = SceneTracker(config.tracking)
    tracker.update([observation((0.5, 0.0, 0.285))], timestamp_s=0.0, reset_generation=0)
    tracker.update([observation((0.5, 0.0, 0.285))], timestamp_s=1.0, reset_generation=0)
    states = {}
    for timestamp in (5.0, 12.0, 25.0, 40.0, 50.0):
        result = tracker.update([], timestamp_s=timestamp, reset_generation=0)
        states[str(timestamp)] = {
            "track_count": len(result.tracks),
            "state": result.tracks[0].tracking_state if result.tracks else "REMOVED",
            "published": bool(result.tracks[0].published) if result.tracks else False,
            "publishable_count": len(result.publishable_tracks),
        }
    results["expiration_lifecycle"] = {
        "states": states,
        "stale_not_publishable": bool(
            states["25.0"]["state"] == "STALE" and states["25.0"]["publishable_count"] == 0
        ),
        "removed_after_stale_timeout": bool(states["50.0"]["state"] == "REMOVED"),
    }

    # 9. Out-of-order timestamp rejection.
    tracker = SceneTracker(config.tracking)
    tracker.update([observation((0.5, 0.0, 0.285))], timestamp_s=2.0, reset_generation=0)
    stale = tracker.update([observation((0.5, 0.0, 0.285))], timestamp_s=1.0, reset_generation=0)
    results["out_of_order_timestamp"] = {
        "accepted": bool(stale.accepted),
        "ignored_stale": bool(stale.ignored_stale),
        "rejected": bool(not stale.accepted and stale.ignored_stale),
    }

    # 10. Surface-visibility shift is damped and not claimed as motion.
    tracker = SceneTracker(config.tracking)
    tracker.update([observation((0.5, 0.0, 0.285))], timestamp_s=0.0, reset_generation=0)
    tracker.update([observation((0.5, 0.0, 0.285))], timestamp_s=1.0, reset_generation=0)
    shifted = tracker.update(
        [
            observation(
                (0.5, 0.015, 0.285),
                partial=True,
                uncertainty=0.01,
            )
        ],
        timestamp_s=2.0,
        reset_generation=0,
    )
    track = shifted.tracks[0]
    results["surface_visibility_shift"] = {
        "speed_m_s": float(np.linalg.norm(track.velocity_m_s)),
        "motion_surface_shift_flag": bool(track.motion_surface_shift_flag),
        "damped_shift_m": float(abs(track.observation.center_xyz[1] - 0.0)),
        "confirmed_motion": bool(np.linalg.norm(track.velocity_m_s) > 1e-4),
    }

    summary = {
        "mode": "synthetic_deterministic_tracking_fixtures",
        "generated_unix": time.time(),
        "scenario_count": len(results),
        "persistent_id_stability_stationary": results["stationary_sequence"][
            "persistent_id_stability"
        ],
        "persistent_id_stability_moving": results["moving_sequence"]["persistent_id_stability"],
        "duplicate_track_total": int(
            results["similar_objects_association"]["duplicate_track_count"]
            + (1 if results["stationary_sequence"]["duplicate_track_created"] else 0)
        ),
        "id_switch_total": int(
            results["moving_sequence"]["id_switch_count"]
            + results["similar_objects_association"]["id_switch_count"]
        ),
        "occlusion_reappearance_passed": bool(
            results["occlusion_reappearance"]["id_preserved_after_reappearance"]
            and results["occlusion_reappearance"]["reappearance_count"] == 1
        ),
        "duplicate_prevention_passed": bool(
            results["duplicate_observation_suppression"]["duplicate_prevented"]
        ),
        "reset_invalidation_passed": bool(
            results["reset_generation"]["old_id_not_reused"]
            and results["reset_generation"]["reset_performed"]
        ),
        "expiration_lifecycle_passed": bool(
            results["expiration_lifecycle"]["stale_not_publishable"]
            and results["expiration_lifecycle"]["removed_after_stale_timeout"]
        ),
        "out_of_order_rejected": bool(results["out_of_order_timestamp"]["rejected"]),
        "surface_shift_damped_without_false_motion": bool(
            not results["surface_visibility_shift"]["confirmed_motion"]
            and results["surface_visibility_shift"]["motion_surface_shift_flag"]
        ),
        "results": results,
    }
    output_path = ARTIFACTS / "synthetic.json"
    _json_dump(output_path, summary)
    print(
        json.dumps(
            {
                "path": str(output_path.relative_to(REPO_ROOT)),
                **{k: summary[k] for k in summary if k not in ("results",)},
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
