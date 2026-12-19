#!/usr/bin/env python3
"""Generate curated public scene-understanding figures from genuine saved evidence.

All plots render actual reconstructed scene graphs, recorded observations, saved
point clouds, or live-validation outcomes; no synthetic promotional media is
fabricated.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for relative in (
    "src/embodied_scene",
    "src/embodied_motion",
    "src/embodied_eval",
    "src/embodied_sim",
    "src/embodied_perception",
):
    path = str(REPO_ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)

ARTIFACTS = REPO_ROOT / "artifacts/scene_understanding"
PERCEPTION = REPO_ROOT / "artifacts/perception"
MEDIA = REPO_ROOT / "docs/media"
DEMO_EVIDENCE = ARTIFACTS / "demos"

NODE_COLORS = {
    "semantic_object": "#2f855a",
    "unknown_obstacle": "#dd6b20",
    "visual_region": "#38b2ac",
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _graph_for_seed(seed: int) -> dict[str, Any]:
    path = ARTIFACTS / "final/offline/graphs" / f"seed_{seed}.json"
    if not path.is_file():
        raise RuntimeError(f"missing reconstructed graph for seed {seed}")
    return _load_json(path)


_PROJECTION_ELEV_DEG = 28.0
_PROJECTION_AZIMUTH_DEG = -55.0


def _projection_basis() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    elev = math.radians(_PROJECTION_ELEV_DEG)
    azim = math.radians(_PROJECTION_AZIMUTH_DEG)
    direction = np.array(
        [math.cos(elev) * math.cos(azim), math.cos(elev) * math.sin(azim), math.sin(elev)],
        dtype=float,
    )
    right = np.array([-math.sin(azim), math.cos(azim), 0.0], dtype=float)
    up = np.cross(direction, right)
    return right, up, direction


def _project_points(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    right, up, _ = _projection_basis()
    return np.stack([pts @ right, pts @ up], axis=-1)


def _depth_points(points: np.ndarray) -> np.ndarray:
    _, _, direction = _projection_basis()
    return np.asarray(points, dtype=float) @ direction


def _draw_box_3d(
    ax: Any,
    node: dict[str, Any],
    *,
    color: str,
    alpha: float = 0.16,
) -> None:
    from embodied_scene.geometry import box_corners_3d

    corners = box_corners_3d(
        tuple(node["position_m"]),
        float(node.get("footprint_yaw_rad", 0.0)),
        tuple(node["size_m"]),
    )
    projected = _project_points(corners)
    depth = _depth_points(corners)
    faces = (
        (0, 1, 3, 2),
        (4, 5, 7, 6),
        (0, 1, 5, 4),
        (2, 3, 7, 6),
        (0, 2, 6, 4),
        (1, 3, 7, 5),
    )
    ordered = sorted(faces, key=lambda face: float(np.mean(depth[list(face)])))
    for face in ordered:
        indices = list(face)
        ax.fill(
            projected[indices, 0],
            projected[indices, 1],
            facecolor=color,
            edgecolor=color,
            linewidth=0.75,
            alpha=alpha + 0.10,
        )
        ax.plot(
            projected[indices + [indices[0]], 0],
            projected[indices + [indices[0]], 1],
            color=color,
            linewidth=0.9,
            alpha=0.95,
        )


def _draw_scene_frame(
    ax: Any,
    bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
) -> None:
    (xmin, xmax), (ymin, ymax), (zmin, zmax) = bounds
    cube = np.array(
        [[x, y, z] for x in (xmin, xmax) for y in (ymin, ymax) for z in (zmin, zmax)],
        dtype=float,
    )
    projected = _project_points(cube)
    edges = (
        (0, 1),
        (0, 2),
        (0, 4),
        (1, 3),
        (1, 5),
        (2, 3),
        (2, 6),
        (3, 7),
        (4, 5),
        (4, 6),
        (5, 7),
        (6, 7),
    )
    for first, second in edges:
        ax.plot(
            [projected[first, 0], projected[second, 0]],
            [projected[first, 1], projected[second, 1]],
            color="#a0aec0",
            linewidth=0.5,
            alpha=0.35,
            zorder=0,
        )
    # Table plane grid and world-axis triad for spatial readability.
    table_z = 0.26
    for x in np.linspace(xmin, xmax, 5):
        line = _project_points(np.array([[x, ymin, table_z], [x, ymax, table_z]]))
        ax.plot(line[:, 0], line[:, 1], color="#cbd5e0", linewidth=0.4, alpha=0.45, zorder=0)
    for y in np.linspace(ymin, ymax, 5):
        line = _project_points(np.array([[xmin, y, table_z], [xmax, y, table_z]]))
        ax.plot(line[:, 0], line[:, 1], color="#cbd5e0", linewidth=0.4, alpha=0.45, zorder=0)
    origin = np.array([xmin, ymin, zmin])
    scale = 0.09
    axes_vectors = (
        ("x", np.array([scale, 0.0, 0.0]), "#c53030"),
        ("y", np.array([0.0, scale, 0.0]), "#2f855a"),
        ("z", np.array([0.0, 0.0, scale]), "#2b6cb0"),
    )
    start = _project_points(origin[None, :])[0]
    for label, vector, axis_color in axes_vectors:
        end_point = _project_points((origin + vector)[None, :])[0]
        ax.annotate(
            "",
            xy=(end_point[0], end_point[1]),
            xytext=(start[0], start[1]),
            arrowprops=dict(arrowstyle="->", color=axis_color, lw=1.2, alpha=0.85),
            zorder=2,
        )
        ax.text(
            end_point[0],
            end_point[1],
            f" {label}",
            fontsize=7,
            color=axis_color,
            fontweight="bold",
        )


def _style_3d(
    ax: Any,
    *,
    title: str,
    bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
) -> None:
    _draw_scene_frame(ax, bounds)
    corners = np.array(
        [[x, y, z] for x in bounds[0] for y in bounds[1] for z in bounds[2]],
        dtype=float,
    )
    projected = _project_points(corners)
    pad = 0.025
    ax.set_xlim(float(projected[:, 0].min()) - pad, float(projected[:, 0].max()) + pad)
    ax.set_ylim(float(projected[:, 1].min()) - pad, float(projected[:, 1].max()) + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)


def make_rgb_instance_pointclouds() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    from embodied_scene.graph import SceneGraphModel

    seed = 1014
    graph_payload = _graph_for_seed(seed)
    graph = SceneGraphModel.model_validate(graph_payload)
    rgb_path = PERCEPTION / "final/ros/observations" / f"seed_{seed}_rgb.png"
    rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
    clouds_path = ARTIFACTS / "final/offline/point_clouds" / f"seed_{seed}.npz"
    clouds = np.load(clouds_path) if clouds_path.is_file() else {}
    detections_path = PERCEPTION / "final/ros/predictions" / f"seed_{seed}.json"
    predictions = _load_json(detections_path)
    from embodied_eval.perception_metrics import decode_mask_rle

    detection_by_id = {str(det["detection_id"]): det for det in predictions.get("detections", [])}
    fig = plt.figure(figsize=(11, 4.6), dpi=120)
    ax_rgb = fig.add_subplot(1, 2, 1)
    overlay = rgb.astype(np.float32).copy()
    palette = [
        (214, 39, 40),
        (31, 119, 180),
        (44, 160, 44),
        (255, 127, 14),
        (148, 103, 189),
        (140, 86, 75),
        (227, 119, 194),
        (23, 190, 207),
    ]
    colored_nodes = [node for node in graph.objects if node.node_kind == "semantic_object"]
    for index, node in enumerate(colored_nodes):
        color = np.asarray(palette[index % len(palette)], dtype=np.float32)
        for detection_id in node.frame_local_detection_ids[:1]:
            detection = detection_by_id.get(detection_id)
            if not detection or not detection.get("mask_valid"):
                continue
            mask_payload = detection.get("mask") or {}
            mask = decode_mask_rle(
                mask_payload.get("counts", []),
                int(mask_payload.get("width", 640)),
                int(mask_payload.get("height", 480)),
            )
            overlay[mask] = 0.55 * overlay[mask] + 0.45 * color
    ax_rgb.imshow(np.clip(overlay, 0, 255).astype(np.uint8))
    ax_rgb.set_title(
        f"Recorded RGB seed {seed} + instance masks (genuine model output)", fontsize=9
    )
    ax_rgb.axis("off")
    ax_3d = fig.add_subplot(1, 2, 2)
    plotted = 0
    cloud_min = np.full(3, np.inf, dtype=float)
    cloud_max = np.full(3, -np.inf, dtype=float)
    for index, node in enumerate(colored_nodes):
        node_clouds = []
        for detection_id in node.frame_local_detection_ids:
            for key in clouds.files:
                if key.startswith(detection_id + ":"):
                    node_clouds.append(np.asarray(clouds[key]))
        if not node_clouds:
            continue
        points = np.concatenate(node_clouds, axis=0)
        if len(points) > 2200:
            points = points[:: max(1, len(points) // 2200)]
        color = np.asarray(palette[index % len(palette)], dtype=float) / 255.0
        projected = _project_points(points)
        ax_3d.scatter(
            projected[:, 0],
            projected[:, 1],
            s=1.6,
            alpha=0.55,
            color=color,
            label=f"{node.object_id}: {node.label}",
        )
        cloud_min = np.minimum(cloud_min, points.min(axis=0))
        cloud_max = np.maximum(cloud_max, points.max(axis=0))
        plotted += 1
    if plotted == 0:
        ax_3d.text(0.5, 0.5, "saved point clouds unavailable", transform=ax_3d.transAxes)
        cloud_bounds = ((0.25, 0.78), (-0.36, 0.40), (0.24, 0.40))
    else:
        pad = 0.015
        cloud_bounds = (
            (float(cloud_min[0] - pad), float(cloud_max[0] + pad)),
            (float(cloud_min[1] - pad), float(cloud_max[1] + pad)),
            (float(cloud_min[2] - pad), float(cloud_max[2] + pad)),
        )
    _style_3d(
        ax_3d,
        title="Reconstructed instance point clouds (world frame)",
        bounds=cloud_bounds,
    )
    if plotted:
        ax_3d.legend(fontsize=6, loc="upper left", markerscale=5)
    fig.tight_layout()
    path = MEDIA / "scene_rgb_instance_pointclouds.png"
    fig.savefig(path, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    _json_dump(
        DEMO_EVIDENCE / "scene_rgb_instance_pointclouds.json",
        {
            "seed": seed,
            "source_rgb": str(rgb_path.relative_to(REPO_ROOT)),
            "source_predictions": str(detections_path.relative_to(REPO_ROOT)),
            "source_graph": str(
                (ARTIFACTS / "final/offline/graphs" / f"seed_{seed}.json").relative_to(REPO_ROOT)
            ),
            "source_point_clouds": str(clouds_path.relative_to(REPO_ROOT)),
            "nodes_plotted": plotted,
        },
    )
    print(f"wrote {path} ({path.stat().st_size} bytes)")


def make_3d_bounding_boxes() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from embodied_scene.graph import SceneGraphModel

    seed = 1014
    graph_path = ARTIFACTS / "final/offline/graphs" / f"seed_{seed}.json"
    graph = SceneGraphModel.model_validate(_load_json(graph_path))
    fig = plt.figure(figsize=(9.5, 6.2), dpi=120)
    ax = fig.add_subplot(1, 1, 1)
    for node in graph.objects:
        if node.node_kind == "visual_region":
            continue
        color = NODE_COLORS.get(node.node_kind, "#4a5568")
        _draw_box_3d(ax, node.model_dump(mode="json"), color=color)
        label_point = _project_points(
            np.array(
                [
                    [
                        node.position_m[0],
                        node.position_m[1],
                        node.position_m[2] + 0.5 * node.size_m[2] + 0.018,
                    ]
                ],
                dtype=float,
            )
        )[0]
        ax.text(
            label_point[0],
            label_point[1],
            f"{node.object_id}\n{node.label}",
            fontsize=5.2,
            ha="center",
            color="#1a202c",
        )
    _style_3d(
        ax,
        title=f"Estimated 3D object geometry and positions (seed {seed}, {len(graph.objects)} nodes)",
        bounds=((0.25, 0.78), (-0.36, 0.40), (0.24, 0.42)),
    )
    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], color=color, lw=2, label=kind) for kind, color in NODE_COLORS.items()
    ]
    ax.legend(handles=handles, fontsize=7, loc="upper left")
    fig.tight_layout()
    path = MEDIA / "scene_3d_bounding_boxes.png"
    fig.savefig(path, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    _json_dump(
        DEMO_EVIDENCE / "scene_3d_bounding_boxes.json",
        {"seed": seed, "source_graph": str(graph_path.relative_to(REPO_ROOT))},
    )
    print(f"wrote {path} ({path.stat().st_size} bytes)")


def make_spatial_relations() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seed = 1011
    graph = _graph_for_seed(seed)
    objects = {obj["object_id"]: obj for obj in graph["objects"]}
    fig, ax = plt.subplots(figsize=(8.2, 5.8), dpi=120)
    for node in graph["objects"]:
        color = NODE_COLORS.get(node["node_kind"], "#4a5568")
        ax.scatter(
            node["position_m"][0],
            node["position_m"][1],
            s=180,
            color=color,
            edgecolor="black",
            linewidth=0.7,
            zorder=3,
        )
        ax.text(
            node["position_m"][0],
            node["position_m"][1] + 0.022,
            f"{node['object_id']}\n{node['label']}",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    shown_predicates = {
        "left_of",
        "right_of",
        "in_front_of",
        "behind",
        "near",
        "larger_than",
        "smaller_than",
        "obstructing",
    }
    shown = 0
    for relation in graph["relations"]:
        predicate = relation["predicate"]
        if predicate not in shown_predicates:
            continue
        if shown >= 14:
            break
        subject = objects[relation["subject_id"]]
        obj = objects[relation["object_id"]]
        if predicate in ("left_of", "right_of", "in_front_of", "behind"):
            if relation["status"] != "ASSERTED":
                continue
        x1, y1 = subject["position_m"][:2]
        x2, y2 = obj["position_m"][:2]
        color = "#2b6cb0" if relation["status"] == "ASSERTED" else "#d69e2e"
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="->", color=color, alpha=0.55, lw=1.2),
        )
        mid_x, mid_y = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        ax.text(
            mid_x,
            mid_y,
            predicate,
            fontsize=6.2,
            color=color,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.72),
        )
        shown += 1
    ax.set_xlabel("world x (m) — forward from robot")
    ax.set_ylabel("world y (m) — robot left (+) / right (-)")
    ax.set_title(
        f"Spatial relations in robot-base frame D9 (seed {seed}, {len(graph['relations'])} edges)"
    )
    ax.grid(True, alpha=0.25)
    ax.margins(0.18)
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    path = MEDIA / "scene_spatial_relations.png"
    fig.savefig(path, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    _json_dump(
        DEMO_EVIDENCE / "scene_spatial_relations.json",
        {
            "seed": seed,
            "source_graph": str(
                (ARTIFACTS / f"final/offline/graphs/seed_{seed}.json").relative_to(REPO_ROOT)
            ),
            "edges_plotted": shown,
            "relations_total": len(graph["relations"]),
        },
    )
    print(f"wrote {path} ({path.stat().st_size} bytes)")


def make_unknown_obstacles() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seed = 1018
    graph_payload = _graph_for_seed(seed)
    graph_path = ARTIFACTS / "final/offline/graphs" / f"seed_{seed}.json"
    fig = plt.figure(figsize=(9.5, 6.0), dpi=120)
    ax = fig.add_subplot(1, 1, 1)
    counts = {"semantic_object": 0, "unknown_obstacle": 0}
    for node in graph_payload["objects"]:
        if node["node_kind"] == "visual_region":
            continue
        color = NODE_COLORS.get(node["node_kind"], "#4a5568")
        counts[node["node_kind"]] = counts.get(node["node_kind"], 0) + 1
        _draw_box_3d(
            ax, node, color=color, alpha=0.24 if node["node_kind"] == "unknown_obstacle" else 0.14
        )
        label = node["label"] if node["node_kind"] == "semantic_object" else "UNKNOWN obstacle"
        label_point = _project_points(
            np.array(
                [
                    [
                        node["position_m"][0],
                        node["position_m"][1],
                        node["position_m"][2] + 0.5 * node["size_m"][2] + 0.015,
                    ]
                ],
                dtype=float,
            )
        )[0]
        ax.text(
            label_point[0],
            label_point[1],
            f"{node['object_id']}\n{label}",
            fontsize=5.2,
            ha="center",
        )
    _style_3d(
        ax,
        title=(
            f"Semantic objects vs depth-derived unknown obstacles (seed {seed}; "
            f"semantic={counts['semantic_object']}, unknown={counts['unknown_obstacle']})"
        ),
        bounds=((0.20, 0.78), (-0.36, 0.40), (0.24, 0.42)),
    )
    from matplotlib.lines import Line2D

    ax.legend(
        handles=[
            Line2D([0], [0], color="#2f855a", lw=2, label="semantic object"),
            Line2D([0], [0], color="#dd6b20", lw=2, label="unknown depth obstacle (no label)"),
        ],
        fontsize=7,
        loc="upper left",
    )
    fig.tight_layout()
    path = MEDIA / "scene_unknown_obstacles.png"
    fig.savefig(path, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    _json_dump(
        DEMO_EVIDENCE / "scene_unknown_obstacles.json",
        {
            "seed": seed,
            "source_graph": str(graph_path.relative_to(REPO_ROOT)),
            "node_kind_counts": counts,
        },
    )
    print(f"wrote {path} ({path.stat().st_size} bytes)")


def make_perception_motion() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from embodied_motion.kinematics import RobotKinematics
    from embodied_scene.collision import scene_graph_to_collision_objects
    from embodied_scene.configuration import load_scene_config
    from embodied_scene.graph import SceneGraphModel
    from embodied_sim.configuration import load_robot_config

    config = load_scene_config(REPO_ROOT / "config")
    robot_cfg = load_robot_config(REPO_ROOT / "config")
    kinematics = RobotKinematics(robot_cfg)
    live_case_path = None
    live_record = None
    for candidate in sorted((ARTIFACTS / "live/cases").glob("seed_*.json")):
        record = _load_json(candidate)
        if record.get("status") == "success" and record.get("graph_json"):
            live_case_path = candidate
            live_record = record
            break
    if live_record is None:
        raise RuntimeError("no successful live scene validation case available for motion demo")
    graph = SceneGraphModel.from_json(live_record["graph_json"])
    objects = scene_graph_to_collision_objects(graph, config.collision)
    fig = plt.figure(figsize=(9.5, 6.2), dpi=120)
    ax = fig.add_subplot(1, 1, 1)
    geometry_min = np.full(3, np.inf, dtype=float)
    geometry_max = np.full(3, -np.inf, dtype=float)
    for obj in objects:
        node = {
            "position_m": list(obj.position_m),
            "size_m": (
                list(obj.size_m)
                if obj.size_m is not None
                else [
                    2.0 * float(obj.radius_m or 0.02),
                    2.0 * float(obj.radius_m or 0.02),
                    float(obj.height_m or 2.0 * float(obj.radius_m or 0.02)),
                ]
            ),
            "footprint_yaw_rad": math.atan2(obj.orientation_xyzw[2], obj.orientation_xyzw[3]) * 2.0
            if obj.orientation_xyzw != (0.0, 0.0, 0.0, 1.0)
            else 0.0,
        }
        color = "#dd6b20" if obj.metadata.get("is_unknown_obstacle") else "#2f855a"
        _draw_box_3d(ax, node, color=color)
        center = np.asarray(node["position_m"], dtype=float)
        half = 0.5 * np.asarray(node["size_m"], dtype=float)
        geometry_min = np.minimum(geometry_min, center - half)
        geometry_max = np.maximum(geometry_max, center + half)
    planning = live_record["stages"]["planning"]
    goal_joints = planning["chosen_goal_joint_positions"]
    start_joints = np.asarray(robot_cfg.home_arm_qpos, dtype=float)
    start_tcp = kinematics.forward_kinematics(start_joints).position
    goal_tcp = kinematics.forward_kinematics(np.asarray(goal_joints, dtype=float)).position
    tcp = np.stack([start_tcp, goal_tcp], axis=0)
    projected_tcp = _project_points(tcp)
    ax.plot(
        projected_tcp[:, 0],
        projected_tcp[:, 1],
        color="#2b6cb0",
        linewidth=2.4,
        label="executed TCP goal displacement",
        zorder=5,
    )
    ax.scatter(
        projected_tcp[0, 0],
        projected_tcp[0, 1],
        color="#2b6cb0",
        s=55,
        label="start TCP",
        zorder=6,
    )
    ax.scatter(
        projected_tcp[1, 0],
        projected_tcp[1, 1],
        color="#805ad5",
        s=65,
        marker="^",
        label="goal TCP",
        zorder=6,
    )
    geometry_min = np.minimum(geometry_min, tcp.min(axis=0) - 0.02)
    geometry_max = np.maximum(geometry_max, tcp.max(axis=0) + 0.02)
    pad = 0.03
    bounds = (
        (float(geometry_min[0] - pad), float(geometry_max[0] + pad)),
        (float(geometry_min[1] - pad), float(geometry_max[1] + pad)),
        (float(geometry_min[2] - pad), float(geometry_max[2] + pad)),
    )
    execution = live_record["stages"]["execution"]
    _style_3d(
        ax,
        title=(
            f"Live perception-derived collision scene and executed motion (seed {live_record['seed']})\n"
            f"clearance {planning['min_sampled_clearance_m'] * 1000:.1f} mm, "
            f"unintended contacts {execution['unintended_contact_count']}, "
            f"safety {execution['safety_state']}, result code {execution['error_code']}"
        ),
        bounds=bounds,
    )
    ax.legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    path = MEDIA / "scene_perception_motion.png"
    fig.savefig(path, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    _json_dump(
        DEMO_EVIDENCE / "scene_perception_motion.json",
        {
            "live_case_record": str(live_case_path.relative_to(REPO_ROOT)),
            "seed": live_record["seed"],
            "collision_object_count": len(objects),
            "planning_clearance_m": planning["min_sampled_clearance_m"],
            "execution_unintended_contacts": execution["unintended_contact_count"],
            "execution_safety_state": execution["safety_state"],
            "graph_source_mode": graph.metadata.source_mode,
        },
    )
    print(f"wrote {path} ({path.stat().st_size} bytes)")


def main() -> int:
    MEDIA.mkdir(parents=True, exist_ok=True)
    DEMO_EVIDENCE.mkdir(parents=True, exist_ok=True)
    errors = []
    for name, fn in (
        ("rgb_instance_pointclouds", make_rgb_instance_pointclouds),
        ("3d_bounding_boxes", make_3d_bounding_boxes),
        ("spatial_relations", make_spatial_relations),
        ("unknown_obstacles", make_unknown_obstacles),
        ("perception_motion", make_perception_motion),
    ):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            import traceback

            print(f"FAILED {name}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            errors.append(name)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
