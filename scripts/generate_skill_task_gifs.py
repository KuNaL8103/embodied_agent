#!/usr/bin/env python3
"""Generate MuJoCo GIF demonstrations of manipulation-skill task episodes.

These are controlled physical-fixture demonstrations: they use exact fixture
geometry and in-process ``SimWorld`` execution with real MuJoCo contact physics
and the real skill implementations, but they are not autonomous
perception-guided manipulation. Raw evidence is written under the gitignored
``artifacts/manipulation_skills/task_gifs`` tree.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
REPO_ROOT = Path(__file__).resolve().parents[1]
for relative in (
    "scripts/validation",
    "src/embodied_skills",
    "src/embodied_sim",
    "src/embodied_motion",
    "src/embodied_scene",
    "src/embodied_perception",
):
    path = str(REPO_ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from skills_physics_fixture import (  # noqa: E402
    FIXTURE_DISCLOSURE,
    start_controlled_episode,
)

from embodied_skills.context import CancelToken  # noqa: E402
from embodied_skills.registry import SKILLS  # noqa: E402
from embodied_skills.skill_base import SkillGuards  # noqa: E402

MEDIA_DIR = REPO_ROOT / "docs/media"
EVIDENCE_DIR = REPO_ROOT / "artifacts/manipulation_skills/task_gifs"
CAPTURE_INTERVAL_S = 0.15
MAX_GIF_FRAMES = 90
GIF_SIZE = (480, 360)

SPECS: list[dict[str, Any]] = [
    {
        "demo": "pick_place_container",
        "scenario": "basic_pick_place",
        "seed": 1012,
        "output": "pick_place_container.gif",
    },
    {
        "demo": "relative_place",
        "scenario": "spatial_placement",
        "seed": 1060,
        "output": "relative_place.gif",
    },
    {
        "demo": "two_block_stack",
        "scenario": "stacking",
        "seed": 1050,
        "output": "two_block_stack.gif",
    },
    {
        "demo": "three_block_stack",
        "scenario": "stacking",
        "seed": 1050,
        "output": "three_block_stack.gif",
    },
    {
        "demo": "push_region",
        "scenario": "pushing",
        "seed": 1045,
        "output": "push_region.gif",
    },
]


def _draw_label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str) -> None:
    x, y = xy
    bbox = draw.textbbox((x, y), text)
    draw.rectangle([bbox[0] - 4, bbox[1] - 2, bbox[2] + 4, bbox[3] + 2], fill=(0, 0, 0))
    draw.text((x, y), text, fill=(255, 255, 255))


def _save_gif(frames: list[Image.Image], durations_ms: list[int], path: Path) -> None:
    if len(frames) < 2:
        raise RuntimeError(f"need at least two frames to create GIF {path}")
    converted = [frame.convert("P", palette=Image.ADAPTIVE, colors=128) for frame in frames]
    converted[0].save(
        path,
        save_all=True,
        append_images=converted[1:],
        duration=durations_ms,
        loop=0,
        optimize=True,
    )


def _run_demo(spec: dict[str, Any], *, media_dir: Path, evidence_dir: Path) -> dict[str, Any]:
    demo = str(spec["demo"])
    scenario = str(spec["scenario"])
    seed = int(spec["seed"])
    output_name = str(spec["output"])
    started = time.monotonic()

    episode = start_controlled_episode(scenario, seed)
    world = episode.world
    renderer = mujoco.Renderer(world.model, height=480, width=640)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.35, 0.0, 0.45]
    camera.distance = 2.0
    camera.azimuth = 135
    camera.elevation = -25

    frames: list[tuple[float, str, np.ndarray]] = []
    state = {"stage": "initial", "last_capture": -1e9}
    original_step = world.control_step

    def capture(stage: str) -> None:
        renderer.update_scene(world.data, camera=camera)
        rgb = np.asarray(renderer.render(), dtype=np.uint8).copy()
        frames.append((float(world.sim_time_s), stage, rgb))

    def wrapped_step() -> Any:
        info = original_step()
        now = float(world.sim_time_s)
        if now - state["last_capture"] >= CAPTURE_INTERVAL_S:
            state["last_capture"] = now
            capture(state["stage"])
        return info

    world.control_step = wrapped_step  # type: ignore[method-assign]
    capture("initial")
    state["last_capture"] = float(world.sim_time_s)

    steps: list[dict[str, Any]] = []

    def call(
        skill: str,
        params: dict[str, Any],
        stage_label: str,
        timeout_s: float = 180.0,
    ) -> Any:
        state["stage"] = stage_label
        outcome = SKILLS[skill].run(
            params,
            episode.context,
            guards=SkillGuards(),
            cancel=CancelToken(),
            timeout_s=timeout_s,
        )
        entry = {
            "skill": skill,
            "stage": stage_label,
            "outcome": (
                outcome.outcome.value if hasattr(outcome.outcome, "value") else str(outcome.outcome)
            ),
            "success": bool(outcome.success),
            "message": str(outcome.message),
        }
        steps.append(entry)
        print(
            f"[{demo}] {stage_label}: sim_t={world.sim_time_s:.2f} "
            f"outcome={entry['outcome']} success={entry['success']}",
            flush=True,
        )
        return outcome

    def pick_cube(color: str) -> Any:
        object_id = episode.find_object_id(label="cube", color=color)
        if object_id is None:
            raise RuntimeError(f"cube color {color!r} not found in fixture scene")
        return call(
            "pick",
            {
                "target_object_id": object_id,
                "visual_verification": True,
                "close_max_effort_n": 2.0,
            },
            f"pick {color} cube",
        )

    objective_met = False
    if demo == "pick_place_container":
        cube = episode.find_object_id(label="cube", color="red")
        container = episode.find_object_id(label="container", color="blue")
        if cube is None or container is None:
            raise RuntimeError("fixture scene is missing red cube or blue container")
        picked = pick_cube("red")
        if picked.success:
            placed = call(
                "place",
                {
                    "held_object_id": cube,
                    "destination": {"kind": "container", "container_object_id": container},
                    "settle_time_s": 0.5,
                },
                "place red cube in blue container",
            )
            objective_met = bool(placed.success)
    elif demo == "relative_place":
        cube = episode.find_object_id(label="cube", color="red")
        reference = episode.find_object_id(label="cylinder", color="green")
        if cube is None or reference is None:
            raise RuntimeError("fixture scene is missing red cube or green cylinder")
        picked = pick_cube("red")
        if picked.success:
            placed = call(
                "place",
                {
                    "held_object_id": cube,
                    "destination": {
                        "kind": "relative_object",
                        "reference_object_id": reference,
                        "relation": "left_of",
                    },
                    "settle_time_s": 0.5,
                },
                "place red cube left of green cylinder",
            )
            objective_met = bool(placed.success)
    elif demo in ("two_block_stack", "three_block_stack"):
        red = episode.find_object_id(label="cube", color="red")
        green = episode.find_object_id(label="cube", color="green")
        yellow = episode.find_object_id(label="cube", color="yellow")
        if red is None or green is None:
            raise RuntimeError("fixture scene is missing stacking cubes")
        picked = pick_cube("red")
        if picked.success:
            first = call(
                "stack",
                {"held_object_id": red, "support_object_id": green, "settle_time_s": 0.5},
                "stack red cube on green cube",
            )
            objective_met = bool(first.success)
            if objective_met and demo == "three_block_stack":
                if yellow is None:
                    raise RuntimeError("fixture scene is missing third stacking cube")
                picked_third = pick_cube("yellow")
                objective_met = False
                if picked_third.success:
                    second = call(
                        "stack",
                        {"held_object_id": yellow, "support_object_id": red, "settle_time_s": 0.5},
                        "stack yellow cube on red cube",
                    )
                    objective_met = bool(second.success)
    elif demo == "push_region":
        cube = episode.find_object_id(label="cube", color="yellow")
        region = episode.find_region_id()
        if cube is None or region is None:
            raise RuntimeError("fixture scene is missing push cube or region")
        pushed = call(
            "push",
            {"target_object_id": cube, "destination_object_id": region},
            "push yellow cube into green region",
        )
        objective_met = bool(pushed.success)
    else:
        raise ValueError(f"unsupported demo {demo!r}")

    state["stage"] = "final"
    capture("final")
    renderer.close()

    if len(frames) > MAX_GIF_FRAMES:
        indices = np.linspace(0, len(frames) - 1, MAX_GIF_FRAMES).round().astype(int).tolist()
        selected = [frames[index] for index in indices]
    else:
        selected = frames

    gif_frames: list[Image.Image] = []
    durations: list[int] = []
    for index, (sim_t, stage, rgb) in enumerate(selected):
        image = Image.fromarray(rgb).resize(GIF_SIZE, Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(image)
        _draw_label(draw, (6, 6), f"MuJoCo simulation  sim_t={sim_t:.2f}s")
        _draw_label(draw, (6, 336), f"stage: {stage}")
        _draw_label(draw, (6, 314), "controlled physical fixture (not autonomous perception)")
        gif_frames.append(image)
        if index + 1 < len(selected):
            dt_ms = int(round((selected[index + 1][0] - sim_t) * 1000.0))
            durations.append(max(80, min(400, dt_ms)))
        else:
            durations.append(800)

    media_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    gif_path = media_dir / output_name
    _save_gif(gif_frames, durations, gif_path)
    print(
        f"[{demo}] gif={gif_path.relative_to(REPO_ROOT)} "
        f"size={gif_path.stat().st_size} frames={len(gif_frames)} "
        f"sim_time={world.sim_time_s:.2f} wall={time.monotonic() - started:.1f}s",
        flush=True,
    )

    summary = {
        "demo": demo,
        "scenario": scenario,
        "seed": seed,
        "fixture_disclosure": FIXTURE_DISCLOSURE,
        "objective_met": objective_met,
        "steps": steps,
        "sim_time_s": float(world.sim_time_s),
        "gif_frames": len(gif_frames),
        "gif_path": str(gif_path.relative_to(REPO_ROOT)),
        "gif_size_bytes": gif_path.stat().st_size,
        "wall_s": time.monotonic() - started,
    }
    (evidence_dir / f"{gif_path.stem}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--media-dir", default=str(MEDIA_DIR))
    parser.add_argument("--evidence-dir", default=str(EVIDENCE_DIR))
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        help="optional demo name filter (repeatable)",
    )
    args = parser.parse_args(argv)
    media_dir = Path(args.media_dir)
    evidence_dir = Path(args.evidence_dir)
    specs = [spec for spec in SPECS if not args.only or spec["demo"] in args.only]
    if not specs:
        raise SystemExit(f"no matching demos for --only {args.only!r}")
    summaries = []
    for spec in specs:
        print(f"=== {spec['demo']} ({spec['scenario']}, seed {spec['seed']}) ===", flush=True)
        summaries.append(_run_demo(spec, media_dir=media_dir, evidence_dir=evidence_dir))
    (evidence_dir / "summary.json").write_text(
        json.dumps(summaries, indent=2) + "\n", encoding="utf-8"
    )
    failed = [summary["demo"] for summary in summaries if not summary["objective_met"]]
    print(f"done: {len(summaries)} demos, failed={failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
