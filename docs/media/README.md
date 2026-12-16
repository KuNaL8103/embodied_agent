# Documentation media

These images were generated during Task 1 from the synthetic tabletop smoke-test
fixture (not a Task 2 production environment) using MuJoCo offscreen rendering
and real CPU inference with Grounding DINO Tiny and SAM 2.1 Hiera Tiny:

- `task1_rgb.png`: rendered 640x480 RGB input frame.
- `task1_detection_overlay.png`: Grounding DINO Tiny detection boxes/labels/scores.
- `task1_segmentation_overlay.png`: SAM 2.1 Hiera Tiny masks from detected boxes.
- `task1_depth_vis.png`: depth visualization (raw depth is kept in gitignored artifacts).

Attribution: MuJoCo Menagerie `franka_emika_panda` model is Apache-2.0;
IDEA-Research/grounding-dino-tiny and facebook/sam2.1-hiera-tiny model cards
declare Apache-2.0. The synthetic scene and overlays were produced by this
repository's smoke scripts. Model weights are not committed.
