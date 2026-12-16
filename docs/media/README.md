# Documentation media

These images were generated from the synthetic tabletop validation fixture (not
the production simulation environment) using MuJoCo offscreen rendering and real
CPU inference with Grounding DINO Tiny and SAM 2.1 Hiera Tiny:

- `tabletop_rgb.png`: rendered 640x480 RGB input frame.
- `tabletop_detection_overlay.png`: Grounding DINO Tiny detection boxes, labels,
  and confidence scores.
- `tabletop_segmentation_overlay.png`: SAM 2.1 Hiera Tiny masks generated from
  the detected boxes.
- `tabletop_depth_vis.png`: depth visualization (raw depth is kept in the
  gitignored local artifacts directory).

Attribution: the MuJoCo Menagerie `franka_emika_panda` model is Apache-2.0;
IDEA-Research/grounding-dino-tiny and facebook/sam2.1-hiera-tiny model cards
declare Apache-2.0. The synthetic scene and overlays were produced by this
repository's validation scripts. Model weights are not committed.
