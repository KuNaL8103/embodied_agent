# Licensing and Third-Party Attribution — embodied_agent

This document records the license and attribution audit for the v0.1.0 release
of `embodied_agent`. It is a summary of source and license evidence, not legal
advice; users and redistributors should consult the upstream license texts for
complete terms.

## Project license

The original source code and documentation in this repository are licensed
under the **Apache License 2.0**; the full license text is in
[`../LICENSE`](../LICENSE). The project does not include third-party model
weights, simulator assets, generated build products, or local virtual
environments in the tracked repository.

## Models and external assets

These artifacts are downloaded into gitignored directories by the documented
fetch/download scripts and retain upstream license files. They are **not**
committed to this repository.

| Artifact | Pinned identity | Source | License | Verification / local handling |
| --- | --- | --- | --- | --- |
| Franka Emika Panda model (MuJoCo Menagerie) | commit `c78175e250ba36b0c131b8886bdce64eb77bb22a` | https://github.com/google-deepmind/mujoco_menagerie | Apache-2.0 (`franka_emika_panda/LICENSE`) | Local fetched model license read and verified as Apache-2.0; sparse checkout under gitignored `assets/external/mujoco_menagerie/` retains root and model license files; source assets are unmodified. Menagerie root license terms are per-model; the Franka model directory is the applicable model license. |
| Grounding DINO Tiny | revision `a2bb814dd30d776dcf7e30523b00659f4f141c71` | https://huggingface.co/IDEA-Research/grounding-dino-tiny | Apache-2.0 | Official model card inspected (`license: apache-2.0`); downloaded snapshots under gitignored `models/huggingface/grounding-dino-tiny/` (~690 MB safetensors plus configs). |
| SAM 2.1 Hiera Tiny | revision `de431c4043854a71d8101e17995dfe596bf101a5` | https://huggingface.co/facebook/sam2.1-hiera-tiny | Apache-2.0 | Official model card inspected (`license: apache-2.0`); downloaded snapshots under gitignored `models/huggingface/sam2.1-hiera-tiny/` (~156 MB safetensors plus configs). |
| Qwen2.5-1.5B-Instruct (Q4_K_M selected planning model) | Ollama tag `qwen2.5:1.5b-instruct`, digest `65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b` | https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct · https://ollama.com/library/qwen2.5 | Apache-2.0 | Official model card inspected (`license: apache-2.0`); installed locally under gitignored `models/ollama/`; planner verifies the digest and loopback-only endpoint. |
| Qwen3-1.7B (Q4_K_M comparison model) | Ollama tag `qwen3:1.7b`, digest `8f68893c685c3ddff2aa3fffce2aa60a30bb2da65ca488b61fff134a4d1730e7` | https://huggingface.co/Qwen/Qwen3-1.7B · https://ollama.com/library/qwen3 | Apache-2.0 | Official model card inspected (`license: apache-2.0`); installed locally under gitignored `models/ollama/`. |
| Qwen3-4B (calibration only, not selected) | Ollama tag `qwen3:4b`, digest `359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7` | https://huggingface.co/Qwen/Qwen3-4B · https://ollama.com/library/qwen3 | Apache-2.0 | Official model card declares Apache-2.0; calibration-only evidence preserved; not a default or benchmark-selected model. |

No model weights, Menagerie meshes, or downloaded assets are tracked in Git.
The generated images/GIFs under [`media/`](media/) are original project outputs
from simulation, real local model inference, and recorded validation evidence;
their provenance and captions are documented in
[`media/README.md`](media/README.md).

## Runtime, modeling, and tooling dependencies

License values below were checked against the installed package metadata on
the audited CPU-only environment (`importlib.metadata`, 2026-12-25) and/or the
upstream project. Versions are pinned in `requirements/` or the ROS package
manifests; the full verified matrix is in [SETUP.md](SETUP.md).

| Dependency | Verified version / pin | Source | License |
| --- | --- | --- | --- |
| Ubuntu | 24.04 LTS (24.04.4 audited) | https://releases.ubuntu.com/24.04/ | Distribution comprises multiple licenses (system software, not redistributed here) |
| Python | 3.12.3 | https://www.python.org/ | PSF-2.0 |
| ROS 2 Jazzy (`rclpy`, `sensor_msgs`, `geometry_msgs`, `control_msgs`, `tf2_ros`, `diagnostic_msgs`, `rosgraph_msgs`, `std_msgs`, `builtin_interfaces`, `trajectory_msgs`, `ament_*`, `rosidl_*`) | ROS 2 Jazzy apt packages | https://docs.ros.org/en/jazzy/ · https://github.com/ros2 | Apache-2.0 and compatible BSD-style component licenses |
| MuJoCo | 4.0.1 | https://github.com/google-deepmind/mujoco | Apache-2.0 |
| NumPy | 1.26.4 | https://numpy.org/ | BSD-3-Clause |
| SciPy | 1.12.0 | https://scipy.org/ | BSD-3-Clause |
| PyYAML | 6.0.1 | https://pyyaml.org/ | MIT |
| Mink | 1.4.0 | https://github.com/kevinzakka/mink | Apache-2.0 |
| DAQP | 0.12.1 | https://github.com/danfis/daqp | MIT |
| qpsolvers (transitive Mink dependency) | 4.13.0 | https://github.com/qpsolvers/qpsolvers | LGPL-3.0 (installed metadata classifier) |
| OMPL | 2.0.3 (`ompl`) | https://github.com/ompl/ompl | BSD-3-Clause |
| TOPPRA | 0.6.11 | https://github.com/hungpham2511/toppra | MIT |
| Ruckig (evaluation only; removed after TOPPRA selection) | 0.19.4 | https://github.com/pantor/ruckig | MIT |
| Pydantic / pydantic-core | 2.14.4 / 2.50.5 | https://docs.pydantic.dev/ | MIT |
| py_trees (`py-trees`) | 2.6.0 | https://github.com/splintered-reality/py_trees | BSD-3-Clause |
| py_trees_ros (optional, not installed) | apt candidate `ros-jazzy-py-trees-ros` | https://github.com/splintered-reality/py_trees_ros | BSD-3-Clause (consult upstream; thin custom ROS adapter is used instead) |
| Open3D CPU | 0.20.0 (`open3d-cpu`) | https://www.open3d.org/ | MIT |
| OpenCV headless | 4.11.0.86 (`opencv-python-headless`) | https://opencv.org/ | Apache-2.0 |
| Pillow | 10.2.0 | https://python-pillow.org/ | HPND (Historical Permission Notice and Disclaimer; historically called MIT-CMU) |
| PyTorch CPU / optional CUDA spec | 2.6.0+cpu / 2.6.0+cu124 | https://pytorch.org/ | BSD-3-Clause |
| TorchVision CPU / optional CUDA spec | 0.21.0+cpu / 0.21.0+cu124 | https://pytorch.org/ | BSD-3-Clause |
| Transformers | 4.57.6 | https://github.com/huggingface/transformers | Apache-2.0 |
| Hugging Face Hub / Tokenizers / Safetensors | 0.36.2 / 0.22.2 / 0.8.0 | https://github.com/huggingface | Apache-2.0 |
| regex | 2026.12.10 | https://github.com/mrabarnett/mrab-regex | Apache-2.0 AND CNRI-Python |
| pandas | 3.0.6 | https://pandas.pydata.org/ | BSD-3-Clause |
| Matplotlib | 3.8.4 | https://matplotlib.org/ | PSF-based Matplotlib license |
| psutil | 7.2.2 | https://github.com/giampaolo/psutil | BSD-3-Clause |
| pytest | 8.4.2 | https://docs.pytest.org/ | MIT |
| Ruff | 0.17.7 | https://docs.astral.sh/ruff/ | MIT |
| typing_extensions | 4.16.0 | https://github.com/python/typing_extensions | PSF-2.0 |
| networkx / sympy / mpmath (transitive) | 3.7 / 1.13.1 / 1.3.0 | https://networkx.org/ · https://www.sympy.org/ · https://mpmath.org/ | BSD-3-Clause (BSD-style) |
| Ollama | 0.40.22 | https://github.com/ollama/ollama | MIT |
| Mesa / `llvmpipe` (system EGL/OpenGL software renderer) | Mesa 25.2.8 on audited host | https://mesa3d.org/ | MIT-style component licenses (system-provided; not redistributed) |

Optional CUDA PyTorch (`requirements/torch-cu124.txt`) and the `gpu_split` /
`gpu_full` profiles are specified but were not installed or validated in this
release; they are not required for the validated CPU-only profile. The
`qwen3:4b` calibration evidence is preserved for transparency and is not a
selected model. The optional `py_trees_ros` package was unavailable without
administrator installation; the implemented thin custom `rclpy` adapter is used
instead.

## Media, generated evidence, and attribution

- Simulation screenshots/GIFs and calibration panels were generated by this
  repository's scripts from the pinned MuJoCo Menagerie Franka Panda scene and
  MuJoCo EGL/llvmpipe rendering.
- Perception and scene-understanding figures were generated from genuine saved
  outputs of the pinned local Grounding DINO Tiny and SAM 2.1 Hiera Tiny models
  and recorded simulator RGB-D observations. No predictions were manually
  edited or fabricated.
- Motion, safety, manipulation-skill, symbolic-planning, and scene-graph
  figures were generated from recorded validation evidence as described in
  [`media/README.md`](media/README.md).

## Trademarks and endorsement

Franka Emika, MuJoCo, ROS 2, NVIDIA, PyTorch, Hugging Face, Qwen, Ollama, and
other names are trademarks or project names of their respective owners. Use of
these names identifies the technologies used and does not imply endorsement or
affiliation.

## Reproducing the audit

The Python license columns were checked locally with
`importlib.metadata.metadata(name)` for the installed packages; model-card and
repository licenses were checked from the official sources linked above. To
re-fetch pinned assets with their license files and local model snapshots, run:

```bash
./scripts/fetch_assets.sh
./scripts/download_models.sh
```

Both scripts write only to gitignored directories. The project does not
redistribute these downloads.
