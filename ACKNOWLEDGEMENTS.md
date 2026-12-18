# Acknowledgements

The Zero-Shot benchmark brings together the people who designed the tasks, built and calibrated scenes, developed the simulator, and reviewed recordings and scoring rules. We thank the EmbodiGrade contributors for that work.

## Simulation and manipulation

| Project | Contribution |
| --- | --- |
| [Newton](https://github.com/newton-physics/newton), [Newton Neural](https://github.com/newton-physics/newton-neural), [Warp](https://github.com/NVIDIA/warp), [MuJoCo](https://github.com/google-deepmind/mujoco) and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) | Physics simulation, GPU kernels and contact solvers |
| [OpenUSD](https://openusd.org/), NVIDIA OVRTX, [cuRobo](https://github.com/NVlabs/curobo) and [I2RT Robotics](https://github.com/i2rt-robotics/i2rt) | Scene description, rendering, motion planning and the YAM robot |
| [RoboSimStudio](https://github.com/robosimstudio/robosimstudio), [IPC Toolkit](https://github.com/ipc-sim/ipc-toolkit) and [Alloy](https://github.com/argonrobotics-ai/alloy) | Material presets, adhesive contact and liquid behavior |
| [RoboWild](https://github.com/xlang-ai/RoboWild) | Geometry routines for oriented boxes |

## Tasks, assets and tools

We thank the creators of the rooms, objects, textures and reference images used in the benchmark. Our source inventory includes [GRScenes from GRUtopia](https://huggingface.co/datasets/InternRobotics/GRScenes), [Genie Sim Assets](https://huggingface.co/datasets/agibot-world/GenieSimAssets), [RoboWild](https://huggingface.co/datasets/xlangai/RoboWild), [NVIDIA SimReady](https://huggingface.co/datasets/nvidia/simready-assets) and the [Palatial NV Asset Library](https://huggingface.co/datasets/PalatialSim/palatial-nv-asset-library). The [task guide](bench/suites/README.md#license-and-attribution) points to the per-task records. Acknowledgement of a collection does not establish the source of every item.

We also thank the maintainers of the numerical, geometry, data and visualization libraries in [the project dependencies](pyproject.toml) and [lockfile](uv.lock), and the teams behind the Codex, Claude Code, DeepSeek Harness and Antigravity integrations.

## Citing this work

Use [CITATION.cff](CITATION.cff) for the software. Identify the task bundle, Git commit, harness and model used in your study. Cite relevant upstream methods and data sources directly. See [third-party notices](THIRD_PARTY_NOTICES.md) for source-specific rights and attribution.
