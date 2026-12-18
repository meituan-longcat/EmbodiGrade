# Third-party notices · Zero-Shot

The [MIT License](LICENSE) covers EmbodiGrade's original software. Keep upstream license files, copyright notices and modification records with the components they cover.

[License texts](LICENSES/) · [Task package guide](bench/suites/README.md) · [Acknowledgements](ACKNOWLEDGEMENTS.md)

## Scope

These notices identify the code and integrations in this branch. Each [task package](bench/suites/README.md#license-and-attribution) carries its own asset terms and attribution records. A scene can embed several works with different licenses. Consult the package records before sharing a scene, texture or reference image.

## Simulation code and engine patch

This repository distributes [a patch](tools/installation/engine.patch) containing source excerpts, modifications and additions. The [installer](tools/installation/install.sh) applies it to engine packages installed separately in the local environment. The following upstream files carry [Apache-2.0](LICENSES/Apache-2.0.txt) notices, with additional credits below.

| Upstream source and license | Attribution | Changes in the patch |
| --- | --- | --- |
| [Newton 1.8.0](https://github.com/newton-physics/newton/blob/v1.8.0/LICENSE.md) | Copyright (c) 2025, 2026 The Newton Developers | Contact materials, collision detection, solver coupling, USD mesh loading and associated checks |
| [MuJoCo Warp 3.17.0](https://github.com/google-deepmind/mujoco_warp/blob/v3.17.0/LICENSE) | Copyright 2025, 2026 The Newton Developers. [Project contributors](LICENSES/MuJoCo-Warp-AUTHORS.txt) include Google LLC and NVIDIA Corporation. | Contact-pair indexing and convex and flexible collision handling |
| [NVIDIA Warp 1.18.0](https://github.com/NVIDIA/warp/blob/v1.18.0/LICENSE.md) | Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved. | Relative coordinates and scale-dependent tolerances in triangle intersection tests |
| [Newton Neural at 64911417](https://github.com/newton-physics/newton-neural/blob/64911417bcb9b3fcd5105087c52ba47da4ac3733/LICENSE.md) | Copyright (c) 2026 The Newton Developers | Particle displacement initialization in the NeDO solver |

Two patched files include additional MIT-licensed work.

- Newton's [multi-contact module](https://github.com/newton-physics/newton/blob/v1.8.0/newton/_src/geometry/multicontact.py) credits Jitter Physics 2. Copyright (c) Thorben Linneweber and contributors. [MIT notice](LICENSES/Jitter-Physics-2-MIT.txt).
- Warp's [triangle intersection routine](https://github.com/NVIDIA/warp/blob/v1.18.0/warp/native/intersect_tri.h) includes code by Tomas Akenine-Möller. Copyright 2020 Tomas Akenine-Möller. [MIT notice](LICENSES/Warp-Moller-MIT.txt).

## Materials and geometry

The [materials notice](sim/objects/materials/NOTICE) records the source files, adaptations and Apache-2.0 and MIT terms. The upstream notices below describe the full upstream projects. Only the indicated portions are referenced here.

- [RoboSimStudio at ba3650c4](https://github.com/robosimstudio/robosimstudio/tree/ba3650c4669fffabb7bd52802f4fdf6cdc66cb19), Apache-2.0. Copyright 2026 Kaiyuan Chen. Material presets and behavior were adapted for Newton. [Upstream notice](LICENSES/RoboSimStudio-NOTICE.txt).
- [Alloy at 732a653b](https://github.com/argonrobotics-ai/alloy/tree/732a653b06af041c4d5624912fc5be6028192748), Apache-2.0. Copyright 2026 The Alloy Authors. Water physics and liquid appearance parameters were adapted for the material library. [Upstream notice](LICENSES/Alloy-NOTICE.txt).
- [ipc-toolkit 1.6.0](https://github.com/ipc-sim/ipc-toolkit/blob/v1.6.0/LICENSE), [MIT](LICENSES/IPC-Toolkit-MIT.txt). Copyright (c) 2020–2025 Zachary Ferguson. The tape model follows the adhesive traction law used by RoboSimStudio.
- [RoboWild](https://github.com/xlang-ai/RoboWild/blob/main/LICENSE), Apache-2.0. [Geometry utilities](sim/utils/geometry.py) adapt the oriented-box fitting and intersection routines.

## Separately installed tools

[Agent setup](tools/installation/prepare_harness.py) prepares the runtimes selected in the [runtime manifest](tools/agent/core/sandbox.py). The source tree includes the integration code. SDK packages, CLI binaries and their bundled components are installed separately and retain their own terms.

| Integration | SDK | Runtime |
| --- | --- | --- |
| Codex | [openai-codex 0.171.0](https://pypi.org/project/openai-codex/0.171.0/) | [Codex CLI 0.171.0](https://pypi.org/project/openai-codex-cli-bin/0.171.0/), [Apache-2.0](https://github.com/openai/codex/blob/main/LICENSE) |
| Claude Code | [Claude Agent SDK 0.2.187](https://pypi.org/project/claude-agent-sdk/0.2.187/), [MIT](https://github.com/anthropics/claude-agent-sdk-python/blob/main/LICENSE) | [Claude Code 2.1.112](https://github.com/anthropics/claude-code/blob/main/LICENSE.md) is subject to Anthropic's terms. [Node.js 22.22.2](https://github.com/nodejs/node/blob/v22.22.2/LICENSE) includes its own third-party notices. |
| DeepSeek Harness | [deepseek-harness-sdk 0.2.2rc2](https://pypi.org/project/deepseek-harness-sdk/0.2.2rc2/) | [Runtime 0.2.2rc2](https://pypi.org/project/deepseek-harness-runtime-bin/0.2.2rc2/), [MIT](https://github.com/deepseek-ai/deepseek-harness/blob/master/LICENSE) |
| Antigravity | [google-antigravity 0.1.24](https://pypi.org/project/google-antigravity/0.1.24/), [Apache-2.0 SDK](https://github.com/Google-Antigravity/antigravity-sdk-python/blob/main/LICENSE) | The SDK wheel supplies the local harness executable. |

Other separately installed components include [cuRobo](https://github.com/NVlabs/curobo/blob/42498cf4e7d0d6fbd4ef9fbcec1243c00c888a83/LICENSE) (Apache-2.0) and [OVRTX](https://github.com/NVIDIA-Omniverse/ovrtx/blob/main/LICENSE) (NVIDIA Software License Agreement). Provider services are subject to their respective terms.

[Topoly 1.1.0](https://pypi.org/project/topoly/1.1.0/) is an installation dependency. Its PyPI classifier mentions noncommercial use, while the [versioned license page](https://topoly.cent.uw.edu.pl/v1.1.0/license.html) and Linux wheel include BSD three-clause terms. Confirm the applicable terms with the publisher before commercial use or redistribution.
