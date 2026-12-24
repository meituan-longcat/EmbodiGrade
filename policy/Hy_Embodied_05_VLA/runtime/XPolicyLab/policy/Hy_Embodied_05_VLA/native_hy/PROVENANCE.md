# Hy native source used for Dual-YAM simulation

Upstream is [Tencent-Hunyuan/Hy-Embodied-0.5-VLA](https://github.com/Tencent-Hunyuan/Hy-Embodied-0.5-VLA) at `af57e7507ec5964b52fdf6296741e553cbcd3288`. `LICENSE`, `README.md` and `pyproject.toml` retain their upstream bytes.

The archived evaluation source has SHA-256 `739fcccb7944efcab411e6d86fbe4ab119599e35a7b2b5a0f901f86e231a6d54`. The fine-tuning source archive for the corrected prompts has SHA-256 `eb97980078bd120a6a7ecec878c39ebc09ef9624f8501a33205665fbe0fb11ac`.

The archived [source manifest](../../../configs/eva_sim/hy_source_sha256.json) lists 36 files under `hy_vla/` and `robotwin_eval/`. The bundled source matches 35 of those hashes. The exception is [action_eef_contract.py](hy_vla/data/action_eef_contract.py), which also accepts the public `dual_yam_sim` dataset identifier when checking the native simulation contract.

XPolicyLab adapts the upstream trainer, dataset readers, base configuration and Dual-YAM end-effector settings and helpers. The Hy simulation adapter uses `robotwin_eval` for coordinate transforms, observation handling and pose blending.

Install from the repository root with `uv sync --project policy/Hy_Embodied_05_VLA --locked`. See the upstream commit above for the original launch scripts and example assets.
