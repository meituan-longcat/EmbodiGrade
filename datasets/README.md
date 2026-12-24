# EmbodiGrade · Few-Shot data

The [recordings](https://huggingface.co/datasets/meituan-longcat/EmbodiGrade/tree/main/datasets) provide training demonstrations and held-out episodes in LeRobot format. The [scene assets](https://huggingface.co/datasets/meituan-longcat/EmbodiGrade/tree/main/assets) support closed-loop simulation. Obtain model weights separately.

## Download and install

Install the recordings into `datasets/` in a fresh `few-shot` checkout. Use `sim/` for Dual-YAM or `real/` for ARX X5. During training, point the selector at the matching `train/` and `eval/` roots. For ARX X5 open-loop evaluation, select one category under `real/eval/`.

```text
datasets/
├── README.md
├── LICENSE
├── DATA_LICENSE.md
├── LICENSES/
├── sim/
│   ├── train/
│   └── eval/
└── real/
    ├── train/
    └── eval/
        ├── action_direction/
        ├── action_leftright/
        ├── object/
        └── position/
```

Keep `data/`, `meta/` and `videos/` together in every split. Each real evaluation category has its own copy of this structure.

Run the following commands in Bash from the repository root with the Hugging Face CLI installed. If access requires authentication, run `hf auth login` first. If you already have the package, set `HF_ROOT` to the directory containing `datasets/` and skip the download.

```bash
HF_ROOT="$HOME/EmbodiGrade-data"
hf download meituan-longcat/EmbodiGrade --repo-type dataset --include "datasets/*" --local-dir "$HF_ROOT"
DATA_ROOT="$HF_ROOT/datasets"
cp -R "$DATA_ROOT"/{LICENSE,DATA_LICENSE.md,LICENSES,sim,real} datasets/
```

For closed-loop simulation, also [install the scene assets](#scene-assets-and-checkpoints).

## Simulation splits

The Dual-YAM recordings use LeRobot v2.1 at 30 Hz. Each frame pairs the robot state and action with three synchronized camera views (overhead, left wrist and right wrist). The table counts each time step once across all three views.

| Split | Episodes | Frames | Purpose |
| --- | ---: | ---: | --- |
| `datasets/sim/train/` | 950 | 627,702 | Supervised fine-tuning with 10 demonstrations per task |
| `datasets/sim/eval/` | 740 | 334,664 | Overlap checks and open-loop evaluation |

**Why 95 training tasks?** In `datasets/sim/train/meta/`, `tasks.jsonl` lists 97 prompts. The recordings in `episodes.jsonl` cover 95 of them, with 10 episodes each. Count the distinct prompts in the episode list to reproduce the training task count.

When selecting demonstrations, pass the full split paths to `--train-root` and `--eval-root` so the selector can check for overlap. Compute normalization statistics from the selected training episodes only. For [open-loop evaluation](../README.md#open-loop-evaluation), pass the held-out split to `--dataset`.

## Real-robot splits

| Split | Episodes | Purpose |
| --- | ---: | --- |
| `datasets/real/train/` | 210 | ARX X5 demonstrations for training |
| `datasets/real/eval/<category>/` | 620 | Held-out ARX X5 recordings across all four categories combined |

## Scene assets and checkpoints

Use the same external download directory for the closed-loop scene pack. Copy only the runtime assets and their licenses to preserve the documentation images.

```bash
HF_ROOT="$HOME/EmbodiGrade-data"
hf download meituan-longcat/EmbodiGrade --repo-type dataset --include "assets/*" --local-dir "$HF_ROOT"
cp -R "$HF_ROOT"/assets/{DATA_LICENSE.md,LICENSES,environments,objects,robots} assets/
```

Keep `assets/DATA_LICENSE.md` and `assets/LICENSES/` with the pack. Supply your own trained checkpoint or a compatible export under its original terms.

| Repository path | Contents |
| --- | --- |
| `assets/environments/` | Closed-loop backgrounds and table materials |
| `assets/objects/` | Closed-loop task objects |
| `assets/robots/` | Closed-loop robot models |
| `models/<model>/e3/` (optional) | Locally supplied reference checkpoint with its original `artifact-manifest.json`, normalization and deployment files |

The simulator checks the assets required by the selected tasks. The Factory M16 nut is required for 20 task items across 15 scenes. You can run the other items without it.

Use [explicit checkpoint arguments](../eval/README.md#serve-a-dual-yam-policy) for your own export. If you already have an authorized E3 bundle, preserve its model terms. The policy launcher `serve.sh --e3` reads `models/<model>/e3/` by default. Pass `--models-root DIR` to use another parent directory. See `policy/README.md` in the code checkout for training inputs and `eval/README.md` for checkpoint requirements.

## License and attribution

The recording package contains 2,520 episodes. See `datasets/LICENSE` and `datasets/DATA_LICENSE.md` for the scope of the MIT grant on original contributions. The inventory in `datasets/LICENSES/RECORDINGS.md` maps split names to episode ranges and video counts. Keep these files with the recordings. Third-party material visible in a recording retains its own terms.

For closed-loop scenes, check `assets/DATA_LICENSE.md` and `assets/LICENSES/ASSET_CREDITS.csv`. Use the exact zero-based index in `task_item_indices` and the corresponding `asset_path`. The `resolution` field distinguishes default registry entries from explicit paths. For example, item `1658` selects a variant of the Genie Sim glue carton through an explicit path.

Use `assets/LICENSES/PALATIAL_MESHES.csv` for additional mesh matches. For the Factory M16 nut, keep `assets/LICENSES/factory-acknowledgments.txt` and `assets/LICENSES/factory-license.txt` with the asset. These files contain the Factory attribution and BSD-3-Clause terms.
