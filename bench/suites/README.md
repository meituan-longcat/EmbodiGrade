# EmbodiGrade · Zero-Shot task packages

The Newton benchmark contains 110 tasks. Each task includes the instruction, configuration, scoring rubric and a frozen USDZ scene with its robot and objects. Some tasks also include reference images.

| Suite | Directory and CLI name | Tasks |
| --- | --- | ---: |
| Basic Skills 60 | `basic_skills_60` | 60 |
| Real TableTop manipulation 50 | `real_tabletop_manipulation_50` | 50 |

## Download and install

Use the [task suites on Hugging Face](https://huggingface.co/datasets/meituan-longcat/EmbodiGrade/tree/main/bench/suites) that match your evaluator revision. Task discovery executes each task’s `tests/rubrics.py`. Only install a trusted package.

Run the following commands in Bash from a fresh `master` checkout with the Hugging Face CLI installed. If access requires authentication, run `hf auth login` first. Download outside the checkout to preserve this guide. If you already have the package, set `HF_ROOT` to the directory containing `bench/` and skip the download.

```bash
HF_ROOT="$HOME/EmbodiGrade-data"
hf download meituan-longcat/EmbodiGrade --repo-type dataset --include "bench/suites/*" --local-dir "$HF_ROOT"
SUITES_ROOT="$HF_ROOT/bench/suites"
cp -R "$SUITES_ROOT"/{LICENSE,DATA_LICENSE.md,LICENSES,basic_skills_60,real_tabletop_manipulation_50} bench/suites/
```

Each scene includes its runtime assets. Keep the task directories intact.

```text
bench/suites/
├── README.md
├── LICENSE
├── DATA_LICENSE.md
├── LICENSES/
├── basic_skills_60/
│   └── 01_place_sponge_on_cutting_board/
│       ├── task.toml
│       ├── instruction.md
│       ├── environment/scene.usdz
│       └── tests/
│           ├── rubrics.py
│           └── test.sh
└── real_tabletop_manipulation_50/
    └── 01_pack_and_close_box/
        ├── task.toml
        ├── instruction.md
        ├── environment/scene.usdz
        ├── tests/
        └── resources/                 # When a task provides reference images
```

## Task IDs

Each suite numbers its tasks from `01` in evaluation order. The directory name matches `[task].id` in `task.toml` and `task_item_id` in the results. Use the suite name and task ID together when comparing results. The numeric prefix is one greater than the CLI index.

| Suite | Task ID | CLI selection |
| --- | --- | --- |
| Basic Skills 60 | `30_close_dish_cabinet_door` | `--task-items 29` |
| Real TableTop manipulation 50 | `08_organize_tools_and_parts` | `--task-items 7` |

Install the full suite in a clean directory when upgrading. Mixing old and new task folders can duplicate indices.

## Check the installation

After installing the Newton environment as described in the repository README, run both commands from the checkout root.

```bash
.venv-zeroshot/bin/python -m tools.eval tasks --task basic_skills_60 --split eval
.venv-zeroshot/bin/python -m tools.eval tasks --task real_tabletop_manipulation_50 --split eval
```

Expect 60 and 50 tasks respectively. Use the zero-based `task_item_index` values with `--task-items`. These commands check discovery without starting an episode or contacting a model.

The evaluator checks embedded behavior scripts against `bench/core/behavior.sha256` in the code checkout. If a hash fails, check the code and task release versions and obtain a matching copy. Keep the reviewed allowlist intact. To reproduce a run, record both revisions and preserve the complete task package.

## License and attribution

Keep the task release's `LICENSE`, `DATA_LICENSE.md` and `LICENSES/` together. The MIT grant covers the original material identified in the package. Each scene can contain third-party works with separate terms.

Use the directory name of a task, such as `08_organize_tools_and_parts`, to locate its records in the package.

| File under `LICENSES/` | What it identifies |
| --- | --- |
| `ASSET_CREDITS.csv` | Object identifiers and source fields from the scene metadata |
| `ROOM_CREDITS.csv` | Task-to-room mappings and available source labels |
| `ASSET_NOTICES.csv` | Individual object and shader notices |
| `PALATIAL_MESHES.csv` | Additional mesh matches with Palatial identifiers |
| `factory-acknowledgments.txt` and `factory-license.txt` | Factory M16 nut attribution and BSD-3-Clause terms for Real TableTop manipulation task 08 |

Consult `DATA_LICENSE.md` for the scope of each source, including [GRScenes](https://huggingface.co/datasets/InternRobotics/GRScenes) and [Genie Sim Assets](https://huggingface.co/datasets/agibot-world/GenieSimAssets). Check the applicable permissions before redistributing scenes or reference images.
