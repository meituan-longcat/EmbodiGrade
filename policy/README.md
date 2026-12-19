# Few-Shot training

The training entry selects K demonstrations per task from Dual-YAM simulation or ARX X5 recordings. Sampling seed and training seed are independent. K controls the number of demonstrations and the native action horizon controls the policy's prediction sequence.

The model directories contain their own training, serving and native
implementation. [`common/`](common/) provides shared data selection and
training launch. [`configs/`](configs/) holds the benchmark-wide training
registry and [sampling defaults](configs/dual_yam_selection.toml). Each
model keeps its settings and recipes with its `train.sh` and `serve.sh` entries.

Install the [shared Few-Shot environment](../README.md#installation) from [`policy/uv.lock`](uv.lock). It runs the evaluator, demonstration selector and launch planners. Each model has its own `pyproject.toml` and `uv.lock` for native training and serving. From the repository root, use the locked install command in the model guide, including its Python version, dependency groups and system library requirements.

For Pi05, the entry below installs its native environment for conversion, normalization, training and serving.

```bash
bash policy/Pi_05/train.sh install
```

Supply the base checkpoint, processor and tokenizer required by your policy. The project distributes no model weights. See the [policy-specific source terms](../THIRD_PARTY_NOTICES.md#policy-packages) and the terms accompanying the model files you obtain.

Follow the [resource guide](../datasets/README.md) to install the LeRobot v2.1 training and evaluation exports. See the [Pi05 model guide](Pi_05/README.md) for required weights, runtime assets and deployment.

The model-level `pyproject.toml` and `uv.lock` are the user-facing install inputs. Some packages under `runtime/` need their own `pyproject.toml` so uv can build them as local dependencies. The model install resolves them automatically. The [model registry](configs/models.json) records training and serving source revisions separately, along with E3 bundle paths and manifest digests.

## Select the demonstrations

| Robot | Training root | Evaluation root | Demonstrations per task | Training episodes | Held-out episodes |
| --- | --- | --- | ---: | ---: | ---: |
| Dual-YAM | `datasets/sim/train` | `datasets/sim/eval` | 10 | 950 | 740 |
| ARX X5 | `datasets/real/train` | `datasets/real/eval` | 5 | 210 | 620 |

Run the selector from the checkout root. It defaults to Dual-YAM. Use the following command for the full ARX X5 selection, or pass both roots explicitly to select from another location.

```bash
TRAIN_ROOT=datasets/real/train
EVAL_ROOT=datasets/real/eval
SELECTION=work_dirs/arx-x5/selection.json
.venv-few-shot/bin/python -m policy.common.prepare_data \
  --train-root "$TRAIN_ROOT" --eval-root "$EVAL_ROOT" --output "$SELECTION"
```

For ARX X5, selection checks all four evaluation categories together and preserves their original episode indices. Expect 42 training tasks and 77,231 frames. Keep the selection, conversion and run directory together. The training recipe reads the robot from the selection. G05 prepares the complete export directly from the training root. For evaluation, select a single [recording category](../eval/README.md#arx-x5-open-loop) and use the statistics from your own checkpoint.

Supply separate JSONL lineage files where the prepared files have renumbered IDs. Each row has `episode_index`, a globally scoped original `source_id`, and optionally a canonical `task_id`. Use the same original source namespace for both sets. A legacy original dataset and episode pair or a capture UUID can be expressed as an opaque ID.

```json
{"episode_index":24,"source_id":"capture:01JAGM9H5PAMY5BQJ4TTQY5KD2"}
```

```bash
.venv-few-shot/bin/python -m policy.common.prepare_data \
  --train-root "$TRAIN_ROOT" --eval-root "$EVAL_ROOT" \
  --train-lineage "$TRAIN_LINEAGE" --eval-lineage "$EVAL_LINEAGE" \
  --sampling-seed 0 --output "$SELECTION"
```

The selector compares source IDs and joint trajectory fingerprints across the complete splits before sampling. Fingerprints use the 14D state and action sequences with canonical float32 bytes. They remain stable when episode IDs, frame indexes or prompts are changed. Without lineage files, existing source IDs are used when present and otherwise the fingerprint provides the identity. With an explicit task ID, multiple prompt variants can share a sample quota. The default groups by the active prompt in each episode. The simulation export uses 95 prompts out of 97 declared tasks and gives 950 episodes at K=10. The selection can be checked and reproduced without starting a GPU job.

## Convert and normalize

Use a fresh run directory on storage with room for the selected materialized Parquet and videos. The converter receives a temporary read-only view of the selected data and writes its own native packing. Normalization reads the entire converted training selection, including its last partial batch.

```bash
bash policy/Pi_05/train.sh convert \
  --train-root "$TRAIN_ROOT" --manifest "$SELECTION" \
  --run-dir "$RUN_DIR"
```

The converter cross-checks the original episode indexes and prompts in the native output. Its receipt links the selection, output and normalization artifacts by hash.

## Train and resume

Resume with the original Git revision, launch arguments, recipe and configuration. The native launcher compares file digests against the saved plan. Even a change to a diagnostic message can change the entry point digest.

Set `OPENPI_ASSETS` to the native asset root containing the PaliGemma tokenizer. Set `INITIAL_WEIGHTS` to the actual initial parameters and `INITIAL_WEIGHTS_ID` to their immutable artifact identity or digest. Provide the GPU list explicitly. Add `--plan` to validate and display the command without starting optimization.

```bash
bash policy/Pi_05/train.sh optimize \
  --manifest "$SELECTION" --run-dir "$RUN_DIR" \
  --openpi-assets "$OPENPI_ASSETS" --initial-weights "$INITIAL_WEIGHTS" \
  --initial-weights-id "$INITIAL_WEIGHTS_ID" --gpus "$TRAIN_GPUS"
```

To resume, repeat the command with `--resume`. Keep the selection, normalization data, optimizer settings, GPU list and original weight identity. The recorded plan must match the saved plan. Keep checkpoints and outputs in the run directory.

The reference uses eight data-parallel replicas with micro batch 32, FSDP 1 and accumulation 1 for global batch 256. It retains the 24,510-update training budget, with epoch checkpoints every 2,451 updates and E3 at 7,353 updates. Native action horizon is 50. The schedule uses warmup 1,000, peak learning rate (2.5×10^{-5}), decay duration 30,000 and end rate (2.5×10^{-6}). Training seed is 0. A reduced-GPU smoke test uses a separate config and run directory. Choose a global batch divisible by the number of visible devices and set the matching FSDP group and data-parallel replica counts. To save a single validation update, add `--stop-after-updates 1`. The native trainer keeps the configured optimizer schedule, saves the validation step and records it separately from formal completion.

For deployment, select the desired saved step, keep its parameters and the matching `normalization/dual_yam` files together, and use the native Pi05 deployment configuration with `dual_yam`, joint actions and the three cameras listed in the reference config. Follow the [deployment example](../README.md#deploy-a-policy) to start the server and connect the evaluator.

Pi05 restores the sampler at the saved optimizer step. Resume requires the original `training_plan.json` with `exact_resume_sampler` enabled, `training_config.json` and a restorable checkpoint. Use a new run directory for older plans without this information.

## Model packages

Use each model guide for its environment, data format, training command and
serving options. Keep base weights, historical E3 checkpoints and generated
training outputs outside Git. A shared distribution root can provide
`models/<model>/e3/` with the native file layout, normalization and deployment
files described in the model guide.

Start with each model's `train.sh` and `serve.sh`. Its guide lists
the required environment, data and weights.

| Model | Package |
| --- | --- |
| Pi05 | [Pi_05](Pi_05/README.md) |
| Pi0 | [Pi_0](Pi_0/README.md) |
| GR00T N1.7 | [GR00T_N17](GR00T_N17/README.md) |
| Hy Embodied 0.5 VLA | [Hy_Embodied_05_VLA](Hy_Embodied_05_VLA/README.md) |
| LingBot-VLA | [LingBot_VLA](LingBot_VLA/README.md) |
| OpenWAM | [OpenWAM](OpenWAM/README.md) |
| StarVLA | [StarVLA](StarVLA/README.md) |
| VPP2 | [VPP2](VPP2/README.md) |
| Xiaomi Robotics 1 | [Xiaomi_Robotics_1](Xiaomi_Robotics_1/README.md) |
| InternVLA-A1.5 | [InternVLA_A1_5](InternVLA_A1_5/README.md) |
| G05 | [G05](G05/README.md) |

## Historical SIM SFT models

The reference Dual-YAM simulation runs used 950 demonstrations and 627,702 frames. The [training registry](configs/sim_sft_models.json) records each trainer, action layout, optimizer budget, E1–E3 checkpoint names and the SHA-256 digests of the archived training configurations. It records completed optimizer updates separately from checkpoint filenames. Pi0 and Hy-VLA name checkpoints using zero-based update indexes. OpenWAM names them using microsteps.

| Model | Native training inputs and release route | E1 / E2 / E3 optimizer updates |
| --- | --- | --- |
| Pi_0 | OpenPI JAX Pi0, joint LeRobot export and statistics, PaliGemma assets, base parameters and the archived FSDP group 2 configuration. | 2,451 / 4,902 / 7,353 |
| Pi_05 | OpenPI JAX Pi05 using the converter and trainer above. | 2,451 / 4,902 / 7,353 |
| InternVLA_A1_5 | InternVLA-A1.5, joint LeRobot export, base model and video/VQA assets. Use the archived native data adapter and train config with frozen WAN DiT and learnable tokens. | 1,226 / 2,452 / 3,678 |
| GR00T_N17 | GR00T-N1.7, joint LeRobot export and Cosmos assets. Use the archived native trainer configuration with a 16-frame training action window, model horizon 40 and DeepSpeed stage 2. | 959 / 1,918 / 2,877 |
| Xiaomi_Robotics_1 | XR-1 Mibot/Lightning on EE16 data with the archived quaternion reframe, Qwen processor and statistics. The model entry includes the exact-epoch overlay and final 156-frame tail. | 2,452 / 4,904 / 7,356 |
| LingBot_VLA | LingBot-VLA RGB-v4b configuration, joint data, base model, Qwen tokenizer, robot mapping and training statistics. The included recipe calls the native PyTorch trainer. | 2,451 / 4,902 / 7,353 |
| G05 | G05 Hydra configuration, 14D joint data and native statistics. See the [G05 guide](G05/README.md) for the archived training command and source terms. | 4,904 / 9,808 / 14,712 |
| Hy_Embodied_05_VLA | Hy-VLA training overlay, UMI base and VLM backbone, HDF5 EE16 input and its mean/std file. The included recipe starts the archived cold-initialization configuration. | 4,904 / 9,808 / 14,712 |
| StarVLA | StarVLA Accelerate overlay, Qwen3-VL base and joint LeRobot modality data. The included recipe preserves the launch-time accumulation override of 2 and the 14,712-update run. The archived resolved config also records a trainer accumulation field of 1. | 4,904 / 9,808 / 14,712 |
| OpenWAM | OpenWAM Torch/DeepSpeed, EE16 full-command data, the matching normalization statistics, official foundation weights and the bundled training adapter. | 2,449 / 4,898 / 7,347 |
| VPP2 | VPP2 uses EE16 video data, a text cache and initial video and action weights. The 32-GPU recipe starts fresh by default. For a full checkpoint, see [Resume a training run](VPP2/README.md#resume-a-training-run). | 2,180 / 4,360 / 6,540 |

The archived GR00T, InternVLA, Pi0, Pi05 and XR-1 provenance records a source revision with local changes. The model guides and notices identify the bundled runtimes and known archive differences. The archived configuration hashes verify provenance, and the runtime receives a portable copy whose filesystem fields you supply. The [model registry](configs/) records historical recipes and checkpoint identities. Packaged model guides list the source, data and weight inputs for their release paths.

### Prepare native data

Select the episodes using the same `policy.common.prepare_data` entry. Run the model's native converter against that selection and compute statistics from the converted training data. For WAM or EE policies preserve the native action frame and gripper convention when converting. The model-specific data formats listed above refer to the native trainer inputs.

[LingBot RGB](LingBot_VLA/README.md) and [StarVLA](StarVLA/README.md) include their native YAML and prepare a compact training export from the selected episodes. Use `--copy-videos` for a self-contained copy. [G05](G05/README.md) uses a dedicated path to verify the full export and official initializers before rebuilding its cache and statistics. [VPP2](VPP2/README.md) requires the original EE16 stream and Wan assets to prepare the text cache.

For recipes launched through `policy.common.native`, the converter or preparation pipeline supplies a receipt beside the converted data. `dataset_path` is relative to that receipt. Record the selected episode and frame counts at source before model-specific packing or windowing. Set `dataset_id` to an immutable identity from the converter or artifact store. The launcher checks the selection hash, model, counts and data path against the receipt. The conversion pipeline is responsible for validating the contents it attests.

```json
{
  "schema": "embodigrade-native-training-data/1",
  "model": "LingBot_VLA",
  "dataset_id": "lingbot-conversion:immutable-artifact-id",
  "dataset_path": "converted-data",
  "selection_sha256": "<SHA-256 of the selection manifest>",
  "episodes": 950,
  "frames": 627702
}
```

### Use a custom native launch plan

Use `--describe` to find the package entry points. Add `--native-details` to inspect native files and archived configuration hashes. For a custom plan, use the model ID from the training registry. Each native trainer has its own Python environment, configuration, initial weights and auxiliary assets. Set `NATIVE_ROOT` to the model's bundled runtime directory listed in its guide.

```bash
python -m policy.common.native --model LingBot_VLA --describe

python -m policy.common.native --model LingBot_VLA --plan \
  --manifest "$SELECTION" --dataset-receipt "$DATA_RECEIPT" \
  --native-root "$NATIVE_ROOT" --native-python "$NATIVE_PYTHON" \
  --runtime-id "$RUNTIME_ID" --weights-id "$INITIAL_WEIGHTS_ID" \
  --bind "config=$NATIVE_CONFIG" --bind "dataset=$NATIVE_DATA" \
  --bind "weights=$INITIAL_WEIGHTS" --bind "tokenizer=$TOKENIZER" \
  --bind "robot_config=$ROBOT_CONFIG" --bind "normalization=$NORMALIZATION" \
  --gpus "$TRAIN_GPUS" --run-dir "$RUN_DIR"
```

Use `--execute` to launch the validated command. The launcher records configuration and code-entry hashes, data and weights IDs, the expanded command and rank assignments. Trainer output goes under `$RUN_DIR/output`. Provide the same shared run directory, node count, native recipe and data on every node in a multi-node run. Set `--node-rank`, `--master-addr` and `--master-port` for the assigned launch. A new native invocation uses a fresh run directory. To resume an existing run through this entry, the external recipe must supply the trainer's native `resume_argv` and the saved plan must match.

The Hy recipe additionally binds `normalization` and `backbone` and reads its Hydra file by directory and configuration name. The StarVLA recipe uses the [prepared dataset root](StarVLA/README.md#prepare-the-training-view) and the native `robodojo_arx_x5_h50_q99` mapping. The VPP2 launcher binds `metadata`, `normalization`, `action_init` and `accelerate_config`. It adds `initial_state` only for full checkpoint recovery (`VPP2_INITIAL_STATE`) or ARX X5 weight initialization (`VPP2_REAL_INIT`). Rebind any extra path-bearing fields in the supplied native config, for example the VPP2 text cache and the Hy-VLA runtime library.

To supply a custom recipe, pass `--recipe` with a local JSON file using the same schema as the [LingBot recipe](LingBot_VLA/recipe.json). Use an entry path relative to the runtime root. The file sets `model`, `runner`, `entry` and native `argv`. It may set `cwd`, `launcher_argv` for TorchRun or Accelerate, `env`, and `resume_argv` if the trainer supports resume. Each argument is a single string. Placeholders `{config}`, `{dataset}`, `{weights}` and `{output}` bind the native inputs and destination. Named `--bind` inputs supply other paths. Multi-node recipes use `{nodes}`, `{node_rank}`, `{master_addr}` and `{master_port}`; `{gpu_count}` is local and `{world_size}` is the total. Use the archived native command as the reference for fields such as dataset adapters, scheduler, checkpoint cadence and resume behavior.
