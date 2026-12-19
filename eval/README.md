# Few-Shot policy deployment

Install the [shared evaluator environment](../README.md#installation) using [`policy/uv.lock`](../policy/uv.lock). Install each policy server in the model environment documented under [`policy/`](../policy/README.md#model-packages).

Follow the [resource guide](../datasets/README.md) for external inputs. Open loop reads `datasets/sim/eval/` by default. Closed loop needs the selected scene assets under `assets/`.

The EmbodiGrade evaluator exchanges observations and actions with an OpenPI or XPolicyLab policy over WebSocket. The model packages provide their own policy adapters. Each model packages its XPolicyLab serving code under `policy/<model>/runtime/`. Historical reproduction for other profiles may need the original runtime overlays recorded in [the training registry](../policy/configs/sim_sft_models.json). Use the actual model checkpoint and matching normalization statistics.

For ARX X5 recordings, follow the [real open-loop guide](#arx-x5-open-loop). The simulation profiles below use Dual-YAM checkpoints.

## Model protocols

Closed-loop steps set the maximum number of actions the simulator executes before requesting the next prediction. Open-loop return steps are the size of the full chunk the policy sends. The native open-loop evaluator consumes at most 10 steps from each response and uses the next expert observation for the next request. A joint vector carries six joint angles and one gripper value per arm. An `ee` vector carries position, a quaternion in `wxyz` order and one gripper value per arm in that arm's base frame at the Dual-YAM TCP.

| Model name | Action space and width | Closed-loop execution steps | Open-loop return steps | Historical E3 optimizer step |
| --- | --- | ---: | ---: | ---: |
| `G05` | `joint`, 14 | 16 | 16 | 14,712 |
| `GR00T_N17` | `joint`, 14 | 16 | 16 | 2,877 |
| `Hy_Embodied_05_VLA` | `ee`, 16 | 10 | 25 | 14,712 |
| `InternVLA_A1_5` | `joint`, 14 | 20 | 50 | 3,678 |
| `LingBot_VLA` | `joint`, 14 | 50 | 50 | 7,353 |
| `OpenWAM` | `ee`, 16 | 32 | 32 | 7,347 |
| `Pi_0` | `joint`, 14 | 50 | 50 | 7,353 |
| `Pi_05` | `joint`, 14 | 50 | 50 | 7,353 |
| `StarVLA` | `joint`, 14 | 16 | 50 | 14,712 |
| `VPP2` | `ee`, 16 | 24 | 32 | 6,540 |
| `Xiaomi_Robotics_1` | `ee`, 16 | 30 | 30 | 7,356 |

Run `.venv-few-shot/bin/python -m policy.models` for action spaces, horizons and checkpoint steps. Add `--native-details` for the complete registry, including the exact settings required by the native adapters. For a historical result, use the matching archived weights for that model and epoch. Give the artifact an immutable checkpoint ID and keep the serving plan with the evaluation output to record which checkpoint served the run.

## ARX X5 open loop

This workflow replays recordings. It needs a policy trained for ARX X5, its training statistics and the matching observation and action conventions. No live robot or simulator is required. The packaged `--e3` presets select simulation checkpoints. Use explicit checkpoint paths and `--robot arx_x5` for real recordings.

### Replay a real recording

Install the [Pi05 environment](../policy/Pi_05/README.md) and configure the tokenizer as in the [Quick Start](../README.md#quick-start). In both terminals, set the exact OpenPI step directory and a unique checkpoint ID. The export must contain `params/` and `assets/dual_yam/norm_stats.json`. The asset key identifies the normalization format. Use statistics from the ARX training run.

```bash
export ARX_STEP_DIR=/path/to/arx/checkpoints/903
export ARX_ID=pi05-arx-run1-903
```

In the **server terminal**, start the policy. Append `--dry-run` to inspect the command first.

```bash
bash policy/Pi_05/serve.sh --mode open --robot arx_x5 \
  --checkpoint "$ARX_STEP_DIR" --checkpoint-id "$ARX_ID" \
  --step "$(basename "$ARX_STEP_DIR")" --gpu 0 --port 19000
```

In the **evaluation terminal**, score one recording. The index is the recorded `episode_index`, independent of row order.

```bash
digest=$(sha256sum "$ARX_STEP_DIR/assets/dual_yam/norm_stats.json" | cut -d ' ' -f 1)
test -n "$digest" || exit 1
bash eval/open_loop.sh --dataset datasets/real/eval/action_leftright \
  --episode-index 737 --model Pi_05 --checkpoint-id "$ARX_ID" \
  --normalization-id "sha256-$digest" --policy 127.0.0.1:19000 \
  --action-space joint --output work_dirs/arx-pi05-737
```

Remove `--episode-index` to score a whole category, or use `--max-episodes 1` for its first episode. Run `action_direction`, `action_leftright`, `object` and `position` in separate output directories. The [data guide](../datasets/README.md#real-robot-splits) describes the 620 evaluation recordings.

The evaluator reads `robot_type` from `meta/info.json` and maps `slot_id`, `task_id` and `split` into the layout, task and dimension columns. Check `run.json` for `arx_x5` and `link6`. For joint predictions the scorer uses ARX X5 forward kinematics. End-effector predictions must already use the recorded per-arm link6 frame. Both robots use the same error scales. Compare `scores.csv` only across matching recordings and robot types.

### Policy-specific ARX settings

Use the [native resources](#native-resources-by-model) for each policy and absolute paths for model artifacts. The table gives the reference action chunks. The scorer consumes up to ten frames per query.

| Policy | Action chunk | ARX serving inputs |
| --- | --- | --- |
| Pi0, Pi05 | 50 × 14 joint | OpenPI step directory and matching normalization statistics |
| G05 | 16 × 14 joint | Flow-matching checkpoint and the matching processor, tokenizer and statistics from the [G05 guide](../policy/G05/README.md) |
| GR00T N1.7 | 16 × 14 joint | Checkpoint directory and `--set cosmos_model_path=DIR` |
| Hy Embodied 0.5 | 10 × 16 EE | Model directory and `--set norm_path=FILE` for the training statistics |
| InternVLA-A1.5 | 20 × 14 joint | Pretrained model directory and `--set vlm_model_name_or_path=DIR` |
| LingBot-VLA | 50 × 14 joint | Use the HF checkpoint, `--native-python`, `--set qwen_path=DIR` and `--set norm_stats_file=FILE`. For [new training exports](../policy/LingBot_VLA/README.md#open-loop-evaluation-of-a-new-arx-x5-checkpoint), also set `--set native_backend=legacy_20261023`. |
| OpenWAM | 10 × 16 EE | Use the [exact weights file](../policy/OpenWAM/README.md#arx-x5-training-checkpoints), `--step` and `--set normalization_stats_path=FILE`. Retain the trainer state and run metadata. Archived epoch bundles also require `--epoch`. |
| StarVLA | 16 × 14 joint | Checkpoint file, training configuration and statistics. Set `--set starvla_root=DIR` to the bundled source. |
| VPP2 | 32 × 16 EE | Action and video weights, statistics and `--wan-root`. Pass `--vpp2-dense-history` to the evaluator. |
| Xiaomi Robotics 1 | 30 × 16 EE | Exact epoch directory with `xpolicy_exact_checkpoint.json` and parent `config.py`, matching `--epoch` and `--step`, and `--set vlm_processor_path=DIR` |

For EE policies use `--action-space ee`. A checkpoint step is specific to its training run. The launcher never infers a physical-robot step from the simulation schedule.

## Reference E3 bundles

Reference weights are excluded from the release. For your own checkpoint, skip to [Serve a Dual-YAM policy](#serve-a-dual-yam-policy). Use the following commands only with a matching local bundle.

Each model supports `bash policy/<model>/serve.sh --e3` as well as its explicit checkpoint interface. Put the bundle at `models/<model>/e3/` or specify `--models-root DIR`. The [registry](../policy/configs/models.json) pins the reference manifest for each model. The resolver checks the manifest digest, optimizer update, sizes and listed digests before building the native command. Large files use three sampled 8 MiB windows where the manifest specifies that method. This does not verify every byte of those weights. Use trusted sources and the original manifest.

```bash
MODEL=Pi_05
bash "policy/$MODEL/serve.sh" --e3 --mode closed --gpu 0 --port 19000 --dry-run
bash "policy/$MODEL/serve.sh" --e3 --identity
```

Supply tokenizer, backbone and other native dependencies as listed below. LingBot uses its `.venv-open` interpreter for both reference modes. Start the StarVLA sidecar on port 18001 with the same checkpoint for closed loop. A local sidecar reporting a different file is rejected. For custom exports, use explicit checkpoint and normalization paths and assign their own immutable IDs.

Both evaluators accept `--model`, `--checkpoint-id` and `--normalization-id` together and record them in `run.json`. Use `none` only for a policy with no normalization. New anonymous runs are allowed. Closed-loop `--resume` requires matching IDs from the initial run, even if the endpoint changes. Verify each endpoint against its serving record. For a new open-loop attempt use a fresh output directory.

## Serve a Dual-YAM policy

From the EmbodiGrade checkout, generate a native serving plan with the model name and the desired mode. Supply the exact native checkpoint file or step directory required by the adapter. `--epoch 3` supplies the registered E3 step to models that select checkpoints by optimizer update. For a separately trained export, use its actual step if the adapter supports one and its own checkpoint ID.

```bash
CHECKPOINT=/path/to/pi05-export/checkpoints/7353
CHECKPOINT_ID=pi05-dual-yam-e3-7353

bash policy/Pi_05/serve.sh --mode open --checkpoint "$CHECKPOINT" \
  --checkpoint-id "$CHECKPOINT_ID" --epoch 3 \
  --gpu 0 --host 127.0.0.1 --port 18000 --dry-run
```

Remove `--dry-run` to start the policy. For calls from another machine, bind a host address accessible from the evaluator. Use `--deploy-config` to point to the matching native YAML, or repeat `--set NAME=VALUE` for additional native fields. Use JSON syntax when a value is a list or object. The tool rejects overrides of fields already set by the selected protocol. Run a separate service for each concurrent stateful worker.

### Native resources by model

| Model | Deployment inputs and options |
| --- | --- |
| `G05` | Follow the [G05 setup guide](../policy/G05/README.md#install) to install its Python environment and use `policy/G05/serve.sh`. Supply the E3 checkpoint and its paired processor, tokenizer and statistics. The launcher binds those paths to the native adapter. |
| `GR00T_N17` | Use the native checkpoint directory and the `NEW_EMBODIMENT` processor configuration. Use `cosmos_model_path` for an authorized local Cosmos processor snapshot when serving offline. |
| `Hy_Embodied_05_VLA` | The launcher supplies `hy_root` from the bundled Hy source. Keep the checkpoint's `norm_stats.pkl`, or pass its location with `norm_path`. The saved UMI relative action convention and six-image history stay fixed. Closed loop uses chunk-based history with 10 actions per call. Open loop uses step-based history and returns 25. |
| `InternVLA_A1_5` | Keep `stats.json` with the matching checkpoint and its `unified_robot` statistics. Supply an authorized local VLM through `vlm_model_name_or_path` if the adapter needs it. The delta-action adapter executes 20 steps in closed loop and returns the full 50 in open loop. |
| `LingBot_VLA` | Use the E3 HF checkpoint directory with `serve.sh open` or `serve.sh closed`. Both select the historical Robotwin backend with 10 denoising steps. Bind `qwen_path` and `norm_stats_file` to the exact E3 companion files. Use `serve.sh closed-legacy` for an earlier compatible export. |
| `OpenWAM` | Use the bundled OpenWAM server and the selected run's `config.yaml` and `normalization_stats.npy`. For open loop pass the exact `checkpoint_step_<N>.safetensors` file with its epoch and step. The Dual-YAM checkpoint uses full-command targets and the model adapter's BGR conversion. |
| `Pi_0`, `Pi_05` | Point to the exact OpenPI step directory containing `params/` and `assets/dual_yam/norm_stats.json`. For offline serving, set `OPENPI_DATA_HOME` to the native cache with the PaliGemma tokenizer. |
| `StarVLA` | Supply the exact weight file and retain the run's `config.yaml`, `config.full.yaml`, and `dataset_statistics.json` alongside its `checkpoints/` directory. Set `starvla_root` to the matching native source. For closed loop, start its native sidecar with `bash policy/StarVLA/serve.sh sidecar "$STARVLA_PYTHON" "$CHECKPOINT" --port 18001`. Pass `starvla_server_host` and `starvla_server_port` to the adapter. The adapter checks the sidecar's runtime contract and uses `new_embodiment` statistics. The closed-loop bridge also exposes `cam_high` as `cam_head`, preserving the source pixels for the legacy adapter. Open loop loads the native policy in-process. |
| `VPP2` | Use the bundled adapter with the trained action weights and matching video checkpoint, statistics, and Wan model. The `arx_x5` fields configure the native EE16 compatibility adapter. The evaluation task selects the simulated robot. Closed loop keeps a history stride of 1 and replans after 24 steps. Open loop uses stride 25 and returns 32 steps. Pass `--vpp2-dense-history` to `eval/open_loop.sh` so the policy receives every recorded expert frame, including frames between evaluation queries. |
| `Xiaomi_Robotics_1` | Use the exported native model directory and its training epoch and optimizer step. The adapter uses identity EEF reframing and the trained 30-step action length. Its closed-loop observations include each arm's six joint angles alongside the 16D TCP and gripper state. |

Use the bundled closed-loop runners through `policy/OpenWAM/serve.sh --mode closed` or `policy/VPP2/serve.sh --mode closed`. Follow the [OpenWAM](../policy/OpenWAM/README.md#serve) and [VPP2](../policy/VPP2/README.md#serve-and-evaluate) guides for each checkpoint and its auxiliary weights. Use one endpoint per worker.

### Reproduce archived WAM endpoints

To reproduce an archived isolated OpenWAM or VPP2 endpoint, supply its matching serving runtime and a validated per-endpoint plan. The plan records the native source, deployed checkpoint, host, port, GPU and CPU affinity. Pass the endpoint's individual plan file and the exact path in its `deploy.checkpoint_path` field. Generate a new plan through the model's native runtime when the host, placement, checkpoint or port changes.

```bash
WAM_RUNTIME=/path/to/isolated/runtime.py
WAM_PLAN=/path/to/validated/endpoint-plan.json
CHECKPOINT=/path/to/vpp2/action.pt
CHECKPOINT_ID=vpp2-dual-yam-e3-6540
POLICY_PYTHON=/path/to/vpp2-environment/bin/python

.venv-few-shot/bin/python -m policy.models VPP2 --mode closed \
  --native-python "$POLICY_PYTHON" --checkpoint "$CHECKPOINT" \
  --checkpoint-id "$CHECKPOINT_ID" \
  --exclusive-runtime "$WAM_RUNTIME" --exclusive-plan "$WAM_PLAN" --dry-run
```

Remove `--dry-run` to run the native `serve --plan` entry point. Supply a separate endpoint for each worker and run each endpoint with its assigned GPU and CPU affinity. Use the registered closed-loop horizon with the exclusive endpoint. Finish all in-flight requests before handing that endpoint to another worker or changing seeds.

## Pass model settings to the native evaluator

Run the [open-loop or closed-loop command](../README.md#closed-loop-evaluation) with the profile's action space. For closed loop, set `--horizon` to the execution length in the table. For a Xiaomi Robotics closed-loop run, pass the joint-state slices alongside its end-effector observation.

```bash
EVA_CLIENT_EXTRA_STATE=left_arm_joint_state:0:6,right_arm_joint_state:7:13 \
  bash eval/close_loop.sh --task sim --policy-type xpolicylab --policy 127.0.0.1:19000 \
  --action-space ee --horizon 30 --gpus 0 --output work_dirs/xiaomi-closed
```

Preserve the per-model serving mode, checkpoint identity and observation convention when comparing against historical results.
