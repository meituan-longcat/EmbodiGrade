# VPP2

VPP2 provides evaluation inference through the standard XPolicyLab policy interface. It accepts RGB
observations from a dual-arm environment and emits end-effector commands through the `arx_x5`
EE16 adapter.

## Evaluation

Use the VPP2 Python environment with the bundled native backend. Set `native_source` to the
upstream `src/` directory when selecting a specific checkout. The policy reads `action.pt`,
`video.pt`, and `dataset_stats.json` from the selected epoch's bundle and uses a separate
`wan_model_dir` for the Wan assets.

- [Serve and evaluate VPP2](../../../../README.md#serve-and-evaluate)
- [Deploy a policy for evaluation](../../../../../../eval/README.md)

In open loop, VPP2 returns 32 actions per request and samples its history every 25 control
frames. Pass `--vpp2-dense-history` to `eval/open_loop.sh` to replay the expert frames between
requests.

In closed loop, use `--horizon 24` and a history stride of 1. Assign one simulator worker to
each endpoint. Reset the policy history at the start of each episode and before assigning
the endpoint to another worker.
