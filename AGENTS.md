# EmbodiGrade Few-Shot

- Start with the [EmbodiGrade project skill](.agent/skills/embodigrade/SKILL.md) to select and verify a workflow across both tracks.
- Keep evaluator and simulator behavior aligned with the native implementation of the EmbodiGrade Few-Shot track. The public entries are `eval/open_loop.sh` and `eval/close_loop.sh`. The `eva_sim/` package owns the simulator, robot interfaces, and policy protocol.
- Check the model registry and data lineage before changing a historical protocol. The training shot count, open-loop request interval, and closed-loop action horizon are separate.
- Follow the [resource guide](datasets/README.md). Place recordings in `datasets/`, closed-loop scene packs in `assets/` and optional, separately supplied E3 bundles in `models/<model>/e3/` at the checkout root. Keep the respective licenses with these downloads. Keep downloaded contents, native environments, logs and credentials out of version control.
- Check the selected policy with `bash policy/<model>/serve.sh --e3 --mode open --dry-run` or the model’s explicit checkpoint command. Record the model, checkpoint ID and normalization ID for evaluation. Confirm that each endpoint serves those artifacts.
- Validate one held-out episode or one assigned simulation trial before scaling a new setup. A launch preview does not run inference. Follow the [README](README.md) to prepare each environment.
