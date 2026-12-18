# EmbodiGrade agent instructions

The default `master` branch runs the Zero-Shot manipulation benchmark with Newton. The two suites are Basic Skills 60 (`basic_skills_60`) and Real TableTop manipulation 50 (`real_tabletop_manipulation_50`). The separate `few-shot` branch documents training and evaluation with PhysX.

- Start with the [EmbodiGrade project skill](.agent/skills/embodigrade/SKILL.md) to select and verify a workflow across both tracks.
- Start at [tools/eval/README.md](tools/eval/README.md). Use `.venv-zeroshot/bin/python -m tools.eval` from the repository root for task discovery, harness preparation, evaluation and run status.
- Use the explicitly supplied model or policy endpoint, GPU allocation, suite, and scope. For a new setup check, select one task and an independent output directory.
- Run without trajectory review by default. Only enable it for an explicitly requested, authorized provider and model. Report its status and cost separately.
- Use the original suite, selection, seed, provider, model, effort, scoring code and output directory with `--resume`. Start a new directory when identity fields are missing or differ. Keep per-run artifacts in `logs/eval/` or the supplied output directory.
- Keep the entire private run directory for recovery, including recordings, checkpoints and SDK session files. Verify the resume event and frame before reporting that an episode continued from a saved move.
- Read provider settings from local configuration. Keep credentials, prepared runtime assets, and generated outputs out of commits. Report stable run identifiers and result paths.
- Install the trusted [task release](bench/suites/README.md) directly in `bench/suites/` and list both suites with `tools.eval tasks`. Keep the release licenses with the tasks. Resolve behavior hash failures by matching the code and data revisions. Preserve the reviewed `bench/core/behavior.sha256` allowlist.
