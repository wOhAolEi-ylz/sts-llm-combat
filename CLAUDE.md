# Notes for Claude Code

- Before changing anything, read README.md and the README of the folder you work in (agent/, cloud/,
  rlhooks/). [docs/STATUS.md](docs/STATUS.md) says where the project stands and what comes next.
- This is a deep-learning project. Clean experiments matter more than bot strength. Search and
  hand-written rules are only the teacher and the baselines.
- **Held-out rule**: `data/eval/fights.jsonl` comes from validation runs (`build_sft.is_val`). Never
  train on these fights; GRPO samples training runs only.
- Training and play must see the same prompt text, byte for byte. Both are built by
  `combat_prompts.py`, so a change there needs new tokenized data and a new model.
- The agent's stdout is the command channel to the game. Agent code must never print to stdout;
  diagnostics go to stderr.
- No machine-specific paths in code. Use `scripts/steam_paths.py` / `.ps1` and the environment variables
  listed in README.md. `python scripts/check_setup.py` checks a machine.
- Large files go through Git LFS (`.gitattributes`). The quota is small, so add data on purpose.
  `runs/` (adapters) is not tracked.
- Cloud servers: key-based ssh only; never put passwords or hosts in files. `cloud/env.sh` is written
  on the server and ignored.
- Commit only when asked.
