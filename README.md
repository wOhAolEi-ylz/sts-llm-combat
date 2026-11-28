# sts-rl

Training a local LLM (Qwen + LoRA, then RL) to play Slay the Spire through Communication Mod.
The main line is **combat**. Every fight can be replayed from the same start, so RL uses
GRPO groups. Card rewards are a smaller second track.

## Layout

| Path | What it is |
|---|---|
| `agent/` | The agent Communication Mod runs: policies, combat and card-reward handlers, logging, SFT and GRPO data builders. See [agent/README.md](agent/README.md). |
| `rlhooks/` | Source of a small ModTheSpire mod that adds the `reload` command (restart the current room from its autosave), plus an in-game test. See [rlhooks/README.md](rlhooks/README.md). |
| `scripts/check_setup.py` | Checks a machine: submodule, LFS data, game, mods, Communication Mod command, game settings, ssh. `--write-config` and `--fix-prefs` fix the last two. |
| `scripts/steam_paths.py`, `.ps1` | Find the game folder (`STS_GAME`, else through Steam's library folders) and the Workshop mods, for the other scripts. |
| `scripts/launch.ps1` | Start the game with mods `basemod,CommunicationMod,rlhooks`. |
| `scripts/launch_instances.ps1` | Start N game instances side by side (`steamapps\common\SlayTheSpire_iN`). |
| `scripts/collect.py` | Unattended data collection with N instances and a watchdog. |
| `scripts/run_eval.py` | Play the held-out fight set (`data/eval/fights.jsonl`) with one policy on N instances; summary by `agent/eval_report.py`. |
| `scripts/grpo_loop.py` | Iterated GRPO: roll out same-start groups on banked training fights, update the LoRA policy, redeploy, evaluate. Runs on this machine, or with `--remote` serves and trains on a GPU server while the game stays here. |
| `cloud/` | Training on a rented Linux GPU server: setup, upload, SFT in tmux, vLLM serving, background GRPO updates, SSH tunnel. See [cloud/README.md](cloud/README.md). |
| `bridge.py`, `logs/` | The first random-play bridge, and its sessions (Git LFS), which are the offline tests' fixtures. |
| `bottled_ai/` | Git submodule ([xaved88/bottled_ai](https://github.com/xaved88/bottled_ai) at `7b47a87`): the rule-based bot, used as the player and as the teacher. |
| `data/` | Git LFS: raw decision logs (`macro_*.jsonl`), the fight bank (`fight_bank/*.autosave`), the held-out evaluation set with its logs and reports (`eval/`), and the tokenized combat SFT data (`sft_combat/*.tok.*`, the exact input of the SFT runs). Not tracked: the readable SFT files (rebuild with `agent/build_sft.py`), card-reward SFT data, GRPO rollouts (`grpo/`), test runs. |
| `backups/`, `runs/` | *Not tracked.* Saved settings, training outputs (LoRA adapters). |

Where things stand and what comes next: [docs/STATUS.md](docs/STATUS.md).

## What stays in the game folder

The repo has no game files. These stay in the game folder (`<Steam library>\steamapps\common\SlayTheSpire`):

- **Game files**: the game itself, `jre\`, and the game-managed `saves\`, `preferences\`, `runs\`.
- **`mods\RLHooks.jar`**: built from `rlhooks/` by `bash rlhooks/build.sh`.

Steam must be running, because ModTheSpire loads BaseMod and Communication Mod from the
Workshop.

Communication Mod's command (in `%LOCALAPPDATA%\ModTheSpire\CommunicationMod\config.properties`)
points into this repo:
```
command=C\:/path/to/python.exe -u C\:/path/to/sts-rl/agent/run_agent.py --runs 1
```
`python scripts/check_setup.py --write-config` writes it for the Python that runs the check.
Paths in this command must not contain spaces. The game starts the agent with the game (or
instance) folder as its working directory.

## Setup on a fresh machine (Windows)

1. Steam with Slay the Spire. Subscribe to ModTheSpire, BaseMod and Communication Mod in the
   Workshop. Start the game once from Steam and name the profile.
2. Clone with the LFS data (about 340 MB) and the bottled_ai submodule, to a path without spaces:
   ```
   git lfs install
   git clone --recurse-submodules https://github.com/Bot-43b9/sts-llm-combat.git sts-rl
   ```
3. Python 3.10 or newer for the agent. It only needs the standard library. Local training or
   serving needs another environment with torch (CUDA 12.8+ for an RTX 50xx), `transformers==5.23.0`,
   `peft==0.21.3` and numpy. Point `STS_TRAIN_PY` at its python.exe for `scripts/grpo_loop.py`.
4. A JDK for the mod, e.g. `conda create -n stsmod -c conda-forge openjdk=11`, then build and install
   it from Git Bash: `bash rlhooks/build.sh`.
5. With the game closed: `python scripts/check_setup.py --write-config --fix-prefs`. Fix what it still
   lists, then run it again until it prints `all set`.
6. Start the game: `scripts\launch.ps1`. For parallel instances, use
   `scripts\launch_instances.ps1 -Count N`.

Machine-specific settings are environment variables. None is needed when Steam finds the game.

| Variable | Used by | Meaning |
|---|---|---|
| `STS_GAME` | all game scripts | Game folder, if it is not found through Steam |
| `STS_TRAIN_PY` | `scripts/grpo_loop.py` (local mode) | Python with torch/transformers/peft (default: the one running the script) |
| `STS_BACKUP` | `cloud/sync.ps1 down` | Folder for a second copy of fetched runs, e.g. `E:\sts-rl-backup` |
| `JDK` | `rlhooks/build.sh` | JDK `bin` folder, if `javac` is not on PATH and there is no conda env `stsmod` |

## Checks

```
python agent/test_offline.py          # card-reward handler
python agent/test_combat_offline.py   # combat actions, teacher labels, LLM path, rewards, groups
```
`rlhooks/test_reload.py` is the in-game test for `reload`. Set it as the Communication Mod
command to run it.
