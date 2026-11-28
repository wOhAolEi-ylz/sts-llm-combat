# sts-rl

Training a local LLM (Qwen + LoRA, then RL) to play Slay the Spire through Communication Mod.
The main line is **combat**. Every fight can be replayed from the same start, so RL uses
GRPO groups. Card rewards are a smaller second track.

## Layout

| Path | What it is |
|---|---|
| `agent/` | The agent Communication Mod runs: policies, combat and card-reward handlers, logging, SFT and GRPO data builders. See [agent/README.md](agent/README.md). |
| `rlhooks/` | Source of a small ModTheSpire mod that adds the `reload` command (restart the current room from its autosave), plus an in-game test. See [rlhooks/README.md](rlhooks/README.md). |
| `scripts/launch.ps1` | Start the game with mods `basemod,CommunicationMod,rlhooks`. |
| `scripts/launch_instances.ps1` | Start N game instances side by side (`steamapps\common\SlayTheSpire_iN`). |
| `scripts/collect.py` | Unattended data collection with N instances and a watchdog. |
| `scripts/run_eval.py` | Play the held-out fight set (`data/eval/fights.jsonl`) with one policy on N instances; summary by `agent/eval_report.py`. |
| `scripts/grpo_loop.py` | Iterated GRPO: roll out same-start groups on banked training fights, update the LoRA policy, redeploy, evaluate. Runs on this machine, or with `--remote` serves and trains on a GPU server while the game stays here. |
| `cloud/` | Training on a rented Linux GPU server: setup, upload, SFT in tmux, vLLM serving, background GRPO updates, SSH tunnel. See [cloud/README.md](cloud/README.md). |
| `bridge.py` | The first random-play bridge. Its logs in `logs/` are used as offline test fixtures. |
| `bottled_ai/` | *Not tracked.* Rule-based bot, used as the player and as the teacher. |
| `data/` | Raw decision logs (`macro_*.jsonl`) and the fight bank (`fight_bank/*.autosave`), stored with Git LFS (`git lfs install` before cloning). SFT and tokenized files are not tracked: rebuild them with `agent/build_sft.py` and `agent/tokenize_sft.py`. `data/eval/` (held-out fight list and evaluation logs) and `data/grpo/` (rollout logs, GRPO rows) are not tracked either. |
| `logs/`, `backups/`, `runs/` | *Not tracked.* Raw bridge logs, saved settings, training outputs (LoRA adapters). |

## What stays in the game folder

The repo has no game files. These stay under `C:\SteamLibrary\steamapps\common\SlayTheSpire`:

- **Game files**: the game itself, `jre\`, and the game-managed `saves\`, `preferences\`, `runs\`.
- **`mods\RLHooks.jar`**: built from `rlhooks/` by `bash rlhooks/build.sh`.

Steam must be running, because ModTheSpire loads BaseMod and Communication Mod from the
Workshop.

Communication Mod's command (in `%LOCALAPPDATA%\ModTheSpire\CommunicationMod\config.properties`)
points into this repo:
```
command=C\:/Users/HP/miniconda3/python.exe -u C\:/Users/HP/sts-rl/agent/run_agent.py --runs 1
```
Paths in this command must not contain spaces. The game starts the agent with the game (or
instance) folder as its working directory.

## Setup on a fresh machine

1. Subscribe to ModTheSpire, BaseMod and Communication Mod on the Workshop.
2. Clone bottled_ai into this repo:
   `git clone https://github.com/xaved88/bottled_ai.git` (tested at commit `7b47a87`).
3. Install a JDK, e.g. `conda create -n stsmod -c conda-forge openjdk=11`. Then build the
   mod: `bash rlhooks/build.sh`.
4. Set the Communication Mod command shown above.
5. Start the game: `scripts\launch.ps1`. For parallel instances, use
   `scripts\launch_instances.ps1 -Count N`.

## Checks

```
python agent/test_offline.py          # card-reward handler
python agent/test_combat_offline.py   # combat actions, teacher labels, LLM path, rewards, groups
```
`rlhooks/test_reload.py` is the in-game test for `reload`. Set it as the Communication Mod
command to run it.
