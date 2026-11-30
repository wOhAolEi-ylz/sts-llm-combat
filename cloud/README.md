# cloud

Scripts for training on a rented Linux GPU server (Vast.ai, Lambda, AutoDL, ...) while the game
keeps running on the Windows laptop. Untested on a real server so far; the first rental should
start with `setup.sh` and a short SFT run (`--max-steps 20`) before the full job.

| Where | Script | What it does |
|---|---|---|
| laptop | `sync.ps1 -Server user@host -Port P up` | Copy `agent/*.py`, `cloud/` and the tokenized SFT data (`data/sft_combat/*.tok.*`, tens of MB) to `~/sts-rl` on the server |
| server | `bash cloud/setup.sh` | Training venv (torch 2.11 + CUDA 12.8, transformers 5.23, peft 0.21), vLLM venv, model download, `cloud/env.sh` |
| server | `bash cloud/train_sft.sh <name> [train_lora.py options]` | LoRA SFT in a tmux session; output in `runs/<name>/` |
| laptop | `sync.ps1 -Server user@host -Port P down <name>` | Fetch `runs/<name>` back, plus a copy in `-Backup` / `$env:STS_BACKUP` if set |
| server | `bash cloud/serve_vllm.sh runs/<name>` | Start vLLM in the background with the adapter as model `policy` on 127.0.0.1:8000; returns when it answers |
| server | `bash cloud/stop_vllm.sh` | Stop vLLM (all its processes) and wait until its GPU memory is free |
| server | `bash cloud/train_grpo.sh <out> <rows> --adapter A [options]` | One GRPO update (`agent/train_grpo.py`) in the background; writes `<out>/exit_code` when done |
| server | `bash cloud/train_lora_bg.sh <out> <sft dir> [options]` | Tokenize `<sft dir>` and run `agent/train_lora.py` on it in the background (used by `scripts/dagger.py`); writes `<out>/exit_code` when done. `MAX_LEN=1536` for prompts with action effects (default 1024 drops longer examples) |
| laptop | `tunnel.ps1 -Server user@host -Port P` | SSH tunnel: laptop port 8000 → server port 8000, so the game agent's default `--llm-url` works |

ssh and scp use the OpenSSH client that ships with Windows. Log in with a key, not a password: the
GRPO loop runs ssh non-interactively. Connect once by hand first (or run `sync.ps1`), so the
server's host key is known.

## Full SFT on one 80 GB GPU (Qwen3-14B)

```
# laptop
.\cloud\sync.ps1 -Server root@HOST -Port PORT up
# server (ssh root@HOST -p PORT)
cd sts-rl
HF_HOME=/path/on/large/disk/hf bash cloud/setup.sh          # AutoDL: also HF_ENDPOINT=https://hf-mirror.com
bash cloud/train_sft.sh smoke14b --max-steps 20 --eval-every 10 --eval-examples 200 --batch-size 16 --grad-accum 1
bash cloud/train_sft.sh sft14b --epochs 2 --batch-size 16 --grad-accum 1 --eval-examples 2000
# laptop, when it is done
.\cloud\sync.ps1 -Server root@HOST -Port PORT down sft14b
```

The 20-step run checks memory (`peak_gb` in the log) and speed (`s_per_step`) before the full
run. `train_lora.py` keeps the adapter with the lowest validation loss (evaluated 4 times per epoch)
in `runs/<name>/` and in `runs/<name>/best/`.

## Evaluating a served adapter from the laptop

```
# server
bash cloud/serve_vllm.sh runs/sft14b
# laptop: one window for the tunnel, then the held-out evaluation
.\cloud\tunnel.ps1 -Server root@HOST -Port PORT
python scripts\run_eval.py --name sft14b --instances 6 --agent-args "--combat-policy llm --llm-model policy --no-think --temperature 0"
# server, afterwards
bash cloud/stop_vllm.sh
```

## GRPO: model on the server, game on the laptop

One command on the laptop runs every round (no separate tunnel window, and vLLM must not be
running yet):

```
python scripts\grpo_loop.py --run grpo14b --model Qwen/Qwen3-14B --sft runs/sft14b `
    --remote root@HOST --ssh-port PORT --instances 6
```

- At the start it uploads `agent/*.py` and `cloud/*.sh`, checks the server (venvs, `cloud/env.sh`
  for the same `--model`, the SFT adapter at `--sft`, a path inside the server's `~/sts-rl`), and
  opens an SSH tunnel to vLLM on port 8000. A watchdog reopens the tunnel if it drops.
- Rollouts and evaluations: `serve_vllm.sh <adapter>` on the server, the game instances here,
  `stop_vllm.sh` afterwards. vLLM and training take turns on the GPU.
- Training: `build_groups.py` runs here, the rows go up to `data/grpo/`, and `train_grpo.sh` runs
  the update in the background on the server. The loop checks it every 30 s, so a dropped
  connection does not stop training.
- The new adapter `runs/grpo/<run>/r<k>` is copied back to the same path here: about 130 MB per
  round for 14B. `--no-fetch-adapters` copies only the stats and logs.
- Progress is in `runs/grpo/<run>/loop.json`. If the laptop or the connection fails, run the same
  command again; an update already running or finished on the server is picked up, not redone.

Sampling: `serve_vllm.sh` starts vLLM with `--generation-config vllm`, so a request's temperature
samples from the full softmax. Otherwise vLLM would apply the top-k/top-p defaults in the model's
`generation_config.json`, and the sampling policy would no longer be the one `train_grpo.py` scores.

## Notes

- Keep the model cache (`HF_HOME`, 28 GB for Qwen3-14B) and `runs/` on the large disk. On AutoDL
  the data disk is `/root/autodl-tmp`; the 30 GB system disk is too small.
- Instances bill while they run. Fetch results right after a job; on Lambda a terminated
  instance loses its disk, and on Vast.ai a stopped one may not get its GPU back.
