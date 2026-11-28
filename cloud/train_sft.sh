#!/usr/bin/env bash
# Start LoRA SFT on the server in the background (tmux, or nohup if tmux is missing), so it keeps
# running when the ssh session drops.
#   bash cloud/train_sft.sh sft14b --epochs 2 --batch-size 16 --grad-accum 1 --eval-examples 2000
# Writes runs/<name>/ (adapter, best/, train_log.jsonl, eval.json) and runs/<name>/stdout.txt.
# Follow it with:  tail -f runs/<name>/stdout.txt     Stop it with:  tmux kill-session -t <name>
# Fetch the result on the laptop with:  .\cloud\sync.ps1 -Server ... down <name>
set -euo pipefail
cd "$(dirname "$0")/.."
source cloud/env.sh
NAME="${1:?usage: train_sft.sh <name> [train_lora.py options]}"
shift
[ -e "runs/$NAME" ] && { echo "runs/$NAME already exists; pick another name" >&2; exit 1; }
mkdir -p "runs/$NAME"
CMD="cd agent && ../.venv-train/bin/python -u train_lora.py ../data/sft_combat --out ../runs/$NAME --model $MODEL $*"
if command -v tmux >/dev/null; then
    tmux new-session -d -s "$NAME" "$CMD 2>&1 | tee ../runs/$NAME/stdout.txt"
    echo "started tmux session '$NAME'"
else
    nohup bash -c "$CMD" > "runs/$NAME/stdout.txt" 2>&1 &
    echo "started in the background (pid $!)"
fi
echo "follow: tail -f runs/$NAME/stdout.txt"
