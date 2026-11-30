#!/usr/bin/env bash
# Tokenize an SFT folder and run LoRA SFT on it (agent/train_lora.py) on the server in the background,
# so it keeps running if the ssh session drops. scripts/dagger.py --remote starts it this way and
# polls for exit_code, like cloud/train_grpo.sh.
#   bash cloud/train_lora_bg.sh runs/dagger/run1/d1 data/dagger/run1-d0 --adapter runs/sft14b --keep last
# <sft dir> holds build_sft.py-style train.jsonl / val.jsonl; they are tokenized there with $MODEL's
# tokenizer first (agent/tokenize_sft.py). Arguments after it go to train_lora.py; --out and --model
# ($MODEL from cloud/env.sh) are added here. Writes the adapter, eval.json and train_log.jsonl to
# <out>/, the output to <out>/stdout.txt, the process id to <out>/pid, the exit status to <out>/exit_code.
# MAX_LEN (default 1024): examples longer than this many tokens are dropped by tokenize_sft.py;
# prompts with action effects (build_sft.py --effects) need ~1300.
set -euo pipefail
cd "$(dirname "$0")/.."
source cloud/env.sh
OUT="${1:?usage: train_lora_bg.sh <out dir> <sft dir> [train_lora.py options]}"
DATA_DIR="${2:?usage: train_lora_bg.sh <out dir> <sft dir> [train_lora.py options]}"
shift 2
[ -e "$OUT" ] && { echo "$OUT already exists; remove it first" >&2; exit 1; }
[ -f "$DATA_DIR/train.jsonl" ] || { echo "no train.jsonl in $DATA_DIR" >&2; exit 1; }
mkdir -p "$OUT"
PY=.venv-train/bin/python
CMD="$PY -u agent/tokenize_sft.py $(printf '%q' "$DATA_DIR") --tokenizer $(printf '%q' "$MODEL") --show 0 --max-len ${MAX_LEN:-1024} \
 && $PY -u agent/train_lora.py $(printf '%q' "$DATA_DIR") $(printf '%q ' "$@") --out $(printf '%q' "$OUT") --model $(printf '%q' "$MODEL")"
setsid bash -c "{ $CMD; } > $(printf '%q' "$OUT/stdout.txt") 2>&1; echo \$? > $(printf '%q' "$OUT/exit_code")" \
    > /dev/null 2>&1 < /dev/null &
echo $! > "$OUT/pid"
# return only once the job has its own session (stdout.txt is opened after setsid), so ending this
# shell right away cannot take it down
for _ in $(seq 1 40); do
    [ -e "$OUT/stdout.txt" ] && break
    sleep 0.25
done
[ -e "$OUT/stdout.txt" ] || { echo "the SFT job did not start" >&2; exit 1; }
echo "started tokenizing and SFT in the background (pid $(cat "$OUT/pid")): $OUT"
echo "follow: tail -f $OUT/stdout.txt"
