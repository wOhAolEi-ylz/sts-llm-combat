#!/usr/bin/env bash
# Run one GRPO update (agent/train_grpo.py) on the server in the background, so it keeps running if
# the ssh session drops. scripts/grpo_loop.py --remote starts it this way and polls for exit_code.
#   bash cloud/train_grpo.sh runs/grpo/run1/r1 data/grpo/run1-r0.jsonl --adapter runs/sft14b --ref runs/sft14b
# Arguments after the output folder go to train_grpo.py; --out and --model ($MODEL from cloud/env.sh)
# are added here. Writes the new adapter, stats.json and train_log.jsonl to <out>/, the output to
# <out>/stdout.txt, the process id to <out>/pid, and the exit status to <out>/exit_code at the end.
set -euo pipefail
cd "$(dirname "$0")/.."
source cloud/env.sh
OUT="${1:?usage: train_grpo.sh <out dir> <rows.jsonl> --adapter A [train_grpo.py options]}"
shift
[ -e "$OUT" ] && { echo "$OUT already exists; remove it first" >&2; exit 1; }
mkdir -p "$OUT"
CMD=".venv-train/bin/python -u agent/train_grpo.py $(printf '%q ' "$@") --out $(printf '%q' "$OUT") --model $(printf '%q' "$MODEL")"
setsid bash -c "$CMD > $(printf '%q' "$OUT/stdout.txt") 2>&1; echo \$? > $(printf '%q' "$OUT/exit_code")" \
    > /dev/null 2>&1 < /dev/null &
echo $! > "$OUT/pid"
# return only once the job has its own session (stdout.txt is opened after setsid), so ending this
# shell right away cannot take it down
for _ in $(seq 1 40); do
    [ -e "$OUT/stdout.txt" ] && break
    sleep 0.25
done
[ -e "$OUT/stdout.txt" ] || { echo "the GRPO update did not start" >&2; exit 1; }
echo "started the GRPO update in the background (pid $(cat "$OUT/pid")): $OUT"
echo "follow: tail -f $OUT/stdout.txt"
