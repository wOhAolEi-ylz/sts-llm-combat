#!/usr/bin/env bash
# Stop the vLLM server started by cloud/serve_vllm.sh (its whole process group) and wait until all
# of its processes are gone, so their GPU memory is free for training. A vLLM server of this repo
# that runs/vllm.pid does not name (started by hand, or a stale pid file) is stopped too: it would
# keep port 8000, so the next serve_vllm.sh would wrongly see "its" server answer.
#   bash cloud/stop_vllm.sh
set -uo pipefail
cd "$(dirname "$0")/.."

stop_group() {   # stop_group PGID: TERM the process group, KILL it after 60 s
    local g="$1"
    kill -0 -- "-$g" 2>/dev/null || return 0
    kill -TERM -- "-$g"
    for _ in $(seq 1 60); do
        kill -0 -- "-$g" 2>/dev/null || return 0
        sleep 1
    done
    echo "vLLM process group $g still running after 60 s; killing it"
    kill -KILL -- "-$g"
    sleep 3
}

if [ -f runs/vllm.pid ]; then
    stop_group "$(cat runs/vllm.pid)"
fi
for pid in $(pgrep -f '\.venv-vllm/bin/vllm serve' || true); do
    pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')"
    [ -n "$pgid" ] || continue
    echo "stopping a vLLM server not started through runs/vllm.pid (pid $pid, group $pgid)"
    stop_group "$pgid"
done
rm -f runs/vllm.pid runs/vllm.adapter
echo "vLLM stopped"
