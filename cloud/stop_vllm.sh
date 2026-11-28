#!/usr/bin/env bash
# Stop the vLLM server started by cloud/serve_vllm.sh (its whole process group) and wait until all
# of its processes are gone, so their GPU memory is free for training.
#   bash cloud/stop_vllm.sh
set -uo pipefail
cd "$(dirname "$0")/.."
if [ ! -f runs/vllm.pid ]; then echo "vLLM is not running"; exit 0; fi
PGID="$(cat runs/vllm.pid)"
if kill -0 -- "-$PGID" 2>/dev/null; then
    kill -TERM -- "-$PGID"
    for _ in $(seq 1 60); do
        kill -0 -- "-$PGID" 2>/dev/null || break
        sleep 1
    done
    if kill -0 -- "-$PGID" 2>/dev/null; then
        echo "vLLM still running after 60 s; killing it"
        kill -KILL -- "-$PGID"
        sleep 3
    fi
fi
rm -f runs/vllm.pid runs/vllm.adapter
echo "vLLM stopped"
