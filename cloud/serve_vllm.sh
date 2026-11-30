#!/usr/bin/env bash
# Serve the model with a LoRA adapter through vLLM's OpenAI-compatible API on 127.0.0.1:8000, in
# the background; returns once the server answers.
#   bash cloud/serve_vllm.sh runs/sft14b      # the adapter is served as model "policy"
#   bash cloud/serve_vllm.sh runs/sft14b grpo=runs/grpo/grpo14b/r2 dagger=runs/dagger/dagger14b/d1
#                                             # more adapters next to it, as models "grpo", "dagger"
#   bash cloud/stop_vllm.sh                   # stop it and free the GPU
# The laptop reaches it through an SSH tunnel (cloud/tunnel.ps1, or the one scripts/grpo_loop.py
# --remote keeps open) and plays with  run_agent.py --combat-policy llm --llm-model policy --no-think
#
# --generation-config vllm: sampling ignores the top-k/top-p defaults in the model's
# generation_config.json, so temperature T samples from the full softmax(logits / T), as
# agent/serve_lora.py does and agent/train_grpo.py assumes.
# Running it again with the same adapter only waits for the server; with another adapter it refuses.
# Log: runs/vllm.log.  GPU_UTIL (default 0.85): vLLM's share of GPU memory.  MAX_LORA_RANK (16).
set -euo pipefail
cd "$(dirname "$0")/.."
source cloud/env.sh
ADAPTER="$(realpath "${1:?usage: serve_vllm.sh <adapter dir> [name=<adapter dir> ...]}")"
[ -f "$ADAPTER/adapter_config.json" ] || { echo "no LoRA adapter in $ADAPTER" >&2; exit 1; }
shift
MODULES=("policy=$ADAPTER")
for extra in "$@"; do
    name="${extra%%=*}"
    dir="$(realpath "${extra#*=}")"
    if [ "$name" = "$extra" ] || [ ! -f "$dir/adapter_config.json" ]; then
        echo "bad extra adapter '$extra' (want name=<adapter dir>)" >&2
        exit 1
    fi
    MODULES+=("$name=$dir")
done
SERVED="${MODULES[*]}"
WANT="$ADAPTER"; [ "${#MODULES[@]}" -eq 1 ] || WANT="$SERVED"   # what runs/vllm.adapter records
mkdir -p runs
if [ -f runs/vllm.pid ] && kill -0 "$(cat runs/vllm.pid)" 2>/dev/null; then
    RUNNING="$(cat runs/vllm.adapter 2>/dev/null || true)"
    if [ "$RUNNING" != "$WANT" ]; then
        echo "vLLM is already running with ${RUNNING:-an unknown adapter}; stop it first: bash cloud/stop_vllm.sh" >&2
        exit 1
    fi
    echo "vLLM is already running with $ADAPTER"
else
    # setsid: own process group (stop_vllm.sh stops all of vLLM's processes at once) and no tie
    # to this ssh session
    setsid .venv-vllm/bin/vllm serve "$MODEL" --host 127.0.0.1 --port 8000 --generation-config vllm \
        --enable-lora --max-lora-rank "${MAX_LORA_RANK:-16}" --max-loras "${#MODULES[@]}" --lora-modules "${MODULES[@]}" \
        --max-model-len 2048 --gpu-memory-utilization "${GPU_UTIL:-0.85}" \
        > runs/vllm.log 2>&1 < /dev/null &
    echo $! > runs/vllm.pid
    echo "$WANT" > runs/vllm.adapter
    echo "starting vLLM (pid $!, log runs/vllm.log) with $SERVED"
fi
for _ in $(seq 1 120); do
    if curl -sf 127.0.0.1:8000/v1/models > /dev/null; then echo "vLLM ready"; exit 0; fi
    if ! kill -0 "$(cat runs/vllm.pid)" 2>/dev/null; then
        echo "vLLM exited; end of runs/vllm.log:" >&2
        tail -n 30 runs/vllm.log >&2
        rm -f runs/vllm.pid runs/vllm.adapter
        exit 1
    fi
    sleep 5
done
echo "vLLM did not come up in 10 minutes; see runs/vllm.log" >&2
exit 1
