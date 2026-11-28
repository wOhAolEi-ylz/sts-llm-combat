#!/usr/bin/env bash
# One-time setup of a rented Linux GPU server (Vast.ai, Lambda, AutoDL, ...) for SFT and GRPO.
# Run from the repo copy on the server, after `cloud/sync.ps1 up` from the laptop:
#   bash cloud/setup.sh
# Environment variables (all optional):
#   MODEL=Qwen/Qwen3-14B                 model to download and train
#   HF_HOME=/workspace/hf                model cache; put it on the large disk
#   HF_ENDPOINT=https://hf-mirror.com    Hugging Face mirror (mainland China servers such as AutoDL)
#   SKIP_VLLM=1                          only the training environment (enough for SFT)
#
# Creates two virtual environments, because vLLM pins its own torch/transformers versions:
#   .venv-train  torch 2.11 (CUDA 12.8) + transformers 5.23 + peft 0.21, as on the laptop
#   .venv-vllm   vLLM, for serving the policy during GRPO rollouts and evaluation
# and writes cloud/env.sh (MODEL, HF_HOME, HF_ENDPOINT), which the other scripts source.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${MODEL:-Qwen/Qwen3-14B}"
HF_HOME="${HF_HOME:-$(cd .. && pwd)/hf}"
mkdir -p "$HF_HOME" runs

echo "== GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "== disk"
df -h . "$HF_HOME" | sed 1d

make_venv() {   # python3 -m venv needs python3-venv on Debian/Ubuntu; fall back to virtualenv
    python3 -m venv "$1" 2>/dev/null || { python3 -m pip install --user -q virtualenv && python3 -m virtualenv "$1"; }
    "$1/bin/pip" install -q -U pip
}

echo "== training environment"
[ -x .venv-train/bin/python ] || make_venv .venv-train
.venv-train/bin/pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.venv-train/bin/pip install -q transformers==5.23.0 peft==0.21.3 accelerate safetensors numpy "huggingface_hub[hf_xet]"
.venv-train/bin/python - <<'PY'
import torch, transformers, peft
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("transformers", transformers.__version__, "peft", peft.__version__)
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
print("bf16 matmul ok:", float((x @ x).float().abs().mean()) > 0)
PY

if [ -z "${SKIP_VLLM:-}" ]; then
    echo "== vLLM environment"
    [ -x .venv-vllm/bin/python ] || make_venv .venv-vllm
    .venv-vllm/bin/pip install -q vllm
    .venv-vllm/bin/python -c "import vllm; print('vllm', vllm.__version__)"
fi

cat > cloud/env.sh <<EOF
export MODEL="$MODEL"
export HF_HOME="$HF_HOME"
${HF_ENDPOINT:+export HF_ENDPOINT="$HF_ENDPOINT"}
EOF
source cloud/env.sh

echo "== downloading $MODEL to $HF_HOME"
.venv-train/bin/hf download "$MODEL"
echo "setup done; next: bash cloud/train_sft.sh <name> [train_lora.py options]"
