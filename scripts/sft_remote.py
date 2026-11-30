"""LoRA SFT on the GPU server from a laptop SFT folder, unattended: upload, tokenize and train there
in the background (cloud/train_lora_bg.sh), poll, fetch the adapter.

  # the action-effects ablation of sft14b: same examples and recipe, prompts with action results
  python scripts/sft_remote.py --data data/sft_combat_fx --out runs/sft14b_fx --max-len 1536 \
      --remote root@HOST --ssh-port PORT -- --lr 2e-4 --epochs 2 --batch-size 16 --grad-accum 1 \
      --eval-examples 2000 --keep best

Arguments after -- go to agent/train_lora.py (add --adapter DIR to fine-tune an adapter instead of
starting from the base model). Stops vLLM on the server first so the GPU is free. Running the same
command again waits for (or fetches) a job that is already running or done. The adapter, eval.json,
train_log.jsonl and stdout.txt land in --out here; progress in runs/<out name>.log.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import grpo_loop as gl  # noqa: E402
from dagger import Remote  # noqa: E402
from grpo_loop import say  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="SFT folder with train.jsonl / val.jsonl (relative to the repo)")
    ap.add_argument("--out", required=True, help="output folder, the same path on the server and here")
    ap.add_argument("--max-len", type=int, default=1024, help="tokenize_sft.py --max-len")
    ap.add_argument("--remote", metavar="USER@HOST", required=True)
    ap.add_argument("--ssh-port", type=int, default=22)
    ap.add_argument("--remote-dir", default="sts-rl")
    ap.add_argument("--model", default="Qwen/Qwen3-14B")
    ap.add_argument("--port", type=int, default=8010, help="local end of the (unused) ssh tunnel")
    ap.add_argument("--check-adapter", default="runs/sft14b",
                    help="an adapter that exists on the server (the server check wants one)")
    ap.add_argument("train_args", nargs=argparse.REMAINDER, help="-- then train_lora.py options")
    args = ap.parse_args()
    args.no_fetch_adapters = True
    extra = args.train_args[1:] if args.train_args[:1] == ["--"] else args.train_args
    adapter = None
    if "--adapter" in extra:
        i = extra.index("--adapter")
        adapter = extra[i + 1]
        extra = extra[:i] + extra[i + 2:]
    if os.path.exists(os.path.join(REPO, args.out, "eval.json")):
        sys.exit("%s already has an eval.json here; nothing to do" % args.out)

    backend = Remote(args, os.path.join(REPO, "runs", os.path.basename(args.out.rstrip("/")) + ".log"))
    backend.check(args.check_adapter, os.path.basename(args.out), dirs=(os.path.dirname(args.out) or "runs",))
    try:
        if backend.train_status(args.out) == "none":
            backend.ssh("bash cloud/stop_vllm.sh", check=False)
        say("SFT %s on %s -> %s (max-len %d): %s"
            % (adapter or "fresh LoRA", args.data, args.out, args.max_len, " ".join(extra)))
        ev = backend.train_sft(args.data.rstrip("/"), adapter, args.out.rstrip("/"), extra, max_len=args.max_len)
        say("done: full val loss %s, teacher agreement %s" % (ev.get("loss"), ev.get("acc")))
    finally:
        backend.close()


if __name__ == "__main__":
    main()
