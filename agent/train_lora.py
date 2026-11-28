"""LoRA SFT on tokenized decisions (tokenize_sft.py output), loss on the answer tokens only.

  python train_lora.py ../data/sft_combat --out ../runs/lora_smoke --max-steps 200
  python train_lora.py ../data/sft_combat --out ../runs/combat_r16 --epochs 1
  python train_lora.py ../data/sft_combat --out ../runs/sft14b --model Qwen/Qwen3-14B --epochs 2 \
      --batch-size 16 --grad-accum 1 --eval-examples 2000        # one 80 GB GPU

Plain PyTorch loop: frozen bf16 base model + PEFT LoRA on every linear layer of every block,
gradient checkpointing, AdamW with linear warmup and cosine decay, batches grouped by length.
The LM head runs only at the positions that predict answer tokens: full 152k-vocab logits
for every prompt token would cost about a gigabyte per batch and are never used.

Evaluation on val: mean loss over answer tokens, and decision accuracy, where a decision
counts as right when every answer token is the argmax given the correct prefix (exactly when
greedy decoding writes the teacher's action number). Step 0 is the base model zero-shot.
Periodic evaluations (--eval-every steps, default 4 per epoch) use a fixed val subset; the
adapter with the lowest val loss so far is kept in memory and saved to --out/best. At the end
the best adapter (or the last one, with --keep last) is saved to --out and evaluated on the
full val set. Writes to --out: the adapter (adapter_config.json, adapter_model.safetensors),
best/, args.json, train_log.jsonl (one line per logged step or evaluation) and eval.json
(final full-val numbers, which step was kept). Evaluate a saved adapter without training:
--adapter <dir> --max-steps 0.

GPU memory: on Windows the driver does not fail an allocation when VRAM is full but silently
moves it to system RAM ("shared GPU memory"), so PyTorch's caching allocator never frees its
cache and keeps growing; a smoke run reached 15 GB of VRAM plus 17 GB of shared memory and ran
about 10x slower. So on Windows PyTorch is capped at the card's memory minus 4 GB (12 GB on a
16 GB card) unless --max-vram-gb says otherwise; under the cap the allocator frees and reuses
cached blocks instead. Linux fails allocations normally, so there is no cap by default.
"""
import argparse
import json
import math
import os
import sys
import time
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from tokenize_sft import TokenizedSFT

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
PAD_TO = 64  # pad batches to a multiple of this, so few distinct tensor shapes reach the allocator


def lengths(ds):
    return np.diff(ds.offsets)


def make_batches(ds, idx, bs, rng=None):
    """Lists of example indices. Training: shuffled, sorted by length inside chunks of 64 batches
    so padding stays small, then the batches shuffled. Evaluation (rng None): sorted by length."""
    lens = lengths(ds)
    if rng is None:
        idx = idx[np.argsort(lens[idx], kind="stable")]
        return [idx[i:i + bs] for i in range(0, len(idx), bs)]
    idx = rng.permutation(idx)
    chunks = np.array_split(idx, max(1, len(idx) // (bs * 64)))
    idx = np.concatenate([c[np.argsort(lens[c], kind="stable")] for c in chunks])
    batches = [idx[i:i + bs] for i in range(0, len(idx), bs)]
    rng.shuffle(batches)
    return batches


def collate(ds, batch, pad_id, device):
    exs = [ds[int(i)] for i in batch]
    t = -(-max(len(e["input_ids"]) for e in exs) // PAD_TO) * PAD_TO
    ids = torch.full((len(exs), t), pad_id, dtype=torch.long)
    labels = torch.full((len(exs), t), -100, dtype=torch.long)
    mask = torch.zeros((len(exs), t), dtype=torch.long)
    for r, e in enumerate(exs):
        n = len(e["input_ids"])
        ids[r, :n] = torch.tensor(e["input_ids"])
        labels[r, :n] = torch.tensor(e["labels"])
        mask[r, :n] = 1
    return ids.to(device), labels.to(device), mask.to(device)


def answer_logits(model, ids, labels, mask):
    """Logits at the positions that predict answer tokens: ([N, vocab] float, targets [N], row of each [N])."""
    base = model.get_base_model()
    hidden = base.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    tgt = labels[:, 1:]
    sel = tgt != -100
    logits = base.lm_head(hidden[:, :-1][sel]).float()
    return logits, tgt[sel], sel.nonzero()[:, 0]


@torch.no_grad()
def evaluate(model, ds, idx, bs, pad_id, device):
    model.eval()
    loss_sum, n_tok, n_right, n = 0.0, 0, 0, 0
    for batch in make_batches(ds, idx, bs):
        ids, labels, mask = collate(ds, batch, pad_id, device)
        logits, tgt, row = answer_logits(model, ids, labels, mask)
        loss_sum += F.cross_entropy(logits, tgt, reduction="sum").item()
        n_tok += len(tgt)
        wrong = torch.zeros(len(batch), device=device).index_add_(0, row, (logits.argmax(-1) != tgt).float())
        n_right += int((wrong == 0).sum())
        n += len(batch)
    model.train()
    return {"loss": round(loss_sum / n_tok, 4), "acc": round(n_right / n, 4), "n": n}


def answer_of(ex):
    n = ex["labels"].count(-100)
    return tuple(ex["input_ids"][n:])


def cap_vram(max_gb):
    """Limit PyTorch's GPU memory (see the module docstring). Returns the cap in GB or None."""
    total = torch.cuda.get_device_properties(0).total_memory
    if max_gb is None:
        if sys.platform != "win32":
            return None
        max_gb = total / 2**30 - 4
    torch.cuda.set_per_process_memory_fraction(min(1.0, max_gb * 2**30 / total))
    return round(max_gb, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sft_dir", help="folder with train.tok.npz / val.tok.npz from tokenize_sft.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B", help="must match the tokenizer used by tokenize_sft.py")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, help="optimizer steps; overrides --epochs")
    ap.add_argument("--warmup", type=float, default=0.03, help="fraction of steps")
    ap.add_argument("--eval-every", type=int, default=0, help="optimizer steps between evals; 0 = 4 per epoch")
    ap.add_argument("--eval-examples", type=int, default=1000, help="val subset for periodic evals (full val at the end)")
    ap.add_argument("--keep", choices=["best", "last"], default="best",
                    help="adapter saved to --out: lowest periodic val loss, or the final one")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--generate", type=int, default=5, help="greedy-decode this many val prompts at the end")
    ap.add_argument("--adapter", help="start from this saved LoRA adapter instead of a fresh one")
    ap.add_argument("--max-vram-gb", type=float, default=None,
                    help="cap on PyTorch's GPU memory; default: card minus 4 GB on Windows, none on Linux")
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    cap = cap_vram(args.max_vram_gb)
    print("GPU %s, %.0f GB, PyTorch cap %s" % (torch.cuda.get_device_name(0),
                                              torch.cuda.get_device_properties(0).total_memory / 2**30,
                                              "%s GB" % cap if cap else "none"))

    train = TokenizedSFT(os.path.join(args.sft_dir, "train.tok.npz"))
    val = TokenizedSFT(os.path.join(args.sft_dir, "val.tok.npz"))
    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    model.config.use_cache = False
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha,
                                                 lora_dropout=args.lora_dropout, target_modules=LORA_TARGETS,
                                                 task_type="CAUSAL_LM"))
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print("trainable %.1fM of %.2fB parameters (%.2f%%)" % (n_train / 1e6, n_all / 1e9, 100 * n_train / n_all))

    batches_per_epoch = math.ceil(len(train) / args.batch_size)
    total = args.max_steps if args.max_steps is not None else math.ceil(args.epochs * batches_per_epoch / args.grad_accum)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, fused=True)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(args.warmup * total)), total)

    eval_every = args.eval_every or max(1, batches_per_epoch // args.grad_accum // 4)
    eval_idx = rng.permutation(len(val))[:args.eval_examples]
    log = open(os.path.join(args.out, "train_log.jsonl"), "w")

    def record(d):
        d["t"] = round(time.time() - t0, 1)
        print(json.dumps(d), flush=True)
        log.write(json.dumps(d) + "\n")
        log.flush()

    best = {}

    def periodic_eval(step):
        """Evaluate on the val subset; keep (in memory and in --out/best) the lowest-loss adapter."""
        ev = evaluate(model, val, eval_idx, args.batch_size * 2, pad_id, device)
        improved = not best or ev["loss"] < best["loss"]
        if improved:
            best.update(ev, step=step,
                        state={k: v.detach().to("cpu", copy=True) for k, v in get_peft_model_state_dict(model).items()})
            if step > 0:
                model.save_pretrained(os.path.join(args.out, "best"))
        record({"step": step, "eval": ev, "best_step": best["step"]})
        return ev

    t0 = time.time()
    periodic_eval(0)
    print("training %d steps (%d examples per step, %.2f epochs), eval every %d steps" % (
        total, args.batch_size * args.grad_accum, total * args.grad_accum / batches_per_epoch, eval_every))

    model.train()
    step, micro, win_loss, win_tok, win_t = 0, 0, [], 0, time.time()
    torch.cuda.reset_peak_memory_stats()
    while step < total:
        for batch in make_batches(train, np.arange(len(train)), args.batch_size, rng):
            ids, labels, mask = collate(train, batch, pad_id, device)
            logits, tgt, _ = answer_logits(model, ids, labels, mask)
            loss = F.cross_entropy(logits, tgt)
            (loss / args.grad_accum).backward()
            win_loss.append(loss.item())
            win_tok += int(mask.sum())
            micro += 1
            if micro % args.grad_accum:
                continue
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0:
                dt = time.time() - win_t
                record({"step": step, "loss": round(float(np.mean(win_loss)), 4), "grad_norm": round(grad_norm, 3),
                        "lr": sched.get_last_lr()[0], "tok_per_s": int(win_tok / dt),
                        "s_per_step": round(dt / args.log_every, 2),
                        "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                        "reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)})
                win_loss, win_tok, win_t = [], 0, time.time()
            if step % eval_every == 0 or step == total:
                periodic_eval(step)
                win_t = time.time()
            if step >= total:
                break

    kept = step
    if total > 0:
        if args.keep == "best" and best["step"] != step:
            set_peft_model_state_dict(model, {k: v.to(device) for k, v in best["state"].items()})
            kept = best["step"]
        model.save_pretrained(args.out)
    final = evaluate(model, val, np.arange(len(val)), args.batch_size * 2, pad_id, device)
    final["kept_step"] = kept
    answers = Counter(answer_of(val[i]) for i in range(len(val)))
    final["majority_answer_acc"] = round(answers.most_common(1)[0][1] / len(val), 4)
    final["majority_answer"] = tok.decode(list(answers.most_common(1)[0][0]))
    record({"step": step, "final_eval": final})

    model.eval()
    samples = []
    for i in rng.permutation(len(val))[:args.generate]:
        ex = val[int(i)]
        n = ex["labels"].count(-100)
        inp = torch.tensor([ex["input_ids"][:n]], device=device)
        with torch.no_grad():
            out = model.generate(input_ids=inp, attention_mask=torch.ones_like(inp), max_new_tokens=8,
                                 do_sample=False, use_cache=True, pad_token_id=pad_id)
        samples.append({"val_index": int(i), "teacher": tok.decode(ex["input_ids"][n:]),
                        "generated": tok.decode(out[0, n:])})
        print(samples[-1])
    final["generate"] = samples
    with open(os.path.join(args.out, "eval.json"), "w") as f:
        json.dump(final, f, indent=2)
    log.close()


if __name__ == "__main__":
    main()
