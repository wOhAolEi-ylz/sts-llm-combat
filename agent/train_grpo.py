"""One GRPO update of a LoRA policy on rollout groups (build_groups.py output).

  python train_grpo.py ../data/grpo/run1_r0.jsonl --adapter ../runs/sft14b --ref ../runs/sft14b \
      --out ../runs/grpo/run1/r1 --model Qwen/Qwen3-14B

Each input row is one decision of one attempt: the prompt messages, the action number the policy
sampled, and the attempt's group-normalised advantage A. The loss is GRPO's clipped surrogate over
the answer tokens (the digits and the end-of-turn token) plus a KL penalty to the reference policy,
using the k3 estimator from the DeepSeekMath paper:

    ratio = exp(logp - logp_old)
    loss  = -min(ratio * A, clip(ratio, 1 - eps, 1 + eps) * A)
            + beta * (exp(logp_ref - logp) - (logp_ref - logp) - 1)

averaged over the answer tokens of a row, then over rows. logp_old is the policy that played the
rollouts (the --adapter being updated; the rollout server ran this same adapter), computed here
before any update, so the ratio starts at 1 and the clip only acts once several optimizer steps
have moved the policy. logp_ref comes from the --ref adapter (normally the SFT adapter), computed
once. All log-probabilities use logits / --temperature, the sampling temperature of the rollouts.

Writes the updated adapter to --out, plus args.json, train_log.jsonl and stats.json (mean ratio,
clipped share, KL to the old and the reference policy, entropy of the first answer token).
Same GPU memory handling as train_lora.py (--max-vram-gb).
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from tokenize_sft import render
from train_lora import answer_logits, cap_vram, collate, make_batches


class Rows:
    """Tokenized rollout rows, shaped like tokenize_sft.TokenizedSFT for make_batches/collate."""

    def __init__(self, tok, rows, max_len):
        seqs, plen, self.adv, self.keep = [], [], [], []
        for i, r in enumerate(rows):
            prompt, full = render(tok, r["messages"] + [{"role": "assistant", "content": r["completion"]}])
            p = tok(prompt, add_special_tokens=False)["input_ids"]
            f = tok(full, add_special_tokens=False)["input_ids"]
            if f[:len(p)] != p or len(f) > max_len:
                continue
            seqs.append(np.asarray(f, dtype=np.int32))
            plen.append(len(p))
            self.adv.append(float(r["advantage"]))
            self.keep.append(i)
        self.tokens = np.concatenate(seqs)
        self.offsets = np.concatenate([[0], np.cumsum([len(s) for s in seqs])]).astype(np.int64)
        self.prompt_len = np.array(plen, dtype=np.int32)
        self.adv = np.array(self.adv, dtype=np.float32)

    def __len__(self):
        return len(self.prompt_len)

    def __getitem__(self, i):
        ids = self.tokens[self.offsets[i]:self.offsets[i + 1]].tolist()
        n = int(self.prompt_len[i])
        return {"input_ids": ids, "labels": [-100] * n + ids[n:]}


def token_logps(model, ds, batch, pad_id, device, temperature):
    """(log-prob of each answer token [N], row-in-batch of each [N], first-token entropy [B], logits)."""
    ids, labels, mask = collate(ds, batch, pad_id, device)
    logits, tgt, row = answer_logits(model, ids, labels, mask)
    logp_all = F.log_softmax(logits / temperature, dim=-1)
    logp = logp_all.gather(1, tgt[:, None])[:, 0]
    return logp, row, logp_all


@torch.no_grad()
def all_logps(model, ds, bs, pad_id, device, temperature):
    """Per-row arrays of answer-token log-probs under the current weights."""
    model.eval()
    out = [None] * len(ds)
    for batch in make_batches(ds, np.arange(len(ds)), bs):
        logp, row, _ = token_logps(model, ds, batch, pad_id, device, temperature)
        logp, row = logp.float().cpu().numpy(), row.cpu().numpy()
        for j, i in enumerate(batch):
            out[int(i)] = logp[row == j]
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", nargs="+", help="build_groups.py output file(s)")
    ap.add_argument("--adapter", required=True, help="policy LoRA adapter that played the rollouts")
    ap.add_argument("--ref", help="reference adapter for the KL term (default: --adapter)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=8, help="rows per micro-batch")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=1, help="passes over the rows")
    ap.add_argument("--clip", type=float, default=0.2, help="PPO/GRPO clip range eps")
    ap.add_argument("--beta", type=float, default=0.04, help="KL coefficient (0: no reference model)")
    ap.add_argument("--temperature", type=float, default=1.0, help="sampling temperature of the rollouts")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--max-vram-gb", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.ref = args.ref or args.adapter

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    cap_vram(args.max_vram_gb)
    t0 = time.time()

    rows = []
    for path in args.rows:
        with open(path, encoding="utf-8") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ds = Rows(tok, rows, args.max_len)
    print("%d rows (%d dropped), mean |A| %.3f" % (len(ds), len(rows) - len(ds), float(np.abs(ds.adv).mean())),
          flush=True)

    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    base.config.use_cache = False
    eval_bs = args.batch_size * 2
    ref_logp = None
    if args.beta > 0 and os.path.abspath(args.ref) != os.path.abspath(args.adapter):
        model = PeftModel.from_pretrained(base, args.ref)
        ref_logp = all_logps(model, ds, eval_bs, pad_id, device, args.temperature)
        base = model.unload()
        print("reference log-probs done (%.0f s)" % (time.time() - t0), flush=True)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=True)
    # No dropout: the ratio must compare the same function before and after the update. (The
    # model stays in train mode, which gradient checkpointing needs.)
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    old_logp = all_logps(model, ds, eval_bs, pad_id, device, args.temperature)
    if ref_logp is None:
        ref_logp = old_logp
    print("old log-probs done (%.0f s)" % (time.time() - t0), flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, fused=True)
    log = open(os.path.join(args.out, "train_log.jsonl"), "w")
    adv = torch.tensor(ds.adv, device=device)
    totals = {k: [] for k in ("loss", "ratio", "clipped", "kl_old", "kl_ref", "entropy")}
    win = {k: [] for k in totals}
    step, micro = 0, 0
    steps_total = args.epochs * math.ceil(math.ceil(len(ds) / args.batch_size) / args.grad_accum)
    model.train()
    for epoch in range(args.epochs):
        for batch in make_batches(ds, np.arange(len(ds)), args.batch_size, rng):
            logp, row, logp_all = token_logps(model, ds, batch, pad_id, device, args.temperature)
            old = torch.tensor(np.concatenate([old_logp[int(i)] for i in batch]), device=device)
            ref = torch.tensor(np.concatenate([ref_logp[int(i)] for i in batch]), device=device)
            a = adv[torch.as_tensor(batch, device=device)][row]
            ratio = torch.exp(logp - old)
            surrogate = torch.minimum(ratio * a, torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * a)
            d = ref - logp
            kl_ref = torch.exp(d) - d - 1
            per_tok = -surrogate + args.beta * kl_ref
            n_rows = len(batch)
            counts = torch.zeros(n_rows, device=device).index_add_(0, row, torch.ones_like(per_tok))
            per_row = torch.zeros(n_rows, device=device).index_add_(0, row, per_tok) / counts.clamp(min=1)
            loss = per_row.mean()
            (loss / args.grad_accum).backward()
            with torch.no_grad():
                first = torch.ones_like(row, dtype=torch.bool)
                first[1:] = row[1:] != row[:-1]
                ent = -(logp_all[first].exp() * logp_all[first]).sum(-1).mean()
                stats = {"loss": loss.item(), "ratio": ratio.mean().item(),
                         "clipped": ((ratio - 1).abs() > args.clip).float().mean().item(),
                         "kl_old": (old - logp).mean().item(), "kl_ref": kl_ref.mean().item(),
                         "entropy": ent.item()}
            for k, v in stats.items():
                win[k].append(v)
                totals[k].append(v)
            micro += 1
            if micro % args.grad_accum:
                continue
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0 or step == steps_total:
                rec = {"step": step, "epoch": epoch, "grad_norm": round(grad_norm, 4),
                       **{k: round(float(np.mean(v)), 5) for k, v in win.items()}, "t": round(time.time() - t0, 1)}
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                win = {k: [] for k in totals}
        if micro % args.grad_accum:   # leftover micro-batches at the end of an epoch
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1

    model.save_pretrained(args.out)
    summary = {"rows": len(ds), "rows_dropped": len(rows) - len(ds), "steps": step,
               **{k: round(float(np.mean(v)), 5) for k, v in totals.items() if v},
               "mean_reward": round(float(np.mean([r["reward"] for r in rows])), 4) if rows else None,
               "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
