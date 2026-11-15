"""Tokenize chat-format SFT data (build_sft.py output) with the model's chat template, loss on the answer only.

  python tokenize_sft.py ../data/sft_combat                  # Qwen3 tokenizer, max 1024 tokens
  python tokenize_sft.py ../data/sft_cards --tokenizer Qwen/Qwen3-4B --max-len 1024

Each example is the chat template applied to its messages with enable_thinking=False, the same
rendering the live agent gets from vLLM with run_agent.py --no-think (Qwen3 then puts an empty
<think></think> block in front of the answer). System/user tokens and the assistant header are
masked out of the loss (label -100), so only the answer and its end-of-turn token are trained:
"5<|im_end|>", or three tokens for two-digit numbers since Qwen splits numbers into digits.

Writes next to the input, per split:
  <split>.tok.npz    tokens int32[total]  every example's input_ids, concatenated
                     offsets int64[n+1]   example i is tokens[offsets[i]:offsets[i+1]]
                     prompt_len int32[n]  the first prompt_len[i] tokens of example i are not trained
  <split>.tok.meta.jsonl  the build_sft.py "meta" of each kept example, in the same order
  tokenize_stats.json     lengths, answer token counts, dropped examples, tokenizer used
Load with TokenizedSFT(path), which gives {"input_ids", "labels"} per example.
Examples longer than --max-len are dropped (never truncated: the answer is at the end).
"""
import argparse
import json
import os

import numpy as np

END = "<|im_end|>"  # end-of-turn token of the Qwen chat template


def render(tok, messages):
    """(prompt text up to and including the assistant header, full text ending at the answer's END)."""
    kw = {"tokenize": False, "enable_thinking": False}
    prompt = tok.apply_chat_template(messages[:-1], add_generation_prompt=True, **kw)
    full = tok.apply_chat_template(messages, **kw)
    full = full[:full.rindex(END) + len(END)]  # drop what the template adds after the last turn
    if not full.startswith(prompt):
        raise ValueError("the full chat does not start with the generation prompt:\n%r\n%r" % (prompt, full))
    return prompt, full


def encode_split(tok, path, max_len):
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    prompts, fulls = zip(*(render(tok, r["messages"]) for r in rows))
    p_ids = tok(list(prompts), add_special_tokens=False)["input_ids"]
    f_ids = tok(list(fulls), add_special_tokens=False)["input_ids"]
    seqs, plen, metas, dropped = [], [], [], 0
    for i, (r, p, f) in enumerate(zip(rows, p_ids, f_ids)):
        if f[:len(p)] != p:
            raise ValueError("example %d: prompt tokens are not a prefix of the full chat" % i)
        answer = tok.decode(f[len(p):])
        if answer != r["messages"][-1]["content"] + END:
            raise ValueError("example %d: trained part decodes to %r" % (i, answer))
        if len(f) > max_len:
            dropped += 1
            continue
        seqs.append(np.asarray(f, dtype=np.int32))
        plen.append(len(p))
        metas.append(r.get("meta"))
    lens = np.array([len(s) for s in seqs])
    offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    arrays = {"tokens": np.concatenate(seqs), "offsets": offsets, "prompt_len": np.array(plen, dtype=np.int32)}
    answer_lens = lens - arrays["prompt_len"]
    stats = {
        "examples": len(seqs), "dropped_too_long": dropped, "tokens": int(lens.sum()),
        "trained_tokens": int(answer_lens.sum()),
        "seq_len": {"mean": round(float(lens.mean()), 1), "p50": int(np.median(lens)),
                    "p90": int(np.percentile(lens, 90)), "p99": int(np.percentile(lens, 99)), "max": int(lens.max())},
        "answer_tokens": {int(k): int(v) for k, v in zip(*np.unique(answer_lens, return_counts=True))},
    }
    return arrays, metas, stats


class TokenizedSFT:
    """A <split>.tok.npz as a dataset: ds[i] -> {"input_ids": [...], "labels": [...]}, prompt labels -100."""

    def __init__(self, path):
        z = np.load(path)
        self.tokens, self.offsets, self.prompt_len = z["tokens"], z["offsets"], z["prompt_len"]

    def __len__(self):
        return len(self.prompt_len)

    def __getitem__(self, i):
        ids = self.tokens[self.offsets[i]:self.offsets[i + 1]].tolist()
        n = int(self.prompt_len[i])
        return {"input_ids": ids, "labels": [-100] * n + ids[n:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sft_dir", help="a build_sft.py output folder (train.jsonl / val.jsonl)")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-4B", help="Hugging Face id or local path")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--show", type=int, default=1, help="print this many decoded examples, trained part marked")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    all_stats = {"tokenizer": args.tokenizer, "vocab_size": len(tok), "max_len": args.max_len}
    for split in ("train", "val"):
        path = os.path.join(args.sft_dir, split + ".jsonl")
        if not os.path.isfile(path):
            continue
        arrays, metas, stats = encode_split(tok, path, args.max_len)
        out = os.path.join(args.sft_dir, split + ".tok")
        np.savez_compressed(out + ".npz", **arrays)
        with open(out + ".meta.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(m, ensure_ascii=False) + "\n" for m in metas)
        all_stats[split] = stats
        ds = TokenizedSFT(out + ".npz")
        for i in range(min(args.show, len(ds)) if split == "train" else 0):
            ex = ds[i]
            n = ex["labels"].count(-100)
            print(tok.decode(ex["input_ids"][:n]) + "[[" + tok.decode(ex["input_ids"][n:]) + "]]\n")
    with open(os.path.join(args.sft_dir, "tokenize_stats.json"), "w", encoding="utf-8") as f:
        json.dump(all_stats, f, indent=2)
    print(json.dumps(all_stats, indent=2))


if __name__ == "__main__":
    main()
