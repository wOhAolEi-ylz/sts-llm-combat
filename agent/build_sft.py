"""Turn decision logs (../data/macro_*.jsonl) into chat-format SFT data.

  # card rewards: imitate the teacher
  python build_sft.py --task card_reward --out ../data/sft_cards
  # card rewards, expert iteration: the policy's own picks from runs that went far
  python build_sft.py --task card_reward --label choice --policy llm --min-floor 30 --out ../data/sft_cards_ei1
  # combat: teacher labels on every logged combat state, including states reached by a
  # student policy during rollouts (DAgger-style)
  python build_sft.py --task combat --out ../data/sft_combat

Writes train.jsonl / val.jsonl ({"messages": [...], "meta": {...}}), split by run so no run
leaks across the split, plus stats.json. Prompts come from the same code the live agent uses.
"""
import argparse
import glob
import hashlib
import json
import os
from collections import Counter, defaultdict

import combat_prompts
import prompts

HERE = os.path.dirname(os.path.abspath(__file__))
RECORD_TYPE = {"card_reward": "decision", "combat": "combat_decision"}


def load(paths, rtype):
    decisions, outcomes = defaultdict(list), {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("type") == rtype:
                    decisions[r["run_id"]].append(r)
                elif r.get("type") == "run_end":
                    outcomes[r["run_id"]] = r
    return decisions, outcomes


def is_val(run_id, frac):
    h = int(hashlib.md5(run_id.encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < frac


def messages_for(task, r):
    if task == "card_reward":
        return prompts.card_reward_messages(r["state"], r["options"])
    return combat_prompts.combat_messages(r["state"], r["actions"])


def option_kind(task, r, target):
    if task == "card_reward":
        return "skip" if r["options"][target]["name"] == prompts.SKIP else "card"
    return r["actions"][target]["kind"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=sorted(RECORD_TYPE), default="card_reward")
    ap.add_argument("--inputs", nargs="*", default=glob.glob(os.path.join(HERE, "..", "data", "macro_*.jsonl")))
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", choices=["teacher", "choice"], default="teacher",
                    help="teacher = bottled_ai's pick, choice = what the acting policy picked")
    ap.add_argument("--policy", help="only decisions made by this policy (e.g. teacher, llm)")
    ap.add_argument("--min-floor", type=int, default=0, help="only runs that reached this floor")
    ap.add_argument("--wins-only", action="store_true")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--effects", action="store_true",
                    help="combat prompts with each action's immediate result (combat_prompts.use_effects); "
                         "play such a model with run_agent.py --prompt-effects")
    args = ap.parse_args()
    combat_prompts.use_effects(args.effects)

    decisions, outcomes = load(args.inputs, RECORD_TYPE[args.task])
    needs_outcome = args.min_floor > 0 or args.wins_only or args.task == "card_reward"
    os.makedirs(args.out, exist_ok=True)
    files = {s: open(os.path.join(args.out, s + ".jsonl"), "w", encoding="utf-8") for s in ("train", "val")}
    stats, kinds = Counter(), Counter()
    for run_id, recs in decisions.items():
        end = outcomes.get(run_id)
        if needs_outcome:
            if end is None:
                stats["runs_without_outcome"] += 1
                continue
            if end["floor"] < args.min_floor or (args.wins_only and not end["victory"]):
                stats["runs_filtered"] += 1
                continue
        split = "val" if is_val(run_id, args.val_frac) else "train"
        stats["runs_" + split] += 1
        for r in recs:
            if args.policy and r.get("policy") != args.policy:
                continue
            target = r["teacher_choice"] if args.label == "teacher" else r["choice"]
            if target is None:
                stats["no_label"] += 1
                continue
            msgs = messages_for(args.task, r)
            msgs.append({"role": "assistant", "content": prompts.answer_text(target)})
            meta = {"run_id": run_id, "floor": r["floor"], "policy": r.get("policy"), "label": args.label,
                    "fight_id": r.get("fight_id"), "attempt": r.get("attempt")}
            if end is not None:
                meta.update(run_floor=end["floor"], victory=end["victory"])
            files[split].write(json.dumps({"messages": msgs, "meta": meta}, ensure_ascii=False) + "\n")
            stats["examples_" + split] += 1
            kinds[option_kind(args.task, r, target)] += 1
    for f in files.values():
        f.close()
    stats.update({"label_" + k: v for k, v in kinds.items()})
    with open(os.path.join(args.out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(dict(stats), f, indent=2)
    print(json.dumps(dict(stats), indent=2))


if __name__ == "__main__":
    main()
