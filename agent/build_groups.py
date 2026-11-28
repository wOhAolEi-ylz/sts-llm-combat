"""Export same-start rollout groups as GRPO-style training rows.

For every fight played G times (run_agent.py --combat-groups G), each attempt's reward
comes from its fight_end record (combat_prompts.fight_reward). The group-normalised
advantage A = (r - mean) / (std + eps) is attached to every decision of that attempt.
Groups whose rewards are all equal carry no signal and are dropped. Continuation replays
(attempt "cont") are not part of any group. Decisions where the LLM reply was unusable and
the teacher's choice was played instead (fallback) are not the policy's own samples, so they
are left out (the attempt's reward still counts for its group). An attempt with more than
--max-fallback of its decisions in fallback (for example after the connection to the model
server dropped) was mostly played by the teacher, so it is left out of its group altogether.

  python build_groups.py --out ../data/groups_round1.jsonl
  python build_groups.py --inputs ../data/grpo/logs/macro_*_train_run1-r0_* --out ../data/grpo/run1-r0.jsonl

Each output row: {"messages": [system, user], "completion": "<action number>",
"advantage": A, "reward": r, "meta": {...}}. An online GRPO trainer recomputes the
log-probabilities itself, so the rows don't store them.
"""
import argparse
import glob
import json
import os
import statistics
from collections import Counter, defaultdict

import combat_prompts
import prompts

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="*", default=glob.glob(os.path.join(HERE, "..", "data", "macro_*.jsonl")))
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-group", type=int, default=2, help="minimum scored attempts per group")
    ap.add_argument("--potion-cost", type=float, default=combat_prompts.POTION_COST)
    ap.add_argument("--death-reward", type=float, default=combat_prompts.DEATH_REWARD)
    ap.add_argument("--max-fallback", type=float, default=0.1,
                    help="drop attempts with a larger share of fallback decisions")
    args = ap.parse_args()

    ends = defaultdict(dict)          # fight_id -> attempt -> fight_end
    decisions = defaultdict(list)     # (fight_id, attempt) -> decisions
    for path in args.inputs:
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("type") == "fight_end" and isinstance(r.get("attempt"), int):
                    ends[r["fight_id"]][r["attempt"]] = r
                elif r.get("type") == "combat_decision" and isinstance(r.get("attempt"), int):
                    decisions[(r["fight_id"], r["attempt"])].append(r)

    stats = Counter()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as out:
        for fight_id, attempts in ends.items():
            scored = {k: combat_prompts.fight_reward(e, args.potion_cost, args.death_reward)
                      for k, e in attempts.items()}
            scored = {k: v for k, v in scored.items() if v is not None}
            for k in list(scored):
                ds = decisions.get((fight_id, k), [])
                if ds and sum(bool(d.get("fallback")) for d in ds) > args.max_fallback * len(ds):
                    del scored[k]
                    stats["attempts_fallback_dropped"] += 1
            if len(scored) < args.min_group:
                stats["groups_too_small"] += 1
                continue
            rewards = list(scored.values())
            mean, std = statistics.fmean(rewards), statistics.pstdev(rewards)
            if std < 1e-6:
                stats["groups_no_signal"] += 1
                continue
            stats["groups_used"] += 1
            for k, rew in scored.items():
                adv = (rew - mean) / (std + 1e-6)
                for d in decisions.get((fight_id, k), []):
                    if d.get("fallback"):
                        stats["rows_fallback_dropped"] += 1
                        continue
                    row = {"messages": combat_prompts.combat_messages(d["state"], d["actions"]),
                           "completion": prompts.answer_text(d["choice"]),
                           "advantage": round(adv, 4), "reward": rew,
                           "meta": {"fight_id": fight_id, "attempt": k, "floor": d["floor"],
                                    "turn": d["turn"], "policy": d.get("policy"),
                                    "outcome": attempts[k]["outcome"], "group_size": len(scored)}}
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stats["rows"] += 1
    print(json.dumps(dict(stats), indent=2))


if __name__ == "__main__":
    main()
