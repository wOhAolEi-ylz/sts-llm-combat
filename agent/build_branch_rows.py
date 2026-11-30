"""Turn branch-task results (run_agent.py --branch-tasks) into GRPO rows for train_grpo.py.

  python build_branch_rows.py --inputs ../data/branch/logs/macro_*_branch_run1-r0_* --out ../data/branch/run1-r0.jsonl

One group per task: the candidate actions tried at the same decision of the same fight, each
followed by the teacher to the end of the fight from the same game state and RNG, so reward
differences come from that one action. Each candidate becomes one row (prompt = the branch
state, completion = the candidate's action number) with advantage
    A = (r - mean) / max(std, --min-std)
over the group. The floor on std keeps tiny reward differences (a point or two of HP) from being
blown up to +-1 the way plain GRPO normalisation would. Tasks whose replay diverged from the
recording, and groups with fewer than two scored candidates or no reward spread, are dropped.
Rows have build_groups.py's shape: {"messages", "completion", "advantage", "reward", "meta"}.
Also reports how often the recorded policy's choice and the teacher's choice were the best
candidate (a direct check of where the teacher is beaten by one-step lookahead).
"""
import argparse
import glob
import json
import os
import statistics
from collections import Counter, defaultdict

import combat_prompts
import prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-std", type=float, default=0.05, help="floor on the group's reward std (in max-HP units)")
    ap.add_argument("--min-group", type=int, default=2)
    args = ap.parse_args()

    results = defaultdict(dict)     # task -> candidate -> branch_result (the last one wins)
    branch = {}                     # task -> the logged branch decision (state, actions)
    for path in sorted({p for pat in args.inputs for p in glob.glob(pat)}):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if '"branch_result"' in line:
                    r = json.loads(line)
                    results[r["task_id"]][r["candidate"]] = r
                elif '"branch_task"' in line:
                    r = json.loads(line)
                    if r.get("type") == "combat_decision":
                        branch.setdefault(r["branch_task"], r)

    stats = Counter()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as out:
        for task, res in sorted(results.items()):
            stats["tasks"] += 1
            if any(r.get("diverged") for r in res.values()):
                stats["tasks_diverged"] += 1
                continue
            scored = {c: r["reward"] for c, r in res.items() if r.get("reward") is not None and c is not None}
            d = branch.get(task)
            if d is None or len(scored) < args.min_group:
                stats["tasks_too_few_candidates"] += 1
                continue
            rewards = list(scored.values())
            mean, std = statistics.fmean(rewards), statistics.pstdev(rewards)
            best = max(rewards)
            src_choice = next((c for c, r in res.items() if r.get("src_choice")), None)
            src_teacher = next((c for c, r in res.items() if r.get("src_teacher")), None)
            if src_choice in scored:
                stats["recorded_choice_scored"] += 1
                stats["recorded_choice_best"] += scored[src_choice] >= best - 1e-9
            if src_teacher in scored:
                stats["teacher_choice_scored"] += 1
                stats["teacher_choice_best"] += scored[src_teacher] >= best - 1e-9
            if std < 1e-6:
                stats["groups_no_signal"] += 1
                continue
            stats["groups_used"] += 1
            messages = combat_prompts.combat_messages(d["state"], d["actions"])
            for c, rew in sorted(scored.items()):
                row = {"messages": messages, "completion": prompts.answer_text(c),
                       "advantage": round((rew - mean) / max(std, args.min_std), 4), "reward": rew,
                       "meta": {"task_id": task, "floor": d["floor"], "turn": d["turn"], "candidate": c,
                                "recorded_choice": src_choice, "teacher_choice": src_teacher,
                                "action": d["actions"][c]["cmd"], "group_size": len(scored)}}
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                stats["rows"] += 1
    print(json.dumps(dict(stats), indent=2))


if __name__ == "__main__":
    main()
