"""Pick branch points in recorded fights for single-decision GRPO (scripts/branch_grpo.py).

  python make_branch_tasks.py --inputs ../data/dagger/logs/macro_*_eval_dagger14b-d0_* \
      --out ../runs/branch/run1/tasks_r0.jsonl --tasks 500

A recorded fight is a complete sequence of combat_decision records (one play of a banked fight,
attempt 0) from a log: the student's DAgger collection logs, or the teacher's collection logs
(data/macro_*.jsonl). For each chosen decision i of a fight, the task holds what the agent
needs to get back there and branch (agent/combat_handlers.BranchController):
  prefix        the actions played at decisions 0..i-1 as action keys (card, cost, target; not
                hand positions), replayed after reloading the fight
  prefix_teacher  per prefix decision, whether the recording played the teacher's own action
                there (the replay then asks the teacher again; see BranchPolicy)
  fingerprints  the state fingerprints at decisions 0..i, checked during the replay
  candidates    the actions to try at decision i ({"key", "src_choice", "src_teacher"}): all
                legal ones up to --max-candidates, the recorded and the teacher's choice always
Decisions where the recorded policy and the teacher disagree are picked first (that is where
the student needs to learn which is better), then others at random, at most --per-fight per
fight. Fights from the validation runs that the held-out set comes from, and the held-out
fights themselves, are never used.
"""
import argparse
import glob
import json
import os
import random
from collections import defaultdict

from build_sft import is_val
from combat_prompts import action_key, fingerprint

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def run_of(fight_id):
    return fight_id.split("~")[0].rsplit("_f", 1)[0]


def load_fights(paths):
    """{(log, fight_id): [decisions in order]} for attempt-0 plays that reached a fight_end."""
    decisions, ended = defaultdict(list), set()
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if '"combat_decision"' not in line and '"fight_end"' not in line:
                    continue
                r = json.loads(line)
                if r.get("attempt") != 0:
                    continue
                key = (path, r.get("fight_id"))
                if r.get("type") == "combat_decision":
                    decisions[key].append(r)
                elif r.get("type") == "fight_end" and r.get("outcome") in ("win", "death"):
                    ended.add(key)
    return {k: v for k, v in decisions.items() if k in ended and v and k[1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True, help="decision logs with complete recorded fights")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", type=int, default=500, help="number of branch points")
    ap.add_argument("--per-fight", type=int, default=2, help="at most this many branch points per fight")
    ap.add_argument("--max-candidates", type=int, default=8)
    ap.add_argument("--eval-fights", default=os.path.join(DATA, "eval", "fights.jsonl"),
                    help="held-out fights, never used")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    with open(args.eval_fights, encoding="utf-8") as f:
        held_out = {json.loads(line)["fight_id"] for line in f if line.strip()}
    bank_dir = os.path.join(DATA, "fight_bank")
    paths = sorted({p for pat in args.inputs for p in glob.glob(pat)})
    fights = load_fights(paths)
    stats = defaultdict(int)
    picks, seen = [], set()      # picks: (priority, rank, random key, task)
    for (path, fid), decs in sorted(fights.items()):
        base = fid.split("~")[0]
        if base in seen:         # one recorded play per banked fight, so task ids stay unique
            stats["fights_duplicate_skipped"] += 1
            continue
        seen.add(base)
        if base in held_out or is_val(run_of(base), args.val_frac):
            stats["fights_held_out_skipped"] += 1
            continue
        bank_file = base + ".autosave"
        if not os.path.isfile(os.path.join(bank_dir, bank_file)):
            stats["fights_without_bank"] += 1
            continue
        if any(d.get("choice") is None or d.get("fallback") for d in decs):
            stats["fights_with_fallbacks_skipped"] += 1
            continue
        stats["fights"] += 1
        order = list(range(len(decs)))
        rng.shuffle(order)
        disagree = [i for i in order if decs[i].get("teacher_choice") is not None
                    and decs[i]["teacher_choice"] != decs[i]["choice"]]
        rest = [i for i in order if i not in disagree]
        for rank, i in enumerate((disagree + rest)[:args.per_fight]):
            d = decs[i]
            acts = d["actions"]
            must = [d["choice"]] + ([d["teacher_choice"]] if d.get("teacher_choice") is not None else [])
            others = [j for j in range(len(acts)) if j not in must]
            rng.shuffle(others)
            others.sort(key=lambda j: acts[j]["kind"] == "potion")    # cards and end turn before potions
            cands = list(dict.fromkeys(must)) + others
            cands = cands[:max(args.max_candidates, len(set(must)))]
            task = {
                "fight_id": "%s#%d" % (base, i), "source_fight": base, "bank_file": bank_file,
                "floor": d["floor"], "room_type": d["state"].get("room_type"), "turn": d["turn"], "decision": i,
                "prefix": [action_key(decs[j]["actions"][decs[j]["choice"]], decs[j]["state"]) for j in range(i)],
                "prefix_teacher": [decs[j].get("teacher_choice") is not None
                                   and decs[j]["teacher_choice"] == decs[j]["choice"] for j in range(i)],
                "fingerprints": [fingerprint(decs[j]["state"]) for j in range(i + 1)],
                "candidates": [{"key": action_key(acts[c], d["state"]), "src_choice": c == d["choice"],
                                "src_teacher": c == d.get("teacher_choice")} for c in cands],
                "choice": d["choice"], "teacher_choice": d.get("teacher_choice"),
                "policy": d.get("policy"), "source_log": os.path.basename(path),
            }
            picks.append((0 if i in disagree else 1, rank, rng.random(), task))
    picks.sort(key=lambda p: p[:3])
    tasks = [p[3] for p in picks[:args.tasks]]
    rng.shuffle(tasks)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks)
    stats.update(tasks=len(tasks), tasks_disagreement=sum(t["teacher_choice"] not in (None, t["choice"]) for t in tasks),
                 candidates=sum(len(t["candidates"]) for t in tasks),
                 replay_decisions=sum(len(t["prefix"]) * len(t["candidates"]) for t in tasks))
    print(json.dumps(dict(stats), indent=2))


if __name__ == "__main__":
    main()
