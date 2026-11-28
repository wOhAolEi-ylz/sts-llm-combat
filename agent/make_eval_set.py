"""Pick a fixed, held-out set of banked fights for evaluating combat policies.

  python make_eval_set.py                          # -> ../data/eval/fights.jsonl, 240 fights
  python make_eval_set.py --size 300 --seed 1 --out ../data/eval/fights_300.jsonl

Fights come only from validation runs (build_sft.is_val, the same split as the SFT data), so
no model trained on the SFT train split has seen them, and GRPO trains on fights from train
runs only. Every elite and boss fight of those runs is kept; the rest of the set is normal
monster fights, sampled per act in proportion to how often each act occurs. The order is
shuffled with a fixed seed, so round-robin shards (scripts/run_eval.py) get a similar mix.

Each line: fight_id, bank_file (in data/fight_bank), act, floor, room_type, monsters,
start_hp, max_hp, start_potions, and the teacher's original result under "teacher"
(end_hp, outcome, reward, potions_used, turns, decisions). A teacher replay should reproduce it.
"""
import argparse
import glob
import json
import os
import random
import statistics
from collections import Counter, defaultdict

from build_sft import is_val

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="*", default=glob.glob(os.path.join(DATA, "macro_*.jsonl")))
    ap.add_argument("--out", default=os.path.join(DATA, "eval", "fights.jsonl"))
    ap.add_argument("--size", type=int, default=240)
    ap.add_argument("--val-frac", type=float, default=0.1, help="must match build_sft.py")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    fights = []
    for path in args.inputs:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if '"fight_end"' not in line:
                    continue
                r = json.loads(line)
                # Only the teacher's own first play of a banked fight from a validation run.
                if (r.get("type") != "fight_end" or r.get("attempt") != 0 or not r.get("bank")
                        or r.get("combat_policy") != "teacher" or not is_val(r["run_id"], args.val_frac)):
                    continue
                if not os.path.isfile(os.path.join(DATA, "fight_bank", os.path.basename(r["bank"]))):
                    continue
                fights.append(r)

    rng = random.Random(args.seed)
    keep = [r for r in fights if r["room_type"] != "MonsterRoom"]
    normal = defaultdict(list)
    for r in fights:
        if r["room_type"] == "MonsterRoom":
            normal[r["act"]].append(r)
    n_normal = max(0, args.size - len(keep))
    total_normal = sum(len(v) for v in normal.values())
    for act in sorted(normal):
        pool = sorted(normal[act], key=lambda r: r["fight_id"])
        k = min(len(pool), round(n_normal * len(pool) / max(1, total_normal)))
        keep += rng.sample(pool, k)
    keep.sort(key=lambda r: r["fight_id"])
    rng.shuffle(keep)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as out:
        for r in keep:
            out.write(json.dumps({
                "fight_id": r["fight_id"], "bank_file": os.path.basename(r["bank"]),
                "act": r["act"], "floor": r["floor"], "room_type": r["room_type"], "monsters": r["monsters"],
                "start_hp": r["start_hp"], "max_hp": r["max_hp"], "start_potions": r["start_potions"],
                "teacher": {k: r.get(k) for k in ("end_hp", "outcome", "reward", "potions_used", "turns", "decisions")},
            }, ensure_ascii=False) + "\n")

    rewards = [r["reward"] for r in keep if r.get("reward") is not None]
    print(json.dumps({
        "out": os.path.abspath(args.out), "candidates": len(fights),
        "validation_runs": len({r["run_id"] for r in fights}), "fights": len(keep),
        "by_act_room": {"%s %s" % k: v for k, v in sorted(Counter((r["act"], r["room_type"]) for r in keep).items())},
        "teacher_mean_reward": round(statistics.fmean(rewards), 4) if rewards else None,
        "teacher_deaths": sum(r["outcome"] == "death" for r in keep),
    }, indent=2))


if __name__ == "__main__":
    main()
