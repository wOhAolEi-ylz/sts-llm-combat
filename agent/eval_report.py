"""Summarise held-out fight evaluations (scripts/run_eval.py) and compare policies on the same fights.

  python eval_report.py                                   # every name found in data/eval/logs
  python eval_report.py --names teacher random end_turn --ref teacher
  python eval_report.py --json ../data/eval/report.json   # also save the numbers

Per policy (name = run_eval.py --name):
  fights     fights with a result (out of the eval set)
  reward     mean fight reward: HP change / max HP - 0.05 per potion; death -1.5.
             A timeout (no result within the decision limit) is scored as a death here.
  survive    share of fights won
  hp_lost    mean HP lost in won fights, % of max HP
  potions    potions drunk per fight
  by room    mean reward in normal, elite and boss fights
  agree      share of the policy's decisions equal to the teacher's choice
  vs ref     paired mean reward difference to --ref on the fights both finished, with its
             standard error (mean of per-fight differences)
For the teacher itself, `replay` is the share of fights whose end HP matches the original
teacher play recorded in the eval set (checks that replays are faithful).
"""
import argparse
import glob
import json
import math
import os
import statistics
from collections import defaultdict

import combat_prompts

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL = os.path.join(HERE, "..", "data", "eval")
ROOMS = [("MonsterRoom", "normal"), ("MonsterRoomElite", "elite"), ("MonsterRoomBoss", "boss")]


def score(r):
    rew = combat_prompts.fight_reward(r)
    return combat_prompts.DEATH_REWARD if rew is None else rew


def load(logs_dir):
    """name -> {"results": {fight_id: eval_result}, "decisions": n, "agree": n}"""
    out = defaultdict(lambda: {"results": {}, "decisions": 0, "agree": 0})
    for path in sorted(glob.glob(os.path.join(logs_dir, "macro_*_eval_*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for line in f:
                head = line
                if '"eval_result"' not in head and '"combat_decision"' not in head:
                    continue
                r = json.loads(line)
                d = out[r.get("tag") or "?"]
                if r["type"] == "eval_result":
                    d["results"][r["eval_fight"]] = r
                elif r["type"] == "combat_decision" and r.get("teacher_choice") is not None:
                    d["decisions"] += 1
                    d["agree"] += r["choice"] == r["teacher_choice"]
    return out


def mean(xs):
    return round(statistics.fmean(xs), 4) if xs else None


def summarise(d, fights, ref):
    res = d["results"]
    rows = [res[f] for f in fights if f in res]
    s = {"fights": len(rows), "of": len(fights),
         "reward": mean([score(r) for r in rows]),
         "survive": mean([r["outcome"] == "win" for r in rows]),
         "timeouts": sum(r["outcome"] == "timeout" for r in rows),
         "hp_lost_pct": mean([100 * (r["start_hp"] - r["end_hp"]) / max(1, r["max_hp"])
                              for r in rows if r["outcome"] == "win"]),
         "potions": mean([r.get("potions_used", 0) for r in rows]),
         "agree": round(d["agree"] / d["decisions"], 4) if d["decisions"] else None}
    for room, label in ROOMS:
        s["reward_" + label] = mean([score(r) for r in rows if r["room_type"] == room])
    if ref is not None:
        common = [f for f in fights if f in res and f in ref["results"]]
        diffs = [score(res[f]) - score(ref["results"][f]) for f in common]
        s["vs_ref"] = mean(diffs)
        s["vs_ref_se"] = round(statistics.stdev(diffs) / math.sqrt(len(diffs)), 4) if len(diffs) > 1 else None
        s["vs_ref_fights"] = len(common)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="*", help="default: all names in the logs")
    ap.add_argument("--ref", default="teacher", help="paired comparison against this name, if present")
    ap.add_argument("--fights", default=os.path.join(EVAL, "fights.jsonl"))
    ap.add_argument("--logs", default=os.path.join(EVAL, "logs"))
    ap.add_argument("--json", help="also write the summary here")
    args = ap.parse_args()

    with open(args.fights, encoding="utf-8") as f:
        eval_set = {e["fight_id"]: e for e in map(json.loads, f) if e}
    fights = list(eval_set)
    data = load(args.logs)
    names = args.names or sorted(data)
    ref = data.get(args.ref) if args.ref in data else None
    report = {}
    for name in names:
        if name not in data:
            print("no results for %r" % name)
            continue
        s = summarise(data[name], fights, ref if name != args.ref else None)
        if name == args.ref or name == "teacher":
            res = data[name]["results"]
            same = [res[f]["end_hp"] == eval_set[f]["teacher"]["end_hp"] for f in fights if f in res]
            s["replay_match"] = mean(same)
        report[name] = s

    cols = ["fights", "reward", "survive", "timeouts", "hp_lost_pct", "potions",
            "reward_normal", "reward_elite", "reward_boss", "agree", "vs_ref", "vs_ref_se", "replay_match"]
    width = max([len(n) for n in report] + [6])
    print("%-*s " % (width, "policy") + " ".join("%12s" % c for c in cols))
    for name, s in report.items():
        cells = []
        for c in cols:
            v = s.get(c)
            cells.append("%12s" % ("-" if v is None else ("%d/%d" % (v, s["of"]) if c == "fights" else v)))
        print("%-*s " % (width, name) + " ".join(cells))
    orig = [e["teacher"]["reward"] for e in eval_set.values() if e["teacher"].get("reward") is not None]
    print("(original teacher plays of these %d fights: mean reward %.4f)" % (len(fights), statistics.fmean(orig)))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
