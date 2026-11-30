"""Full-run evaluation report: win rate and floor per policy on a fixed seed list, paired by seed.

  python full_report.py --names full-teacher full-sft14b full-dagger14b-d1 --ref full-teacher
  python full_report.py --names full-teacher full-sft14b --json ../data/eval/full_report.json

Reads the run_end records that scripts/record_runs.py --seeds-file logged for each --names entry
(data/record/macro_*_rec-<name>_SlayTheSpire_i*.jsonl; the first run_end per seed counts). With
the same seeds every policy meets the same maps, card offers and events, so the paired columns
(floor difference and win/loss counts on the seeds both played, against --ref) remove most of the
seed-to-seed variance that makes unpaired full-run numbers so noisy.

Columns: seeds played, wins, win rate with a 95% Wilson interval, mean floor +- standard error,
median floor, where the runs ended (act 1 = floors 1-17, act 2 = 18-34, act 3 = 35-51, win),
and vs --ref: mean floor difference +- SE over shared seeds, seeds only this policy won / only the
reference won.
"""
import argparse
import glob
import json
import math
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
RECORD = os.path.join(HERE, "..", "data", "record")
SEEDS = os.path.join(HERE, "..", "data", "eval", "seeds_full50.txt")


def load(name):
    """seed -> run_end record of the first finished run of that seed."""
    out = {}
    for path in sorted(glob.glob(os.path.join(RECORD, "macro_*_rec-%s_SlayTheSpire_i*.jsonl" % name))):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if '"run_end"' in line:
                    r = json.loads(line)
                    out.setdefault(r.get("seed"), r)
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def where(r):
    if r.get("victory"):
        return "win"
    f = r.get("floor") or 0
    return "act1" if f <= 17 else "act2" if f <= 34 else "act3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", required=True, help="record_runs.py --name of each policy")
    ap.add_argument("--ref", help="policy the others are paired against (default: the first)")
    ap.add_argument("--seeds", default=SEEDS, help="the seed list; only these seeds count")
    ap.add_argument("--json", help="also write the numbers here")
    args = ap.parse_args()
    with open(args.seeds, encoding="utf-8") as f:
        seeds = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    data = {n: {s: r for s, r in load(n).items() if s in seeds} for n in args.names}
    ref = args.ref or args.names[0]
    rows = []
    hdr = "%-22s %6s %5s %18s %13s %6s %5s %5s %5s %5s   %-26s" % (
        "policy", "seeds", "wins", "win rate (95% CI)", "mean floor", "median", "act1", "act2", "act3", "win",
        "vs %s: floor / only-won" % ref)
    print(hdr)
    for n in args.names:
        runs = data[n]
        floors = [r.get("floor") or 0 for r in runs.values()]
        wins = sum(bool(r.get("victory")) for r in runs.values())
        lo, hi = wilson(wins, len(runs))
        se = statistics.stdev(floors) / math.sqrt(len(floors)) if len(floors) > 1 else 0.0
        ends = {k: sum(where(r) == k for r in runs.values()) for k in ("act1", "act2", "act3", "win")}
        row = {"policy": n, "seeds": len(runs), "wins": wins, "win_rate": round(wins / max(1, len(runs)), 4),
               "win_rate_ci95": [round(lo, 4), round(hi, 4)], "mean_floor": round(statistics.fmean(floors), 2) if floors else None,
               "floor_se": round(se, 2), "median_floor": statistics.median(floors) if floors else None, "ended": ends}
        paired = ""
        if n != ref:
            common = sorted(set(runs) & set(data[ref]))
            if common:
                d = [(runs[s].get("floor") or 0) - (data[ref][s].get("floor") or 0) for s in common]
                dse = statistics.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else 0.0
                only_me = sum(bool(runs[s].get("victory")) and not data[ref][s].get("victory") for s in common)
                only_ref = sum(bool(data[ref][s].get("victory")) and not runs[s].get("victory") for s in common)
                row.update(paired_seeds=len(common), floor_diff=round(statistics.fmean(d), 2), floor_diff_se=round(dse, 2),
                           wins_only_this=only_me, wins_only_ref=only_ref)
                paired = "%+6.1f +- %4.1f (n=%d) / %d vs %d" % (statistics.fmean(d), dse, len(common), only_me, only_ref)
        rows.append(row)
        print("%-22s %3d/%-2d %5d %7.1f%% (%2.0f-%2.0f%%) %6.1f +- %4.1f %6s %5d %5d %5d %5d   %s" % (
            n, len(runs), len(seeds), wins, 100 * row["win_rate"], 100 * lo, 100 * hi,
            row["mean_floor"] or 0, se, row["median_floor"], ends["act1"], ends["act2"], ends["act3"], ends["win"], paired))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"seeds": len(seeds), "ref": ref, "policies": rows}, f, indent=2)


if __name__ == "__main__":
    main()
