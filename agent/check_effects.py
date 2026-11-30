"""How often combat_effects' simulated card play matches what the game did.

For every logged card play that is followed by another decision in the same fight and turn, the
state bottled_ai's calculator predicts after the play is compared with the next logged state:
each living enemy's HP and block, and the player's HP, block and energy.

  python check_effects.py                                   # the SFT source logs (../data/macro_*.jsonl)
  python check_effects.py --inputs "../data/eval/logs/macro_*_eval_teacher_*.jsonl" --show 10

Plays whose next state has a different enemy list (splits, summons) are skipped. Mismatches also
come from things outside the play itself: random effects, bottled_ai's simplifications and the
hidden draw pile.
"""
import argparse
import glob
import json
import os
import re
from collections import Counter, defaultdict

import combat_effects as fx

HERE = os.path.dirname(os.path.abspath(__file__))


def fields(st, n_enemies):
    """Comparable numbers of a bottled_ai BattleState (enemies at their logged indexes; dead ones 0)."""
    hp, block = [0] * n_enemies, [0] * n_enemies
    for i, m in zip(st.index_map, st.monsters):
        hp[i], block[i] = max(0, m.current_hp), m.block
    return {"enemy_hp": hp, "enemy_block": block,
            "hp": st.player.current_hp, "block": st.player.block, "energy": st.player.energy}


def logged_fields(s):
    return {"enemy_hp": [max(0, m["hp"] or 0) if m["alive"] else 0 for m in s["monsters"]],
            "enemy_block": [m["block"] or 0 for m in s["monsters"]],
            "hp": s["player"]["hp"], "block": s["player"]["block"], "energy": s["player"]["energy"]}


def compare(pred, real, alive):
    """Names of the fields that differ (enemy fields only for enemies alive before the play), and
    the largest absolute difference."""
    bad, worst = [], 0
    for k in ("enemy_hp", "enemy_block"):
        d = [abs(p - r) for p, r, a in zip(pred[k], real[k], alive) if a]
        if any(d):
            bad.append(k)
            worst = max(worst, max(d))
    for k in ("hp", "block", "energy"):
        if pred[k] != real[k]:
            bad.append(k)
            worst = max(worst, abs(pred[k] - real[k]))
    return bad, worst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="+", default=[os.path.join(HERE, "..", "data", "macro_*.jsonl")])
    ap.add_argument("--max-plays", type=int, default=0, help="stop after this many checked plays (0: all)")
    ap.add_argument("--show", type=int, default=5, help="mismatch examples per card in the report")
    ap.add_argument("--json", help="write the summary here")
    args = ap.parse_args()

    paths = sorted({p for pat in args.inputs for p in glob.glob(pat)})
    total, skipped, unknown, errors = Counter(), Counter(), Counter(), Counter()
    by_card, field_bad = defaultdict(Counter), Counter()
    examples = defaultdict(list)
    done = False
    for path in paths:
        prev = None
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("type") != "combat_decision":
                    if r.get("type") in ("fight_end", "eval_result", "run_end"):
                        prev = None
                    continue
                if prev is not None and (prev["run_id"], prev.get("fight_id"), prev.get("attempt"), prev["turn"]) \
                        == (r["run_id"], r.get("fight_id"), r.get("attempt"), r["turn"]):
                    check(prev, r, total, skipped, unknown, errors, by_card, field_bad, examples, args.show)
                    if args.max_plays and total["checked"] >= args.max_plays:
                        done = True
                        break
                prev = r
        if done:
            break

    n = total["checked"]
    summary = {"plays_checked": n, "exact": total["exact"], "exact_frac": round(total["exact"] / max(n, 1), 4),
               "within_2_frac": round(total["within_2"] / max(n, 1), 4),
               "field_mismatch_frac": {k: round(v / max(n, 1), 4) for k, v in field_bad.items()},
               "skipped": dict(skipped), "not_modelled": dict(unknown.most_common()),
               "errors": dict(errors.most_common()),
               "by_card": {c: {"plays": k["checked"], "exact_frac": round(k["exact"] / k["checked"], 3)}
                           for c, k in sorted(by_card.items(), key=lambda kv: -kv[1]["checked"])}}
    print("checked %d plays: %d exact (%.1f%%), every number within 2: %.1f%%"
          % (n, total["exact"], 100 * summary["exact_frac"], 100 * summary["within_2_frac"]))
    print("field mismatch rates:", summary["field_mismatch_frac"])
    print("skipped:", dict(skipped), " not modelled:", dict(unknown.most_common(10)), " errors:", dict(errors))
    print("\n%-22s %7s %7s" % ("card", "plays", "exact"))
    for c, k in sorted(by_card.items(), key=lambda kv: -kv[1]["checked"]):
        print("%-22s %7d %6.1f%%" % (c, k["checked"], 100 * k["exact"] / k["checked"]))
    worst = sorted(((k["checked"] - k["exact"], c) for c, k in by_card.items()), reverse=True)[:8]
    for missed, c in worst:
        if missed and examples[c]:
            print("\n%s: %d mismatches, e.g." % (c, missed))
            for e in examples[c]:
                print("   ", e)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


def check(prev, nxt, total, skipped, unknown, errors, by_card, field_bad, examples, show):
    choice = prev.get("choice")
    if choice is None:
        return
    a = prev["actions"][int(choice)]
    if a["kind"] != "play":
        return
    s0, s1 = prev["state"], nxt["state"]
    if [m["name"] for m in s0["monsters"]] != [m["name"] for m in s1["monsters"]]:
        skipped["enemy list changed"] += 1
        return
    card = re.sub(r"\+\d*$", "", a["card"])
    try:
        st = fx.simulate_play(s0, a["hand_index"], a["target"])
    except Exception as e:  # noqa: BLE001
        errors[type(e).__name__] += 1
        return
    if st is None:
        unknown[card] += 1
        return
    pred, real = fields(st, len(s0["monsters"])), logged_fields(s1)
    alive = [m["alive"] for m in s0["monsters"]]
    bad, worst = compare(pred, real, alive)
    total["checked"] += 1
    by_card[card]["checked"] += 1
    if worst <= 2:
        total["within_2"] += 1
    if not bad:
        total["exact"] += 1
        by_card[card]["exact"] += 1
        return
    for k in bad:
        field_bad[k] += 1
    if len(examples[card]) < show:
        examples[card].append("%s -> %s: %s" % (
            a["card"], a["target"], ", ".join("%s pred %s real %s" % (k, pred[k], real[k]) for k in bad)))


if __name__ == "__main__":
    main()
