"""Combat state, legal actions, prompt text and fight reward. Pure functions, no game imports,
so training code renders exactly the prompts the live agent saw.

Hidden information: the draw pile is stored sorted, so its real order never reaches a
prompt or a log (CommunicationMod reports it in actual order).
"""
from collections import Counter

from prompts import parse_choice  # noqa: F401  (re-exported for callers)

COMBAT_SYSTEM_PROMPT = (
    "You are an expert Slay the Spire player controlling a fight. Pick the next action that "
    "wins the fight while losing as little HP as possible. Potions are a limited resource "
    "for the whole run."
)

EXCLUDED_POTIONS = {"Smoke Bomb"}

ROOM_NAMES = {"MonsterRoom": "normal fight", "MonsterRoomElite": "elite fight",
              "MonsterRoomBoss": "boss fight", "EventRoom": "event fight"}


def _powers(lst):
    return [[p.get("name"), p.get("amount")] for p in lst or []]


def alive(m):
    return not m.get("is_gone") and not m.get("half_dead") and (m.get("current_hp") or 0) > 0


def compact_combat_state(gs):
    cs = gs["combat_state"]
    p = cs["player"]
    return {
        "class": gs.get("class"), "ascension": gs.get("ascension_level", 0),
        "act": gs.get("act"), "floor": gs.get("floor"), "room_type": gs.get("room_type"),
        "turn": cs.get("turn"),
        "player": {"hp": p.get("current_hp"), "max_hp": p.get("max_hp"), "block": p.get("block"),
                   "energy": p.get("energy"), "powers": _powers(p.get("powers"))},
        "monsters": [{"name": m.get("name"), "id": m.get("id"), "hp": m.get("current_hp"),
                      "max_hp": m.get("max_hp"), "block": m.get("block"), "intent": m.get("intent"),
                      "damage": m.get("move_adjusted_damage"), "hits": m.get("move_hits"),
                      "powers": _powers(m.get("powers")), "alive": alive(m)}
                     for m in cs.get("monsters", [])],
        "hand": [{"name": c.get("name"), "cost": c.get("cost"), "type": c.get("type"),
                  "playable": bool(c.get("is_playable")), "target": bool(c.get("has_target")),
                  "exhausts": bool(c.get("exhausts")), "ethereal": bool(c.get("ethereal"))}
                 for c in cs.get("hand", [])],
        "draw": sorted(c.get("name") for c in cs.get("draw_pile", [])),
        "discard": [c.get("name") for c in cs.get("discard_pile", [])],
        "exhaust": [c.get("name") for c in cs.get("exhaust_pile", [])],
        "relics": [[r.get("name"), r.get("counter")] for r in gs.get("relics", [])],
        "potions": [{"name": q.get("name"), "slot": i, "can_use": bool(q.get("can_use")),
                     "target": bool(q.get("requires_target"))}
                    for i, q in enumerate(gs.get("potions", [])) if q.get("id") != "Potion Slot"],
    }


FINGERPRINT_FIELDS = ["turn", "hp", "block", "energy", "hand", "monsters", "potions", "draw", "discard", "exhaust"]


def fingerprint(s):
    """The parts of a compact combat state that a replay of the same actions from the same
    room-entry save must reproduce (combat_handlers.BranchPolicy checks them). The hand is
    compared as a multiset: with two copies of a card the logged action names the first copy
    while the teacher may have played the other, which only reorders the hand."""
    p = s["player"]
    return [s["turn"], p["hp"], p["block"], p["energy"],
            sorted([c["name"], c["cost"]] for c in s["hand"]),
            [[m["hp"], m["block"], m["alive"]] for m in s["monsters"]],
            [q["name"] for q in s["potions"]], len(s["draw"]), len(s["discard"]), len(s["exhaust"])]


def action_key(a, s):
    """An action's identity independent of hand order: the card (name and cost) or potion and its
    target, or end turn. Equal keys are the same action (enumerate_actions merges copies)."""
    if a["kind"] == "play":
        return ["play", a["card"], s["hand"][a["hand_index"]]["cost"], a["target"]]
    if a["kind"] == "potion":
        return ["potion", a["potion"], a["target"]]
    return ["end"]


def find_action(key, s, actions):
    """Index of the action with this action_key in actions, or None."""
    return next((i for i, a in enumerate(actions) if action_key(a, s) == key), None)


def enumerate_actions(s, can_play=True, can_potion=True, can_end=True):
    """Legal actions with duplicates merged (two copies of the same card at the same cost
    on the same target are one action). Each action carries its CommunicationMod command."""
    targets = [i for i, m in enumerate(s["monsters"]) if m["alive"]]
    actions, seen = [], set()

    def add(key, action):
        if key not in seen:
            seen.add(key)
            actions.append(action)

    if can_play:
        for i, c in enumerate(s["hand"]):
            if not c["playable"]:
                continue
            for t in (targets if c["target"] else [None]):
                cmd = "play %d" % (i + 1) + ("" if t is None else " %d" % t)
                add(("play", c["name"], c["cost"], t),
                    {"kind": "play", "card": c["name"], "hand_index": i, "target": t, "cmd": cmd})
    if can_potion:
        for q in s["potions"]:
            # Smoke Bomb ends the fight with no HP lost and no rewards: under an HP-based
            # reward it would be learned as "always flee", so it is not offered.
            if not q["can_use"] or q["name"] in EXCLUDED_POTIONS:
                continue
            for t in (targets if q["target"] else [None]):
                cmd = "potion use %d" % q["slot"] + ("" if t is None else " %d" % t)
                add(("potion", q["name"], t),
                    {"kind": "potion", "potion": q["name"], "slot": q["slot"], "target": t, "cmd": cmd})
    if can_end:
        actions.append({"kind": "end", "cmd": "end"})
    return actions


def action_from_command(cmd, s, actions):
    """Index of the action a CommunicationMod command corresponds to (None if not listed)."""
    parts = cmd.split()
    if not parts:
        return None
    if parts[0] == "end":
        return next((i for i, a in enumerate(actions) if a["kind"] == "end"), None)
    if parts[0] == "play" and len(parts) >= 2 and parts[1].isdigit():
        hi = int(parts[1]) - 1
        if not 0 <= hi < len(s["hand"]):
            return None
        t = int(parts[2]) if len(parts) >= 3 else None
        c = s["hand"][hi]
        for i, a in enumerate(actions):
            if a["kind"] == "play" and a["target"] == t and a["card"] == c["name"] \
                    and s["hand"][a["hand_index"]]["cost"] == c["cost"]:
                return i
        return None
    if parts[:2] == ["potion", "use"] and len(parts) >= 3:
        slot = int(parts[2])
        t = int(parts[3]) if len(parts) >= 4 else None
        name = next((q["name"] for q in s["potions"] if q["slot"] == slot), None)
        for i, a in enumerate(actions):
            if a["kind"] == "potion" and a["potion"] == name and a["target"] == t:
                return i
    return None


def _counted(names):
    counts = Counter(names)
    return ", ".join(n if k == 1 else "%s x%d" % (n, k) for n, k in sorted(counts.items())) or "none"


def _powers_text(ps):
    return ", ".join("%s %s" % (n, a) if a not in (None, -1) else n for n, a in ps) or "none"


def intent_text(m):
    intent = (m.get("intent") or "UNKNOWN").upper()
    if intent in ("DEBUG", "NONE", "UNKNOWN"):
        return "unknown"
    text = intent.lower()
    if "ATTACK" in intent and (m.get("damage") or -1) >= 0:
        hits = m.get("hits") or 1
        text += " %d" % m["damage"] + ("x%d" % hits if hits > 1 else "")
    return text


def incoming_damage(s):
    total = 0
    for m in s["monsters"]:
        if m["alive"] and "ATTACK" in (m.get("intent") or "") and (m.get("damage") or -1) >= 0:
            total += m["damage"] * (m.get("hits") or 1)
    return total


def _cost_text(cost):
    if cost == -1:
        return "cost X"
    if cost is None or cost < -1:
        return "unplayable"
    return "cost %d" % cost


def render_combat_state(s):
    p = s["player"]
    lines = [
        "Act %s, floor %s, turn %s. %s." % (s["act"], s["floor"], s["turn"],
                                            ROOM_NAMES.get(s["room_type"], "fight").capitalize()),
        "You: HP %s/%s, block %s, energy %s. Powers: %s." % (p["hp"], p["max_hp"], p["block"], p["energy"],
                                                            _powers_text(p["powers"])),
        "Relics: %s" % (", ".join(n for n, _ in s["relics"]) or "none"),
        "Potions: %s" % (", ".join(q["name"] for q in s["potions"]) or "none"),
        "Enemies (incoming attack damage this turn: %d):" % incoming_damage(s),
    ]
    for i, m in enumerate(s["monsters"]):
        if not m["alive"]:
            lines.append("  [%d] %s: dead" % (i, m["name"]))
            continue
        lines.append("  [%d] %s: HP %s/%s, block %s, intent %s. Powers: %s." % (
            i, m["name"], m["hp"], m["max_hp"], m["block"], intent_text(m), _powers_text(m["powers"])))
    hand = []
    for c in s["hand"]:
        tags = [(c.get("type") or "?").title(), _cost_text(c["cost"])]
        if c["exhausts"]:
            tags.append("exhaust")
        if c["ethereal"]:
            tags.append("ethereal")
        if not c["playable"]:
            tags.append("can't play now")
        hand.append("%s (%s)" % (c["name"], ", ".join(tags)))
    lines.append("Hand (%d): %s" % (len(hand), "; ".join(hand) or "empty"))
    lines.append("Draw pile (%d): %s" % (len(s["draw"]), _counted(s["draw"])))
    lines.append("Discard pile (%d): %s" % (len(s["discard"]), _counted(s["discard"])))
    lines.append("Exhausted (%d): %s" % (len(s["exhaust"]), _counted(s["exhaust"])))
    return "\n".join(lines)


def render_action(a, s):
    def tgt(t):
        return "" if t is None else " -> %s [%d]" % (s["monsters"][t]["name"], t)
    if a["kind"] == "play":
        return "Play %s%s" % (a["card"], tgt(a["target"]))
    if a["kind"] == "potion":
        return "Drink %s%s" % (a["potion"], tgt(a["target"]))
    return "End turn"


EFFECTS = False   # see use_effects


def use_effects(on=True):
    """Prompt version with each action's immediate result after a '|' (combat_effects.py):
    enemy HP/block/debuff changes, kills, your block/HP/draws, unblocked damage for end turn.
    A model trained on such prompts (build_sft.py --effects) must be played with them too
    (run_agent.py --prompt-effects), and the other way round."""
    global EFFECTS
    EFFECTS = on


def combat_messages(state, actions, cot=False):
    if EFFECTS:
        import combat_effects
        effects = combat_effects.action_effects(state, actions)
        lines = [render_combat_state(state), "", "Actions (after |: what it does right now):"]
        lines += ["%d. %s" % (i + 1, render_action(a, state)) + (" | " + e if e else "")
                  for i, (a, e) in enumerate(zip(actions, effects))]
    else:
        lines = [render_combat_state(state), "", "Actions:"]
        lines += ["%d. %s" % (i + 1, render_action(a, state)) for i, a in enumerate(actions)]
    lines.append("")
    if cot:
        lines.append("Think briefly, then end with a final line 'Answer: <number>'.")
    else:
        lines.append("Reply with only the action number.")
    return [{"role": "system", "content": COMBAT_SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(lines)}]


# ---- reward -------------------------------------------------------------------------------

POTION_COST = 0.05     # in units of max HP, per potion drunk
DEATH_REWARD = -1.5    # below any won fight (a win can lose at most ~1.0 of max HP)


def fight_reward(rec, potion_cost=POTION_COST, death_reward=DEATH_REWARD):
    """Fight-level reward from a fight_end record: HP kept (fraction of max HP) minus potion use."""
    if rec["outcome"] == "death":
        return death_reward
    if rec["outcome"] not in ("win",):
        return None          # timeout/escape/abort: leave out of training
    hp_change = (rec["end_hp"] - rec["start_hp"]) / max(1, rec["max_hp"])
    return round(hp_change - potion_cost * rec.get("potions_used", 0), 4)
