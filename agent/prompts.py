"""State summaries and prompt text shared by the live agent and the training-data builder.

Keep this module free of game/bot imports so SFT/RL code can reuse it offline: the same
function must turn a logged decision record into exactly the prompt the live LLM saw.
"""
import re
from collections import Counter

SYSTEM_PROMPT = (
    "You are an expert Slay the Spire player. You are making deck-building decisions "
    "for a run. Choose the option that gives the best chance of winning the whole run."
)

SKIP = "SKIP"
BOWL = "BOWL"


def compact_state(gs):
    """The run-level facts a deck-building decision depends on (no combat details)."""
    return {
        "class": gs.get("class"),
        "ascension": gs.get("ascension_level", 0),
        "act": gs.get("act"),
        "floor": gs.get("floor"),
        "hp": gs.get("current_hp"),
        "max_hp": gs.get("max_hp"),
        "gold": gs.get("gold"),
        "act_boss": gs.get("act_boss"),
        "room_type": gs.get("room_type"),
        "deck": [c.get("name") for c in gs.get("deck", [])],
        "relics": [r.get("name") for r in gs.get("relics", [])],
        "potions": [p.get("name") for p in gs.get("potions", []) if p.get("id") != "Potion Slot"],
    }


def card_option(card):
    return {
        "name": card.get("name"),
        "id": card.get("id"),
        "type": card.get("type"),
        "rarity": card.get("rarity"),
        "cost": card.get("cost"),
        "upgrades": card.get("upgrades", 0),
    }


def _cost_text(cost):
    if cost == -1:
        return "cost X"
    if cost is None or cost < -1:
        return "unplayable"
    return "cost %d" % cost


def _counted(names):
    counts = Counter(names)
    return ", ".join(n if k == 1 else "%s x%d" % (n, k) for n, k in counts.items()) or "none"


def render_state(s):
    return "\n".join([
        "Character: %s (Ascension %s)" % (s["class"], s["ascension"]),
        "Act %s, floor %s. HP %s/%s. Gold %s." % (s["act"], s["floor"], s["hp"], s["max_hp"], s["gold"]),
        "Act boss: %s" % s["act_boss"],
        "Deck (%d cards): %s" % (len(s["deck"]), _counted(s["deck"])),
        "Relics: %s" % (", ".join(s["relics"]) or "none"),
        "Potions: %s" % (", ".join(s["potions"]) or "none"),
    ])


def render_option(opt):
    if opt["name"] == SKIP:
        return "Skip (take no card)"
    if opt["name"] == BOWL:
        return "Singing Bowl (skip the card, gain 2 Max HP)"
    return "%s (%s, %s, %s)" % (opt["name"], (opt.get("type") or "?").title(),
                                (opt.get("rarity") or "?").title(), _cost_text(opt.get("cost")))


def card_reward_messages(state, options, cot=False):
    lines = [render_state(state), "", "Card reward - choose one:"]
    lines += ["%d. %s" % (i + 1, render_option(o)) for i, o in enumerate(options)]
    lines.append("")
    if cot:
        lines.append("Think briefly about what the deck needs, then end with a final line "
                     "'Answer: <number>'.")
    else:
        lines.append("Reply with only the option number.")
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(lines)}]


def answer_text(choice_index):
    """Training target for the no-CoT format (1-based, like the prompt)."""
    return str(choice_index + 1)


_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_ANSWER = re.compile(r"answer\s*[:：]\s*\**\s*(\d+)", re.I)


def parse_choice(text, n_options):
    """Model reply -> 0-based option index, or None if it is not a valid choice."""
    if not text:
        return None
    text = _THINK.sub("", text).strip()
    found = _ANSWER.findall(text)
    if found:
        num = found[-1]
    else:
        m = re.match(r"^\D{0,20}?(\d+)\b", text)   # bare "2", "Option 2", "2."
        if not m:
            return None
        num = m.group(1)
    idx = int(num) - 1
    return idx if 0 <= idx < n_options else None
