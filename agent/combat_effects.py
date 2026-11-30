"""What each legal combat action would do right now, as short text for the combat prompt
(combat_prompts.use_effects). The model then reads damage, block and kills instead of having
to recall card texts and apply Strength / Vulnerable / Weak / Dexterity / Frail in its head.

Card plays are simulated with bottled_ai's battle calculator (the teacher's own game model): one
play from the current state, nothing after it. Only the compact logged state is used, so training
data built from old logs and the live agent get the same text. Known gaps: the draw pile order is
hidden (draws are counted, not named), bottled_ai's per-fight memory (Rampage, Claw counters) starts
empty, and cards/relics/powers bottled_ai does not know are left out (the action gets no effect
text). Potions get a fixed description; end turn gets the unblocked incoming attack damage.

  python check_effects.py   # how often the simulated play matches the next logged state
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BOT_DIR = os.path.abspath(os.path.join(HERE, "..", "bottled_ai"))
if BOT_DIR not in sys.path:
    sys.path.insert(0, BOT_DIR)

import rs.calculator.battle_state as _battle_state_module  # noqa: E402
from rs.calculator.battle_state import BattleState  # noqa: E402
from rs.calculator.card_cost import Cost  # noqa: E402
from rs.calculator.cards import Card, get_card  # noqa: E402
from rs.calculator.enums.card_id import CardId  # noqa: E402
from rs.calculator.enums.power_id import PowerId  # noqa: E402
from rs.calculator.enums.relic_id import RelicId  # noqa: E402
from rs.calculator.monster import Monster  # noqa: E402
from rs.calculator.player import Player  # noqa: E402
from rs.game.card import CardType  # noqa: E402
from rs.machine.the_bots_memory_book import TheBotsMemoryBook  # noqa: E402

import combat_prompts  # noqa: E402

CARD_IDS = {e.value for e in CardId}
POWER_IDS = {e.value for e in PowerId}
RELIC_IDS = {e.value for e in RelicId}
# logged display name (lower case, no "+") -> bottled_ai id, where they differ
CARD_ALIASES = {"strike": "strike_r", "defend": "defend_r", "apparition": "ghostly"}
POWER_ALIASES = {"enrage": "anger", "weak": "weakened"}
# bottled_ai bookkeeping powers that are not game powers
HIDDEN_POWERS = {p for p in POWER_IDS if "internal" in p or "fake" in p or p.endswith("_temp")}
POWER_NAMES = {"weakened": "Weak", "anger": "Enrage"}
AMOUNTLESS = {"no draw", "barricade", "corruption", "entangled", "confusion"}

POTIONS = {
    "Fire Potion": "deal 20 damage", "Explosive Potion": "deal 10 damage to all enemies",
    "Block Potion": "gain 12 block", "Strength Potion": "gain 2 Strength",
    "Dexterity Potion": "gain 2 Dexterity", "Weak Potion": "apply 3 Weak", "Fear Potion": "apply 3 Vulnerable",
    "Energy Potion": "gain 2 energy", "Swift Potion": "draw 3 cards", "Flex Potion": "gain 5 Strength this turn",
    "Speed Potion": "gain 5 Dexterity this turn", "Ancient Potion": "gain 1 Artifact",
    "Heart of Iron": "gain 6 Metallicize", "Essence of Steel": "gain 4 Plated Armor",
    "Liquid Bronze": "gain 3 Thorns", "Regen Potion": "gain 5 Regeneration",
    "Blood Potion": "heal 20% of max HP", "Cultist Potion": "gain 1 Ritual",
    "Ghost in a Jar": "gain 1 Intangible", "Duplication Potion": "your next card is played twice",
    "Snecko Oil": "draw 5 cards, randomize hand costs", "Distilled Chaos": "play the top 3 cards of your draw pile",
    "Gambler's Brew": "discard any cards, draw that many", "Elixir": "exhaust any cards in your hand",
    "Liquid Memories": "put a card from your discard pile into your hand, it costs 0 this turn",
    "Blessing of the Forge": "upgrade all cards in your hand for this fight",
    "Entropic Brew": "fill your empty potion slots with random potions",
    "Attack Potion": "choose 1 of 3 random Attacks, it costs 0 this turn",
    "Skill Potion": "choose 1 of 3 random Skills, it costs 0 this turn",
    "Power Potion": "choose 1 of 3 random Powers, it costs 0 this turn",
    "Colorless Potion": "choose 1 of 3 random colorless cards, it costs 0 this turn",
}


def _card_id(name):
    """Logged card name ("Strike+", "Searing Blow+3") -> (bottled_ai CardId or None, upgrades)."""
    m = re.match(r"^(.*?)(?:\+(\d*))?$", name or "")
    base, digits = m.group(1), m.group(2)
    upgrades = 0 if digits is None else int(digits or 1)
    cid = CARD_ALIASES.get(base.lower(), base.lower())
    return (CardId(cid) if cid in CARD_IDS else None), upgrades


def _fake():
    return Card(CardId.FAKE, 0, Cost.unplayable, False, CardType.FAKE)


def _pile_card(name):
    cid, up = _card_id(name)
    card = get_card(cid, upgrade=up) if cid is not None else None
    return card if card is not None else _fake()


def _hand_card(c, i):
    cid, up = _card_id(c["name"])
    if cid is None:
        return _fake()
    try:
        ctype = CardType(c.get("type") or "OTHER")
    except ValueError:
        ctype = CardType.OTHER
    return Card(cid, up, c["cost"], c["target"], ctype, c["ethereal"], c["exhausts"], uuid="h%d" % i)


def _powers(lst):
    out = {}
    for name, amount in lst:
        pid = POWER_ALIASES.get(name.lower(), name.lower())
        if pid in POWER_IDS:
            out[PowerId(pid)] = amount
    return out


def build_state(s):
    """bottled_ai BattleState for a compact combat state (combat_prompts.compact_combat_state).
    Only living enemies are passed (bottled_ai's all-enemy attacks also hit dead ones, so Reaper
    would heal from corpses); st.index_map[k] is the s["monsters"] index of st.monsters[k]."""
    relics = {RelicId(n.lower()): c for n, c in s["relics"] if n.lower() in RELIC_IDS}
    p = s["player"]
    player = Player(True, p["hp"], p["max_hp"], p["block"], _powers(p["powers"]), p["energy"], relics, [])
    monsters, index_map = [], []
    for i, m in enumerate(s["monsters"]):
        if not m["alive"]:
            continue
        index_map.append(i)
        attacking = "ATTACK" in (m.get("intent") or "") and (m.get("damage") or -1) >= 0
        monsters.append(Monster(False, m["hp"] or 0, m["max_hp"] or 0, m["block"] or 0, _powers(m["powers"]),
                                m["damage"] if attacking else 0, (m.get("hits") or 1) if attacking else 0,
                                not m["alive"], m["name"]))
    book = TheBotsMemoryBook()
    book.set_new_game_state()
    st = BattleState(player, [_hand_card(c, i) for i, c in enumerate(s["hand"])],
                     [_pile_card(n) for n in s["discard"]], [_pile_card(n) for n in s["exhaust"]],
                     [_pile_card(n) for n in s["draw"]], monsters, relics,
                     memory_general=book.memory_general, memory_by_card=book.memory_by_card, potions=[])
    st.index_map = index_map
    return st


def _power_name(pid):
    return POWER_NAMES.get(pid.value, pid.value.title())


def _power_changes(before, after):
    out = []
    for pid in sorted(set(before) | set(after), key=lambda p: p.value):
        if pid.value in HIDDEN_POWERS:
            continue
        a, b = before.get(pid), after.get(pid)
        if a == b:
            continue
        name = _power_name(pid)
        if b is None:
            out.append(name + " removed")
        elif a is None and (b == -1 or not isinstance(b, int) or pid.value in AMOUNTLESS):
            out.append(name)                     # powers without an amount (Barricade, No Draw)
        else:
            out.append("%s %+d" % (name, (b or 0) - (a or 0)))
    return out


def _fixed_card_effects(card, *args, **kwargs):
    """bottled_ai's card effects with card values it has wrong (found by check_effects.py).
    Used only while simulate_play runs, so the teacher keeps its own (logged) behaviour."""
    effects = _ORIG_CARD_EFFECTS(card, *args, **kwargs)
    if card.id == CardId.THUNDERCLAP and card.upgrade:
        for e in effects:
            e.damage = 7                         # bottled_ai: 6
    return effects


_ORIG_CARD_EFFECTS = _battle_state_module.get_card_effects


def simulate_play(s, hand_index, target):
    """The BattleState after playing hand card hand_index (at monster target, or None) from s,
    or None if bottled_ai cannot model the card."""
    card = s["hand"][hand_index]
    if _card_id(card["name"])[0] is None:
        return None
    st = build_state(s)
    if target is not None and target not in st.index_map:
        return None
    _battle_state_module.get_card_effects = _fixed_card_effects
    try:
        st.transform_from_play((hand_index, -1 if target is None else st.index_map.index(target)), False)
    finally:
        _battle_state_module.get_card_effects = _ORIG_CARD_EFFECTS
    return st


def unblocked_damage(s):
    return max(0, combat_prompts.incoming_damage(s) - (s["player"]["block"] or 0))


def play_effect(s, hand_index, target):
    try:
        st = simulate_play(s, hand_index, target)
    except Exception:  # bottled_ai lacks something this card needs
        return None
    if st is None:
        return None
    parts = []
    before = build_state(s)
    for i, m0, m1 in zip(before.index_map, before.monsters, st.monsters):
        if m0.current_hp <= 0:
            continue
        bits = []
        if m1.block != m0.block:
            bits.append("block %d->%d" % (m0.block, m1.block))
        if m1.current_hp != m0.current_hp:
            bits.append("HP %d->%d" % (m0.current_hp, max(0, m1.current_hp)) + (" (dies)" if m1.current_hp <= 0 else ""))
        if m1.current_hp > 0:
            bits += _power_changes(m0.powers, m1.powers)
        if bits:
            parts.append("%s [%d] %s" % (s["monsters"][i]["name"], i, ", ".join(bits)))
    if st.total_random_damage_dealt:
        parts.append("%d damage to random enemies" % st.total_random_damage_dealt)
    p0, p1 = before.player, st.player
    you = []
    if p1.block != p0.block:
        you.append("block %d->%d" % (p0.block, p1.block))
    if p1.current_hp != p0.current_hp:
        you.append("HP %d->%d" % (p0.current_hp, p1.current_hp))
    cost = s["hand"][hand_index]["cost"]
    spent = p0.energy if cost == -1 else max(cost, 0)
    if p1.energy != p0.energy - spent:
        you.append("energy %d->%d" % (p0.energy, p1.energy))
    you += _power_changes(p0.powers, p1.powers)
    drawn = len(st.hand) - (len(before.hand) - 1)
    if drawn > 0:
        you.append("draw %d" % drawn)
    exhausted = len(st.exhaust_pile) - len(before.exhaust_pile) - (1 if s["hand"][hand_index]["exhausts"] else 0)
    if exhausted > 0:
        you.append("exhaust %d other card%s" % (exhausted, "s" if exhausted > 1 else ""))
    if you:
        parts.append("you " + ", ".join(you))
    return "; ".join(parts) if parts else "no immediate effect"


def potion_effect(s, name):
    text = POTIONS.get(name)
    if text and any(n == "Sacred Bark" for n, _ in s["relics"]):
        text += " (doubled by Sacred Bark)"
    return text


def action_effects(s, actions):
    """One short text (or None) per action, in the order of actions. An action whose text fails
    (a state none of the logs had) gets None, so a live game never stops on it."""
    out = []
    for a in actions:
        try:
            if a["kind"] == "play":
                out.append(play_effect(s, a["hand_index"], a["target"]))
            elif a["kind"] == "potion":
                out.append(potion_effect(s, a["potion"]))
            else:
                out.append("you take %d attack damage" % unblocked_damage(s))
        except Exception:
            out.append(None)
    return out
