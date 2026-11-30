# teacher: bottled_ai (third-party code)

The teacher is **not our work**. It is the combat search of
[bottled_ai](https://github.com/xaved88/bottled_ai), a rule-based Slay the Spire bot by
Logan Bentley and Robert Aiking, released under the MIT License
(Copyright (c) 2024 Logan Bentley & Robert Aiking; see `bottled_ai/LICENSE.md`).

- It is included as the git submodule `bottled_ai/`, pinned at commit `7b47a87`, and is **not
  modified**. Our code imports it; no bottled_ai source is copied into this repository.
- It is used in three places: as the teacher that labels every combat decision (SFT data, DAgger,
  branch play-outs); as the player of every non-combat decision (map, card rewards, shops, events)
  for all policies, with its REQUESTED_STRIKE strategy; and its battle calculator (`rs.calculator`)
  computes the action effects shown to sft14b_fx (`agent/combat_effects.py`).

How it decides: at each decision it enumerates the orders in which the cards in hand can be played
this turn (breadth-first, at most 11,000 paths), simulates each to the end of the turn, ranks the end
states with a fixed list of comparisons (lethal, incoming damage, HP, enemy HP, powers, ...), with
special rules for bosses and some elites, plays the first card of the best path and searches again.

Results (`results.json`): held-out fights −0.273 (90.8% survived); full runs on the 50 seeds:
13 wins (26%, 95% CI 16–40%), mean floor 38.3 ± 1.7.
