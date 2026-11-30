# Status (2026-11-30)

Goal: a local LLM (**Qwen3-14B** + LoRA) that plays Slay the Spire combat, learning from
bottled_ai's battle search (the teacher; third-party, see the README). The final metrics are
in-game: **win rate and mean floor** over whole runs on 50 fixed seeds.

All experiments so far, with every number: [EXPERIMENTS.md](EXPERIMENTS.md). Per model:
[../models/](../models/).

## Where it stands

| Policy | Wins / 50 | Mean floor |
|---|---|---|
| teacher (bottled_ai) | 13 (26%) | 38.3 |
| sft14b (SFT) | 4 (8%) | 33.3 |
| grpo14b-r2 (fight-level GRPO) | 5 (10%) | 33.1 |
| dagger14b-d1 (DAgger) | 5 (10%) | 32.0 |
| branch14b-r1 (single-decision branch GRPO) | 5 (10%) | 33.6 |
| sft14b_fx (SFT, action effects in the prompt) | 6 (12%) | 33.8 |

The five models do not differ significantly from each other; all are 4.5–6.3 floors below the
teacher on the same seeds. On single fights SFT is close to the teacher (−0.018 reward per fight),
but the losses add up over a run, mostly at the act bosses. The costly decisions are few: the
worst 10% of disagreements with the teacher carry 86% of the loss.

## Next

1. Show the model more than one step: the outcome of whole-turn play orders in the prompt, or the
   simulator as a tool.
2. Train mainly on decisions where the choice matters (cost measured by branching), especially in
   boss fights.
3. More evaluation seeds, to resolve differences smaller than about 4 floors.

## Things to know

- The game must run in **English**: the prompts use card, relic and monster names.
  `scripts/check_setup.py --fix-prefs` sets this, along with Fast Mode and tutorial tips seen.
- Unseen tutorial popups and an unnamed profile (Save Slot screen) both block Communication Mod.
- bottled_ai sends empty commands on screens it doesn't know (e.g. the Elixir potion); the agent
  then falls back to defaults. It also aborts a run after 10k log lines, so the count is reset on each reload.
- The first combat state shows intent `DEBUG`; the agent waits once.
- Smoke Bomb is left out of the LLM's actions.
- Parallel instances live in `<steamapps>\common\SlayTheSpire_iN` (`scripts/launch_instances.ps1`).
  They need the `jre` junction, otherwise ModTheSpire can't find Steam. Each instance takes about
  1 GB of GPU memory; check what else uses the GPU before starting many.
- Replays are nearly but not fully deterministic: teacher replays match the original end HP in
  230 of 240 held-out fights (the rest are mostly boss fights with a random-card potion).
- A model trained on prompts with action effects (`build_sft.py --effects`) must also play with them
  (`run_agent.py --prompt-effects`, or `scripts/full_eval.py --agent-extra NAME=--prompt-effects`).
- The game stays on a Windows machine; only the model goes to the cloud (vLLM through an SSH tunnel).
