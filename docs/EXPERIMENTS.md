# Slay the Spire LLM Agent: Experiment Record

_Status as of November 30, 2026. Repository: github.com/wOhAolEi-ylz/sts-llm-combat. All numbers below are reproducible from the files listed in section 8._

## 1. Summary

A locally served language model (**Qwen3-14B** with a LoRA adapter) plays every combat decision of Slay the Spire: which card to play on which enemy, which potion to drink, and when to end the turn. Everything outside combat is played by the rule-based bot bottled_ai, which is also the **teacher** the model learns from (section 9 gives its source and licence).

We trained five models: plain imitation (SFT), fight-level GRPO, DAgger, single-decision branch GRPO, and SFT with each action's immediate effect written into the prompt. The final metric is the whole run: every policy plays the same 50 fixed seeds.

- **Teacher:** 13 of 50 runs won (26%), mean floor 38.3.
- **The five LLM models:** 4 to 6 wins (8–12%), mean floor 32.0–33.8. They do not differ from each other significantly; every one of them is clearly below the teacher (4.5–6.3 floors less on the same seeds).
- **Per fight the gap is small:** on 240 held-out fights SFT loses only 0.018 reward per fight to the teacher and closes 97% of the gap between random play and the teacher. Over a whole run these small losses add up, mostly at the act bosses.
- **Nothing beyond SFT improved play.** GRPO, DAgger and branch GRPO left the policy where it was or made it worse. Action effects in the prompt raised teacher agreement from 84.0% to 86.6% but not the results.
- **Why:** the loss sits in a few decisions. When the student disagrees with the teacher, the choice usually costs nothing; the worst 10% of disagreements carry 86% of the loss, and they are mostly multi-step calculations in boss fights, where the teacher searches up to 11,000 play orders per decision.

## 2. Setup

### 2.1 Game and task

- Ironclad, Ascension 0, English game text, Fast Mode. The game talks to the agent through Communication Mod (stdin/stdout).
- The model makes every combat decision. Map, card rewards, shops, events and card-selection screens are played by bottled_ai's REQUESTED_STRIKE strategy, the same as in the data-collection runs.
- A small mod of our own (RLHooks, `rlhooks/`) adds a `reload` command that restarts the current fight from its autosave in about 1.5 s. This makes held-out fights and GRPO groups replayable from exactly the same start.

### 2.2 Teacher

The teacher is bottled_ai's combat search, used unmodified. At each decision it enumerates the orders in which the cards in hand can be played this turn (breadth-first, at most 11,000 paths), simulates each to the end of the turn, and ranks the end states with a fixed list of comparisons (lethal, incoming damage, HP, enemy HP, powers, and so on), with special rules for bosses and some elites. It plays the first card of the best path and then searches again. Given a state it is deterministic.

### 2.3 Prompt

The model sees the state as plain text (not JSON) and a numbered list of legal actions, and replies with the number only. Training and play build the prompt with the same code (`agent/combat_prompts.py`). Example (only the last model also gets the text after `|`; some lines are left out):

```text
Act 1, floor 1, turn 1. Normal fight.
You: HP 80/80, block 0, energy 3. Powers: none.
Relics: Burning Blood, Maw Bank
Enemies (incoming attack damage this turn: 3):
  [0] Acid Slime (S): HP 8/8, block 0, intent attack 3. Powers: none.
  [1] Spike Slime (M): HP 30/30, block 0, intent debuff. Powers: none.
Hand (5): Strike (Attack, cost 1); Strike (Attack, cost 1); Defend (Skill, cost 1); ...
Draw pile (5): Defend x2, Strike x3

Actions (after |: what it does right now):
1. Play Strike -> Acid Slime (S) [0] | Acid Slime (S) [0] HP 8->2
4. Play Bash -> Acid Slime (S) [0] | Acid Slime (S) [0] HP 8->0 (dies)
6. End turn | you take 3 attack damage

Reply with only the action number.
```

### 2.4 Model and compute

- Base model Qwen3-14B (bf16), thinking off, temperature 0 in evaluation. LoRA rank 16, alpha 32, dropout 0.05 on every linear layer; one adapter is 246 MB.
- Training and serving: one H100 SXM 80 GB rented on Vast.ai, vLLM with LoRA. The game runs on a laptop (RTX 5080 Laptop, 16 GB) with up to 12 instances, reaching vLLM through an SSH tunnel.
- Speed: median model request 0.54 s, mostly network. Per card within a turn the LLM takes 1.06 s against the teacher's 0.53 s (the game itself needs about 0.5 s).

### 2.5 Data

288 finished teacher runs (about 20% wins) gave 81,693 combat decisions and 5,004 fight-start saves. They are split by run: 74,688 training and 7,005 validation examples (261 / 27 runs). A prompt is 361 tokens on average.

### 2.6 Evaluation

1. **Teacher agreement** on the 7,005 validation examples: an offline check during training.
2. **Held-out fights:** 240 saved fights from validation runs only (every elite and boss fight plus normal fights), each played once from the same start. Fight reward = HP change / max HP − 0.05 per potion drunk; a death scores −1.5. Policies are compared fight by fight (paired mean difference ± standard error).
3. **Full runs (final metric):** 50 fixed seeds never used in training or collection. Win rate with a 95% Wilson interval, mean floor ± standard error, floor difference paired by seed, and an exact sign test (McNemar) on the seeds only one of two policies won.

Baselines on the held-out fights: teacher −0.273 (90.8% of fights survived), random actions −0.981 (45.4%), always end turn −1.484 (1.3%). Teacher replays reproduce the original end HP in 230 of 240 fights; most mismatches are boss fights with a random-card potion, so replays are nearly, not fully, deterministic.

## 3. The five models

Each model has its own folder in `models/` with its training arguments, training log and results. The adapter weights are not in git (246 MB each); they are attached to the GitHub release `models-2026-11-30`, one zip per model.

### 3.1 sft14b: supervised fine-tuning

- **Training:** imitation of the teacher's choice on the 74,688 training examples, from the base model. lr 2e-4, batch 16, 2 epochs (9,336 steps), 3% warm-up, best checkpoint by validation loss (= the last). 5.1 h on the H100.
- **Teacher agreement:** 84.0% (validation loss 0.219). Always answering the most common action number gives 25.6%; a Qwen3-4B smoke run reached 56%.
- **Held-out fights:** −0.291 (teacher −0.273), paired −0.018 ± 0.010; 90.8% survived, the same as the teacher; agreement on its own play 84.1%.
- **Full runs:** 4 wins of 50 (8%), mean floor 33.3.

### 3.2 grpo14b-r2: fight-level GRPO

- **Training:** starts from sft14b, which is also the KL reference. Each round plays 48 saved training fights (half of them elite or boss fights) 8 times each from the same start at temperature 1.0. The fight reward is normalised within each group of 8 and given to every decision of that fight; PPO-style clipping 0.2, KL weight β 0.04, lr 2e-5, one epoch. A round has about 6,000 decision rows, and 37–40 of the 48 groups have any reward spread. About 1 h per round.
- **Held-out fights after 2 rounds:** −0.298, paired with sft14b −0.007 ± 0.009. KL to the reference only 0.017: the policy barely moved.
- **Other settings tried:** 4 rounds −0.299; lr 1e-4 (2 rounds) −0.307 with agreement down to 78.6%; temperature 0.7, β 0.1, lr 1e-4 (2 rounds) −0.316 (paired −0.025 ± 0.011, KL spikes). A larger step moves the policy, but not toward better play.
- **Full runs (r2):** 5 wins (10%), mean floor 33.1.

### 3.3 dagger14b-d1: DAgger

- **Training:** sft14b played 700 saved training fights (half elite or boss); the teacher labelled all 13,717 states the student reached. Fine-tuned from sft14b on these plus as many original SFT examples (27,434 in all), lr 1e-4, one epoch, last checkpoint.
- **Diagnosis:** on its own states the student agreed with the teacher 85.2% of the time, against 84.0% on the teacher's states. There is no covariate shift for DAgger to fix.
- **Results:** agreement 83.7%; held-out −0.298, paired −0.007 ± 0.010; full runs 5 wins (10%), mean floor 32.0.

### 3.4 branch14b-r1: single-decision branch GRPO

- **Training data:** 400 decisions taken from recorded fights of the student. At each one the fight is replayed exactly up to that decision, up to 6 candidate actions are tried, and the teacher plays the rest of the fight after each. Each candidate's fight reward gives its advantage (r − mean) / max(std, 0.05). 307 groups had a reward spread (1,744 rows), 72 had none, 21 replays diverged. No GPU is needed for this step.
- **Training:** one GRPO update from sft14b, lr 5e-5, 3 epochs, β 0.04, clipping 0.2 (KL to sft14b 0.37, clip fraction 33%).
- **What it measured:** at 212 decisions where the student disagreed with the teacher, the student's choice scored the same as the teacher's in 63% of cases (within 0.05 in 77%), worse by more than 0.05 in 14%, better in 9%. The worst 10% of disagreements carried 86% of the total loss.
- **Results:** held-out −0.297, paired −0.006 ± 0.005 (72% of fights played identically); full runs 5 wins (10%), mean floor 33.6.

### 3.5 sft14b_fx: SFT with action effects in the prompt

- **Change:** the same examples and recipe as sft14b, but every action in the prompt carries its simulated immediate result: enemy HP, block and powers, kills, your block, HP and energy, cards drawn or exhausted, and for End turn the attack damage you will take. The simulation uses bottled_ai's battle calculator on the logged state (`agent/combat_effects.py`). Checked against the next logged state on 57,328 plays: 96.5% exact, 99.6% within 2 points. Prompts grow by 26% (mean 453 tokens).
- **Training:** learned faster than sft14b at every checkpoint (table below); final teacher agreement 86.6% (loss 0.189). 6.4 h on the H100.
- **Held-out fights:** −0.291, paired with sft14b +0.000 ± 0.009; agreement on its own play 87.3%. Normal and elite fights slightly better, boss fights worse (−0.838 against −0.801).
- **Full runs:** 6 wins (12%), mean floor 33.8. Against sft14b +0.6 ± 1.8 floors, seeds only one of them won 3 against 1 (p = 0.63): no significant difference.

| Step | sft14b agreement / loss | sft14b_fx agreement / loss |
|---|---|---|
| 1,167 | 65.3% / 0.453 | 74.5% / 0.350 |
| 2,334 | 73.2% / 0.357 | 77.6% / 0.338 |
| 3,501 | 76.4% / 0.318 | 80.6% / 0.278 |
| 4,668 | 77.7% / 0.292 | 82.9% / 0.241 |
| 5,835 | 80.7% / 0.262 | 84.3% / 0.222 |
| 7,002 | 82.7% / 0.237 | 85.8% / 0.200 |
| 8,169 | 83.0% / 0.221 | 86.4% / 0.195 |
| 9,336 | 83.5% / 0.216 | 86.9% / 0.188 |

(The same 2,000 validation examples at every checkpoint.)

## 4. Results

### 4.1 Held-out fights (240 fights)

| Policy | Reward | vs sft14b | vs teacher | Survived | HP lost | Boss | Agreement |
|---|---|---|---|---|---|---|---|
| teacher | −0.273 | +0.018 ± 0.010 | — | 90.8% | 12.8% | −0.808 | 100% |
| sft14b | −0.291 | — | −0.018 ± 0.010 | 90.8% | 14.6% | −0.801 | 84.1% |
| grpo14b-r2 | −0.298 | −0.007 ± 0.009 | −0.025 ± 0.013 | 90.8% | 15.4% | −0.801 | 83.7% |
| dagger14b-d1 | −0.298 | −0.007 ± 0.010 | −0.025 ± 0.013 | 90.8% | 15.3% | −0.825 | 83.0% |
| branch14b-r1 | −0.297 | −0.006 ± 0.005 | −0.024 ± 0.010 | 90.4% | 14.6% | −0.828 | 82.9% |
| sft14b_fx | −0.291 | +0.000 ± 0.009 | −0.017 ± 0.012 | 90.4% | 14.0% | −0.838 | 87.3% |
| grpo14b-r4 | −0.299 | −0.008 ± 0.010 | −0.025 ± 0.014 | 90.0% | 14.3% | −0.842 | 83.1% |
| grpo14b-lr1e4-r2 | −0.307 | −0.016 ± 0.010 | −0.034 ± 0.013 | 90.4% | 16.1% | −0.836 | 78.6% |
| grpo14b-t07b01-r2 | −0.316 | −0.025 ± 0.011 | −0.043 ± 0.013 | 88.8% | 14.9% | −0.855 | 77.6% |
| random | −0.981 | −0.690 ± 0.035 | −0.708 ± 0.035 | 45.4% | 28.2% | −1.455 | 21.4% |
| always end turn | −1.484 | −1.193 ± 0.029 | −1.211 ± 0.029 | 1.3% | 24.3% | −1.500 | 0.2% |

Reward is the mean fight reward; the comparisons are paired by fight (± standard error). HP lost is in % of max HP over the fights won. Agreement is the share of the policy's own decisions where the teacher would have chosen the same action.

### 4.2 Full runs (50 fixed seeds)

| Policy | Wins | Win rate (95% CI) | Mean floor | Floors vs teacher | Only teacher won / only this won (p) | Floors vs sft14b |
|---|---|---|---|---|---|---|
| teacher | 13 | 26% (16–40%) | 38.3 ± 1.7 | — | — | +5.0 ± 1.9 |
| sft14b | 4 | 8% (3–19%) | 33.3 ± 1.8 | −5.0 ± 1.9 | 10 / 1 (0.012) | — |
| grpo14b-r2 | 5 | 10% (4–21%) | 33.1 ± 1.8 | −5.2 ± 1.9 | 10 / 2 (0.039) | −0.1 ± 1.1 |
| dagger14b-d1 | 5 | 10% (4–21%) | 32.0 ± 1.7 | −6.3 ± 1.9 | 10 / 2 (0.039) | −1.3 ± 1.5 |
| branch14b-r1 | 5 | 10% (4–21%) | 33.6 ± 1.7 | −4.7 ± 1.8 | 9 / 1 (0.021) | +0.3 ± 1.6 |
| sft14b_fx | 6 | 12% (6–24%) | 33.8 ± 1.8 | −4.5 ± 1.8 | 9 / 2 (0.065) | +0.6 ± 1.8 |

Where the runs ended. Act bosses are on floors 16, 33 and 50, and most deaths happen there:

| Policy | Reached act 2 | Reached act 3 | Won after reaching act 3 | Deaths on floor 16 / 33 / 50 |
|---|---|---|---|---|
| teacher | 90% | 46% | 57% | 4 / 20 / 7 |
| sft14b | 78% | 32% | 25% | 9 / 18 / 9 |
| grpo14b-r2 | 74% | 34% | 29% | 11 / 18 / 7 |
| dagger14b-d1 | 76% | 28% | 36% | 10 / 19 / 4 |
| branch14b-r1 | 78% | 32% | 31% | 9 / 20 / 6 |
| sft14b_fx | 80% | 32% | 38% | 8 / 21 / 7 |

## 5. Analysis

- **Small per-fight losses add up.** The models lose 0.017–0.025 reward per fight to the teacher, roughly 2% of max HP. A run that reaches the last boss has about 25 fights and HP carries over, so the models reach the bosses weaker. They fall behind at the first boss (74–80% reach act 2 against 90%) and win less often once in act 3 (25–38% against 57%).
- **The student does not drift.** Agreement is 84% on teacher states and 85% on the student's own states, so the student does not end up in unfamiliar states. Most disagreements are harmless; the costly ones are few and mostly in boss fights.
- **Why the RL variants did not help.** Fight-level GRPO gives one reward to about 30 decisions, with about 40 informative groups per round, which is too little signal to find the few costly decisions. Branch GRPO targets single decisions, but most sampled decisions are harmless ones, and one update on 1,744 rows changed the policy very little.
- **Why action effects did not help.** They show one step ahead, which the models had mostly learned already. The costly decisions need the whole turn (the order of several cards) or several turns, which the teacher gets from its search.
- **Per-fight numbers hide the gap.** All learned policies are within 0.025 reward of the teacher per fight but win only a third to half as often. Full runs are needed to rank policies, and even 50 seeds only separate differences of about 4 floors.

### Limitations

- One training run per model and 50 evaluation seeds: differences under about 4 floors are not resolved.
- Only Ironclad at Ascension 0; non-combat decisions are always the bot's.
- Replays are nearly but not fully deterministic (230 of 240 fights).

## 6. Next steps

1. Show more than one step: the outcome of whole-turn play orders in the prompt, or let the model call the simulator as a tool.
2. Weight training by cost: use the branch measurements to train mainly on decisions where the choice matters, especially in boss fights.
3. More evaluation seeds to resolve smaller differences between models.

## 7. Timeline

| Date (2026) | Step |
|---|---|
| Nov 14 | Pipeline verified in the game; teacher data collection started. |
| Nov 27 | Held-out fight set, baselines, GRPO loop. |
| Nov 28–29 | sft14b on the H100; GRPO (3 settings); DAgger; branch GRPO; full-run evaluation of five policies. |
| Nov 29–30 | Action effects in the prompt: sft14b_fx trained and evaluated. |

## 8. Files and how to reproduce

| Path | Contents |
|---|---|
| `models/<name>/` | One folder per model: README, training arguments, training log, LoRA config, results. |
| `data/eval/report_heldout.json` | Held-out summary of every policy, paired with sft14b and with the teacher. |
| `data/eval/heldout_per_fight.csv` | Reward of every policy in every held-out fight. |
| `data/eval/report_full.json` | Full-run summary of the six policies. |
| `data/eval/full_runs_per_seed.csv` | Floor and win of every policy on every seed. |
| `data/eval/fights.jsonl`, `seeds_full50.txt` | The held-out fights and the 50 seeds. |

```text
python agent/eval_report.py --names teacher sft14b sft14b_fx --ref sft14b      # held-out summary
python agent/full_report.py --names full-teacher full-sft14b --ref full-teacher # full-run summary
python scripts/full_eval.py --models sft14b_fx=runs/sft14b_fx \
    --agent-extra sft14b_fx=--prompt-effects --held-out --remote root@HOST --ssh-port PORT \
    --instances 1 2 3 4 5 6 7 8 9 10 11 12                                     # evaluate an adapter
```

The raw game logs (held-out decisions of the LLM policies, 112 MB; full runs, 269 MB) and the win videos stay on the training machine because the Git LFS quota is small; the CSV files above hold every result.

## 9. Third-party code and credits

- **bottled_ai** (github.com/xaved88/bottled_ai), MIT License, Copyright (c) 2024 Logan Bentley & Robert Aiking. It is the teacher, it plays every non-combat decision, and its battle calculator computes the action effects of section 3.5. It is included as a git submodule at commit 7b47a87, **unmodified**; our code only imports it, and no bottled_ai source is copied into this repository. The teacher's strength is bottled_ai's work, not ours.
- **Slay the Spire** is © Mega Crit. No game files are in this repository; you need your own copy of the game.
- **ModTheSpire, BaseMod and Communication Mod** are loaded from the Steam Workshop and are not included here.
- **Qwen3-14B** (Qwen team, Alibaba Cloud) is the base model under the Apache 2.0 licence; our adapters are LoRA weights on top of it.
