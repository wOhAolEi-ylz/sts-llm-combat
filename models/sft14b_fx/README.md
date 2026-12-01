# sft14b_fx: SFT with action effects in the prompt

The same examples and recipe as sft14b, but each action in the prompt is followed by its simulated
immediate result. An ablation of the prompt, trained from the base model.

**Prompt change** (`agent/combat_effects.py`, `combat_prompts.use_effects`)
- After `|`: enemy HP, block and power changes, kills, your block, HP and energy, cards drawn or
  exhausted; for End turn, the attack damage you will take. Example:
  `4. Play Bash -> Acid Slime (S) [0] | Acid Slime (S) [0] HP 8->0 (dies)`.
- Computed with bottled_ai's battle calculator (third-party, unmodified; see
  [../teacher](../teacher/)) from the logged state. Checked against the next logged state on
  57,328 plays (`agent/check_effects.py`): 96.5% exact, 99.6% within 2 points.
- Prompts grow by 26% (mean 453 tokens, max 1,454), so tokenization uses `--max-len 1536`.

**Training** (`train_args.json`, `train_log.jsonl`)
- Data `data/sft_combat_fx` (`agent/build_sft.py --effects`), same 74,688 / 7,005 examples.
- From the base model; lr 2e-4, batch 16, 2 epochs (9,336 steps), best checkpoint (the last).
  6.4 h on one H100.

```
python scripts/sft_remote.py --data data/sft_combat_fx --out runs/sft14b_fx --max-len 1536 \
    --remote root@HOST --ssh-port PORT -- --lr 2e-4 --epochs 2 --batch-size 16 --grad-accum 1 \
    --eval-examples 2000 --keep best
```

**Results** (`train_eval.json`, `results.json`)
- Teacher agreement on validation: 86.6% (loss 0.189), against 84.0% for sft14b; ahead at every
  checkpoint (docs/EXPERIMENTS.md section 3.5).
- Held-out fights: −0.291, paired with sft14b +0.000 ± 0.009; agreement on its own play 87.3%;
  boss fights −0.838 against sft14b's −0.801.
- Full runs on the 50 seeds: 6 wins (12%, 95% CI 6–24%), mean floor 33.8 ± 1.8; paired with
  sft14b +0.6 ± 1.8 floors (seeds only one of them won: 3 against 1, p = 0.63), with the teacher
  −4.5 ± 1.8 (2 against 9, p = 0.065).

Playing it needs `--prompt-effects` in the agent arguments:
```
python scripts/full_eval.py --models sft14b_fx=runs/sft14b_fx --agent-extra sft14b_fx=--prompt-effects \
    --held-out --remote root@HOST --ssh-port PORT --instances 1 2 3 4 5 6 7 8 9 10 11 12
```

Weights: [`sft14b_fx.zip`](https://github.com/wOhAolEi-ylz/sts-llm-combat/releases/download/models-2026-11-30/sft14b_fx.zip) in the release [models-2026-11-30](https://github.com/wOhAolEi-ylz/sts-llm-combat/releases/tag/models-2026-11-30) (not in git; `runs/sft14b_fx` on the training machine).
