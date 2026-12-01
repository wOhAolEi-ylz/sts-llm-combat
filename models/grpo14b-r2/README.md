# grpo14b-r2: fight-level GRPO

sft14b after two rounds of GRPO on whole fights (`scripts/grpo_loop.py --remote`).

**Training** (`train_args.json`, `train_stats.json`, `loop.json`)
- Each round: 48 saved training fights (half elite or boss), each played 8 times from the same start
  (RLHooks `reload`) at temperature 1.0. Fight reward = HP change / max HP − 0.05 per potion, death
  −1.5, normalised within the group of 8 and given to every decision of the fight.
- `agent/train_grpo.py`: PPO-style clipping 0.2, KL to sft14b with β 0.04, lr 2e-5, one epoch.
  About 6,000 decision rows per round; 37–40 of 48 groups had any reward spread. About 1 h per round.
- After round 2: KL to sft14b 0.017, so the policy barely moved.

```
python scripts/grpo_loop.py --run grpo14b --model Qwen/Qwen3-14B --sft runs/sft14b --rounds 4 \
    --fights 48 --attempts 8 --instances 8 --remote root@HOST --ssh-port PORT
```

**Results** (`results.json`)
- Held-out fights: −0.298, paired with sft14b −0.007 ± 0.009; agreement 83.7%.
- Full runs on the 50 seeds: 5 wins (10%, 95% CI 4–21%), mean floor 33.1 ± 1.8; paired with
  sft14b −0.1 ± 1.1 floors, with the teacher −5.2 ± 1.9.

Other settings tried (held-out only, see docs/EXPERIMENTS.md section 3.2): 4 rounds −0.299;
lr 1e-4 −0.307; temperature 0.7, β 0.1, lr 1e-4 −0.316. None beat sft14b.

Weights: [`grpo14b-r2.zip`](https://github.com/wOhAolEi-ylz/sts-llm-combat/releases/download/models-2026-11-30/grpo14b-r2.zip) in the release [models-2026-11-30](https://github.com/wOhAolEi-ylz/sts-llm-combat/releases/tag/models-2026-11-30) (not in git; `runs/grpo/grpo14b/r2` on the training machine).
