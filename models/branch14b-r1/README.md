# branch14b-r1: single-decision branch GRPO

sft14b after one GRPO update on single decisions whose outcomes were measured by branching
(`scripts/branch_grpo.py`).

**Training** (`train_args.json`, `train_stats.json`, `loop.json`)
- 400 decisions from the student's recorded fights (sft14b playing training fights in DAgger's
  collection round, 2 decisions per fight). At each, the fight is replayed
  exactly up to the decision, up to 6 candidate actions are tried, and the teacher plays the rest of
  the fight after each. Advantage of a candidate = (r − group mean) / max(group std, 0.05).
- 307 groups with a reward spread (1,744 rows), 72 without, 21 replays diverged. No GPU needed.
- One update with `agent/train_grpo.py` from sft14b: lr 5e-5, 3 epochs, β 0.04, clipping 0.2
  (KL to sft14b 0.37, clip fraction 33%).

```
python scripts/branch_grpo.py --run branch14b --inputs "data/dagger/logs/macro_*_eval_dagger14b-d0_*" \
    --tasks 400 --max-candidates 6 --adapter runs/sft14b --train-args "--lr 5e-5 --epochs 3" --remote root@HOST --ssh-port PORT
```

**What the branching measured**: at the 212 decisions where the student disagreed with the
teacher, the student's choice scored the same as the teacher's in 63% (within 0.05 in 77%), worse
by more than 0.05 in 14%, better in 9%; the worst 10% of disagreements carried 86% of the loss.

**Results** (`results.json`)
- Held-out fights: −0.297, paired with sft14b −0.006 ± 0.005 (72% of fights played identically).
- Full runs on the 50 seeds: 5 wins (10%, 95% CI 4–21%), mean floor 33.6 ± 1.7; paired with
  sft14b +0.3 ± 1.6 floors, with the teacher −4.7 ± 1.8.

Weights: [`branch14b-r1.zip`](https://github.com/wOhAolEi-ylz/sts-llm-combat/releases/download/models-2026-11-30/branch14b-r1.zip) in the release [models-2026-11-30](https://github.com/wOhAolEi-ylz/sts-llm-combat/releases/tag/models-2026-11-30) (not in git; `runs/branch/branch14b/r1` on the training machine).
