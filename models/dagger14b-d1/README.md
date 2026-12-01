# dagger14b-d1: DAgger

sft14b after one round of DAgger (`scripts/dagger.py`).

**Training** (`train_args.json`, `train_log.jsonl`, `loop.json`)
- The student (sft14b) played 700 saved training fights (half elite or boss); the teacher labelled
  all 13,717 states the student reached.
- Fine-tuned from sft14b on those plus the same number of original SFT examples (27,434 in all):
  lr 1e-4, batch 16, one epoch, last checkpoint.
- Diagnosis: the student agreed with the teacher on 85.2% of its own states, against 84.0% on the
  teacher's states, so there was no covariate shift for DAgger to correct.

```
python scripts/dagger.py --run dagger14b --start runs/sft14b --rounds 1 --fights 700 \
    --remote root@HOST --ssh-port PORT
```

**Results** (`train_eval.json`, `results.json`)
- Teacher agreement on validation: 83.7%.
- Held-out fights: −0.298, paired with sft14b −0.007 ± 0.010.
- Full runs on the 50 seeds: 5 wins (10%, 95% CI 4–21%), mean floor 32.0 ± 1.7; paired with
  sft14b −1.3 ± 1.5 floors, with the teacher −6.3 ± 1.9.

Weights: [`dagger14b-d1.zip`](https://github.com/wOhAolEi-ylz/sts-llm-combat/releases/download/models-2026-11-30/dagger14b-d1.zip) in the release [models-2026-11-30](https://github.com/wOhAolEi-ylz/sts-llm-combat/releases/tag/models-2026-11-30) (not in git; `runs/dagger/dagger14b/d1` on the training machine).
