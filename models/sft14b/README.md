# sft14b: supervised fine-tuning

LoRA on Qwen3-14B trained to imitate the teacher's combat choice. The starting point of every
other model except sft14b_fx.

**Training** (`train_args.json`, `train_log.jsonl`)
- Data: `data/sft_combat` (74,688 training / 7,005 validation examples from 288 teacher runs, split
  by run). Prompt: state as text plus the numbered legal actions; target: the teacher's action number.
- From the base model. LoRA r 16, alpha 32, dropout 0.05 on every linear layer. lr 2e-4, batch 16,
  2 epochs (9,336 steps), 3% warm-up, best checkpoint by validation loss (the last one).
- 5.1 h on one H100.

```
bash cloud/train_sft.sh sft14b --epochs 2 --batch-size 16 --grad-accum 1 --eval-examples 2000   # on the GPU server
```

**Results** (`train_eval.json`, `results.json`)
- Teacher agreement on validation: 84.0% (loss 0.219; always the most common answer: 25.6%).
- Held-out fights: reward −0.291 (teacher −0.273), paired with the teacher −0.018 ± 0.010;
  90.8% survived; agreement on its own play 84.1%.
- Full runs on the 50 seeds: 4 wins (8%, 95% CI 3–19%), mean floor 33.3 ± 1.8; paired with the
  teacher −5.0 ± 1.9 floors, seeds only the teacher won 10, only sft14b won 1 (p = 0.012).

Weights: [`sft14b.zip`](https://github.com/wOhAolEi-ylz/sts-llm-combat/releases/download/models-2026-11-30/sft14b.zip) in the release [models-2026-11-30](https://github.com/wOhAolEi-ylz/sts-llm-combat/releases/tag/models-2026-11-30) (not in git; `runs/sft14b` on the training machine).
