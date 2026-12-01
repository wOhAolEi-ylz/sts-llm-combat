# Models

Five LoRA adapters on **Qwen3-14B** that play Slay the Spire combat, plus the teacher they learn
from. One folder per policy; the full write-up is [docs/EXPERIMENTS.md](../docs/EXPERIMENTS.md).

| Folder | Method | Starts from | Teacher agreement (val) | Held-out reward (paired vs sft14b) | Full runs: wins / 50, mean floor |
|---|---|---|---|---|---|
| [teacher](teacher/) | bottled_ai's search (third-party, unmodified) | — | 100% | −0.273 (+0.018 ± 0.010) | 13 (26%), 38.3 |
| [sft14b](sft14b/) | supervised fine-tuning on teacher decisions | Qwen3-14B | 84.0% | −0.291 (—) | 4 (8%), 33.3 |
| [grpo14b-r2](grpo14b-r2/) | fight-level GRPO, 2 rounds | sft14b | — | −0.298 (−0.007 ± 0.009) | 5 (10%), 33.1 |
| [dagger14b-d1](dagger14b-d1/) | DAgger, 1 round | sft14b | 83.7% | −0.298 (−0.007 ± 0.010) | 5 (10%), 32.0 |
| [branch14b-r1](branch14b-r1/) | single-decision branch GRPO, 1 update | sft14b | — | −0.297 (−0.006 ± 0.005) | 5 (10%), 33.6 |
| [sft14b_fx](sft14b_fx/) | SFT with each action's effect in the prompt | Qwen3-14B | 86.6% | −0.291 (+0.000 ± 0.009) | 6 (12%), 33.8 |

Every LLM model is below the teacher in full runs (4.5–6.3 floors less on the same seeds); none
differs significantly from sft14b.

Each model folder has:

| File | Contents |
|---|---|
| `README.md` | how it was trained and how it did |
| `train_args.json` | the arguments of `agent/train_lora.py` or `agent/train_grpo.py` |
| `train_log.jsonl` | training log (loss, and for SFT the periodic validation evals) |
| `train_eval.json` / `train_stats.json` | final validation agreement (SFT, DAgger) or update statistics (GRPO) |
| `loop.json` | rounds of the GRPO / DAgger / branch loop (where there is one) |
| `adapter_config.json` | the LoRA configuration |
| `results.json` | held-out fight summary and full-run summary |

**The weights are not in git** (one adapter is 246 MB and the Git LFS quota is small). They are
attached to the GitHub release
[models-2026-11-30](https://github.com/wOhAolEi-ylz/sts-llm-combat/releases/tag/models-2026-11-30),
one zip per model (`<folder>.zip`, which unpacks to `<folder>/` with `adapter_config.json` and
`adapter_model.safetensors`), with SHA-256 checksums in `SHA256SUMS.txt`. The base model
Qwen3-14B is not included. On the training machine the adapters are in `runs/` at the path given
in each `results.json` (`adapter_on_training_machine`). To play with an adapter, serve it with vLLM
(`cloud/serve_vllm.sh <adapter>`) and run `scripts/full_eval.py` or `scripts/run_eval.py`;
sft14b_fx also needs `--prompt-effects` in the agent arguments, because it was trained on prompts
with action effects.
