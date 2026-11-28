# Status (2026-11-28)

Goal: a local LLM (final model **Qwen3-14B** + LoRA) that plays Slay the Spire combat. First it
learns from bottled_ai's battle search (SFT), then from its own play (fight-level GRPO).
The final metrics are in-game: **win rate and mean floor** over whole runs, where the model plays
the fights and bottled_ai does the rest. Teacher agreement is only an intermediate check.

## Done

| Step | Result |
|---|---|
| Data collection | 288 finished teacher runs (Ironclad, bottled_ai `REQUESTED_STRIKE`, about 20% wins) on up to 8 instances: 81,693 combat decisions in `data/macro_*.jsonl`, 5,004 room-entry saves in `data/fight_bank/`. |
| SFT data | `data/sft_combat/*.tok.*`: 74,688 train / 7,005 validation examples (261 / 27 runs, split by run with `build_sft.is_val`). Mean 361 tokens (p99 587). Tokenized with the Qwen3 tokenizer, which is the same for 4B and 14B. |
| Pipeline check on Qwen3-4B | Smoke LoRA run: 56% teacher agreement on validation; played in game through `agent/serve_lora.py` (died on floor 8). |
| Held-out evaluation | `data/eval/fights.jsonl`: 240 banked fights from validation runs only (every elite and boss fight, plus normal fights per act). `scripts/run_eval.py` + `agent/eval_report.py`. |
| Baselines on it | fight reward / survival: teacher **−0.273 / 90.8%**, random −0.981 / 45.4%, end turn −1.484 / 1.3% (`data/eval/report_baselines.json`). |
| Replay determinism | Teacher replays reproduce the original end HP in 230/240 fights. 8 of the 10 mismatches are boss fights where a random-card potion (Attack/Power Potion, Entropic Brew) was drunk, and those can roll differently after a reload. GRPO groups therefore carry a little extra noise in boss fights. |
| GRPO | `agent/train_grpo.py` + `scripts/grpo_loop.py`: smoke-tested locally on 4B. With `--remote`, the loop was tested end to end against a fake server in WSL (resume, dropped tunnel), but **not yet on a real GPU server**. |

## Next

1. Rent one 80 GB GPU (H100 / H800): Vast.ai or AutoDL, CUDA 12.8+, a disk of at least 100–150 GB. Add this
   machine's SSH public key to the platform account first (every machine needs its own key).
2. Run the steps in [cloud/README.md](../cloud/README.md), in order: `sync.ps1 up`, `setup.sh`,
   a 20-step smoke SFT (memory, speed), the full SFT `sft14b` for 2 epochs, then `sync.ps1 down sft14b`.
3. Held-out evaluation of `sft14b`: vLLM on the server, game instances here, through the tunnel.
   Compare it with the teacher fight by fight (`eval_report.py`).
4. GRPO: `scripts/grpo_loop.py --remote`, evaluating every few rounds.
5. Final comparison in whole runs (win rate, mean floor): teacher, SFT, GRPO.

Not verified on a real server: the vLLM flags in `cloud/serve_vllm.sh` (`--generation-config vllm`,
LoRA options), that `stop_vllm.sh` frees the GPU memory, and Windows scp paths against a real host.

## Things to know

- The game must run in **English**: the prompts use card, relic and monster names.
  `scripts/check_setup.py --fix-prefs` sets this, along with Fast Mode and tutorial tips seen.
- Unseen tutorial popups and an unnamed profile (Save Slot screen) both block Communication Mod.
- bottled_ai sends empty commands on screens it doesn't know (e.g. the Elixir potion); the agent
  then falls back to defaults. It also aborts a run after 10k log lines, so the count is reset on each reload.
- The first combat state shows intent `DEBUG`; the agent waits once.
- Smoke Bomb is left out of the LLM's actions.
- Parallel instances live in `<steamapps>\common\SlayTheSpire_iN` (`scripts/launch_instances.ps1`).
  They need the `jre` junction, otherwise ModTheSpire can't find Steam.
- Running the game on a Linux server (Xvfb, no Steam client) is untested, so the game stays on a
  Windows machine and only the model goes to the cloud.
