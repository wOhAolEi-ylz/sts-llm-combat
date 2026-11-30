# agent

[bottled_ai](https://github.com/xaved88/bottled_ai) (MIT, cloned to `../bottled_ai`) plays
the game. Two kinds of decisions can be handed to a policy, usually an LLM:

| Decision | Flag | Teacher (bottled_ai) |
|---|---|---|
| Post-combat card rewards | `--policy` | priority list |
| Combat actions: play card → target, drink potion, end turn | `--combat-policy` | per-turn search plus potion rules |

The teacher is asked at every decision. Its pick is logged as the label, and it takes over
when an LLM reply can't be parsed. Everything else (map, shop, events, card-select screens
inside combat) stays with bottled_ai.

With `--combat-groups G`, every monster, elite and boss fight is played **G times from the
same start**, using the `reload` command from the [RLHooks mod](../rlhooks/README.md). The
fight is then played once more by the teacher, so the run continues. This produces GRPO
groups.

Instead of whole runs, the agent can also play a list of **banked fights** (room-entry saves
in `../data/fight_bank`), each rebuilt with `reload <file>`:
- `--eval-fights FILE`: each fight once, logs to `../data/eval/logs` (held-out evaluation,
  `../scripts/run_eval.py`);
- `--train-fights FILE --attempts G`: each fight G times in a row, one GRPO group per fight,
  logs to `../data/grpo/logs` (`../scripts/grpo_loop.py`).
These logs stay out of `../data/` itself, so `build_sft.py` never trains on held-out fights.
`--no-teacher-labels` skips the teacher's search on every decision when no label is needed.

## Files

| File | What it does |
|---|---|
| `run_agent.py` | CommunicationMod entry point. Options are listed in `--help`. Also reads `agent_args.txt` from the game's working directory, so each instance can have its own settings. |
| `combat_prompts.py` | Combat state compaction, legal-action list, prompt text, fight reward. Pure functions. `use_effects()` switches to the prompt version with each action's immediate result. |
| `combat_effects.py` | That result text: one card play simulated with bottled_ai's battle calculator from the logged state (enemy HP/block/debuffs, kills, your block/HP/energy/draws), fixed potion texts, unblocked damage for end turn. |
| `check_effects.py` | Checks `combat_effects` against the game: the simulated play vs the next logged state (on the SFT logs: 96.5% of 57k plays exact, 99.6% within 2 HP/block). |
| `combat_handlers.py` | Combat policy handler, fight tracker and fight bank, rollout groups, the game loop. |
| `prompts.py`, `macro_handlers.py` | The same pieces for card rewards, plus the JSONL recorder and run-outcome record. |
| `policies.py` | `teacher`, `random`, `eps_teacher`, `end_turn`, and `llm` (any OpenAI-compatible server). |
| `savefile.py` | Decodes and copies `saves/<CLASS>.autosave`. |
| `build_sft.py` | Logs → SFT chat data (`--task card_reward` or `--task combat`; `--effects` for prompts with action results, played with `run_agent.py --prompt-effects`). |
| `tokenize_sft.py` | SFT chat data → token ids with the Qwen chat template, loss on the answer only. |
| `train_lora.py` | LoRA SFT on the tokenized data; keeps the adapter with the lowest validation loss. |
| `serve_lora.py` | Small OpenAI-compatible server (transformers) for a base model plus adapter, for local play on Windows where vLLM does not run. |
| `make_eval_set.py` | Picks the held-out evaluation fights: banked fights from validation runs only (240: every elite and boss, plus normal fights per act). |
| `eval_report.py` | Summarises held-out evaluations per policy: fight reward, survival, HP lost, potions, reward by room type, teacher agreement, paired difference to the teacher. |
| `build_groups.py` | Rollout groups → GRPO rows with group-normalised advantages. Fallback decisions are left out, and so are attempts that were mostly fallbacks (e.g. while the model server was unreachable). |
| `train_grpo.py` | One GRPO update of the LoRA policy: clipped surrogate on the answer tokens plus a k3 KL penalty to the SFT adapter. |
| `make_branch_tasks.py` | Single-decision GRPO: picks decisions in recorded fights (training runs only, teacher/student disagreements first) and the candidate actions to try at each. |
| `build_branch_rows.py` | Branch results (`run_agent.py --branch-tasks`: replay to the decision, play each candidate, teacher finishes) -> GRPO rows, one group per decision. |
| `full_report.py` | Full-run evaluation report (`scripts/full_eval.py`): win rate with a 95% interval, mean/median floor, where runs ended, and the floor difference and win counts against a reference policy on the same seeds. |
| `test_offline.py`, `test_combat_offline.py` | Offline checks on real logged states, with a stub LLM server. |

## Running

`config.properties` (shared by all instances; `python scripts/check_setup.py --write-config` writes it):
```
command=C\:/path/to/python.exe -u C\:/path/to/sts-rl/agent/run_agent.py --runs 1
```

Per-instance settings go in `steamapps\common\SlayTheSpire_iN\agent_args.txt`. For example:
```
--combat-policy llm --llm-url http://GPU_HOST:8000/v1 --llm-model sts-lora --no-think
--temperature 1.0 --combat-groups 8 --runs 50
```
Then start the instances with `..\scripts\launch_instances.ps1 -Count N`.

## From log record to LLM input

Every log line is structured data: the compact state, the list of legal actions, and the
indices of the teacher's and the policy's choices. The text the model sees is produced by
**one function per task**. The live agent and the data builders both call it, so training
prompts are byte-identical to play-time prompts.

```
combat_decision record ──combat_prompts.combat_messages(state, actions)──▶ [system, user]
                       └─ answer_text(index) ─────────────────────────────▶ assistant: "3"
```

- **System message**: the role, and what to optimise (win, keep HP, potions are scarce).
- **User message**: floor and turn; your HP, block, energy and powers; relics; potions; each
  enemy with HP, block, intent and damage; total incoming damage; your hand; draw pile as
  sorted counts (its real order is never shown or logged); discard and exhaust piles; then
  a numbered action list, ending with "Reply with only the action number."
- **Target**: the 1-based action number. One or two tokens, so a decision costs a single
  short generation.

Duplicate actions are merged (two Strikes on the same enemy are one option), so no two
listed actions mean the same thing. With the Qwen3 tokenizer and chat template a combat
example is about 360 tokens on average (p99 about 590, longest 871), depending on hand size
and the number of enemies; a card reward example is about 230.

Output formats:
- SFT (`build_sft.py`): `{"messages": [system, user, assistant], "meta": {...}}`, the usual
  chat format for TRL `SFTTrainer` and LLaMA-Factory.
- Tokenized SFT (`tokenize_sft.py <sft dir>`): `<split>.tok.npz` with all token ids
  concatenated, per-example offsets and prompt lengths; `TokenizedSFT(path)[i]` gives
  `{"input_ids", "labels"}` with the system/user part labelled -100. Rendered with
  `enable_thinking=False`, the same prompt vLLM builds for `run_agent.py --no-think`.
- GRPO (`build_groups.py`): `{"messages": [system, user], "completion": "3", "advantage": A,
  "reward": r, "meta": {...}}`. The trainer applies the chat template, scores the completion
  tokens under the current policy, and weights them by `A`.

## Log records (`../data/macro_<time>_<tags>.jsonl`)

| `type` | Contents |
|---|---|
| `decision` | Card reward: `state`, `options`, `teacher_choice`, `choice`, LLM reply, latency, fallback flag |
| `combat_decision` | `fight_id`, `attempt`, `turn`, `state`, `actions` (each with its game command), `teacher_choice`, `choice`, `policy` |
| `fight_end` | `fight_id`, `attempt` (0..G-1, or `cont`), start and end HP, potions used, turns, outcome (`win`, `death`, `timeout`, `other`), `reward`, bank file |
| `run_end` / `run_abort` | Run outcome, or why the run stopped |

Fight reward (`combat_prompts.fight_reward`): HP change as a fraction of max HP, minus
0.05 per potion. A death scores −1.5. Timeouts and escapes are left out.
