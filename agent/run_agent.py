"""CommunicationMod entry point. bottled_ai plays the game; policies make two kinds of
decisions, each logged with bottled_ai's own choice as the teacher label:
  --policy         post-combat card rewards
  --combat-policy  combat actions (play card -> target, drink potion, end turn)
With --combat-groups G every monster/elite/boss fight is played G times from the same start
(RLHooks 'reload'), then once more by the continuation policy so the run continues.
With --eval-fights FILE the agent plays each banked fight in FILE once (make_eval_set.py)
instead of whole runs, writes logs to data/eval/logs, and exits. --train-fights FILE does the
same with --attempts G plays per fight (GRPO groups), logging to data/grpo/logs.

Point CommunicationMod's config.properties at this script (scripts/check_setup.py
--write-config does that), e.g.
  command=C\\:/path/to/python.exe -u C\\:/path/to/sts-rl/agent/run_agent.py --runs 5
The game starts it with the game folder (or an instance folder) as working directory,
which is where saves/ live.

stdout is the command channel to the game (bottled_ai writes commands via input()),
so nothing in this process may print to stdout; diagnostics go to stderr.
"""
import argparse
import json
import os
import shlex
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
BOT_DIR = os.path.abspath(os.path.join(HERE, "..", "bottled_ai"))
sys.path.insert(0, BOT_DIR)

from rs.ai.requested_strike.requested_strike import REQUESTED_STRIKE  # noqa: E402
from rs.ai.peaceful_pummeling.peaceful_pummeling import PEACEFUL_PUMMELING  # noqa: E402
from rs.ai.shivs_and_giggles.shivs_and_giggles import SHIVS_AND_GIGGLES  # noqa: E402
from rs.ai.pwnder_my_orbs.pwnder_my_orbs import PWNDER_MY_ORBS  # noqa: E402
from rs.api.client import Client  # noqa: E402
from rs.common.handlers.card_reward.common_card_reward_handler import CommonCardRewardHandler  # noqa: E402
from rs.helper.logger import init_log, log, log_new_run_sequence  # noqa: E402
from rs.helper.seed import make_random_seed  # noqa: E402
from rs.machine.ai_strategy import AiStrategy  # noqa: E402

from combat_handlers import (BranchController, BranchPolicy, EvalController, FightTracker,  # noqa: E402
                             GroupController, PolicyCombatHandler, RLGame, is_teacher_combat_handler)
from macro_handlers import PolicyCardRewardHandler, Recorder, RecordingGameOverHandler  # noqa: E402
from policies import TeacherPolicy, make_policy  # noqa: E402

STRATEGIES = {s.name: s for s in (REQUESTED_STRIKE, PEACEFUL_PUMMELING, SHIVS_AND_GIGGLES, PWNDER_MY_ORBS)}
POLICIES = ["teacher", "random", "eps_teacher", "llm", "end_turn"]


def build_strategy(base, card_policy, combat_policy, recorder, tracker, log_combat, teacher_labels=True):
    teacher_combat = [h for h in base.handlers if is_teacher_combat_handler(h)]
    combat = PolicyCombatHandler(teacher_combat, combat_policy, recorder, tracker,
                                 continuation_policy=TeacherPolicy(), log=log_combat, teacher_labels=teacher_labels)
    handlers, placed_combat, placed_card = [], False, False
    for h in base.handlers:
        if is_teacher_combat_handler(h) and not placed_combat:
            handlers.append(combat)
            placed_combat = True
        if isinstance(h, CommonCardRewardHandler) and not placed_card:
            handlers.append(PolicyCardRewardHandler(h, card_policy, recorder))
            placed_card = True
        handlers.append(h)   # teachers stay behind for everything the policy handlers skip
    if not (placed_combat and placed_card):
        raise RuntimeError("strategy %s lacks a battle or card reward handler" % base.name)
    name = "%s+%s/%s" % (base.name, card_policy.name, combat_policy.name)
    return AiStrategy(handlers=handlers, character=base.character, name=name)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="teacher", choices=POLICIES, help="card-reward policy")
    ap.add_argument("--combat-policy", default="teacher", choices=POLICIES)
    ap.add_argument("--combat-groups", type=int, default=1,
                    help="G > 1: play each monster/elite/boss fight G times from the same start")
    ap.add_argument("--continuation", default="teacher", choices=["teacher", "last"],
                    help="after a group: replay the fight with the teacher, or keep the last attempt")
    ap.add_argument("--max-attempt-decisions", type=int, default=300, help="timeout for one group attempt")
    ap.add_argument("--fight-bank", action="store_true", help="copy every fight's start save into the bank")
    ap.add_argument("--no-combat-log", action="store_true", help="don't record combat decisions")
    ap.add_argument("--no-teacher-labels", action="store_true",
                    help="log combat decisions without running the teacher's search on each (faster rollouts)")
    ap.add_argument("--max-fights", type=int, default=0, help="stop after this many fights (testing)")
    ap.add_argument("--eval-fights", help="JSONL from make_eval_set.py: play each of these banked fights once, "
                                          "then exit (logs go to data/eval/logs unless --out-dir is given)")
    ap.add_argument("--train-fights", help="JSONL of banked fights (grpo_loop.py): play each --attempts times "
                                           "as a GRPO group, then exit (logs go to data/grpo/logs unless --out-dir)")
    ap.add_argument("--attempts", type=int, default=8, help="group size G for --train-fights")
    ap.add_argument("--branch-tasks", help="JSONL from make_branch_tasks.py: for each task replay a recorded fight "
                                           "to one decision, try every candidate action there with the teacher "
                                           "finishing the fight, then exit (logs go to data/branch/logs)")
    ap.add_argument("--strategy", default="REQUESTED_STRIKE", choices=sorted(STRATEGIES))
    ap.add_argument("--runs", type=int, default=1, help="number of runs when no seeds are given")
    ap.add_argument("--seeds-file", help="one seed per line; plays exactly these seeds")
    ap.add_argument("--out-dir", default=None, help="default: data/, or data/eval/logs with --eval-fights")
    ap.add_argument("--tag", default="", help="extra label for the output file name")
    ap.add_argument("--policy-seed", type=int, default=None)
    ap.add_argument("--eps", type=float, default=0.2)
    ap.add_argument("--llm-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--llm-model", default="qwen")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--cot", action="store_true")
    ap.add_argument("--llm-extra", default="", help="JSON merged into the request body")
    ap.add_argument("--no-think", action="store_true", help="send enable_thinking=false (Qwen3 on vLLM)")
    ap.add_argument("--prompt-effects", action="store_true",
                    help="combat prompts list each action's immediate result (for models trained with "
                         "build_sft.py --effects; see combat_prompts.use_effects)")
    # All instances share one CommunicationMod command; an agent_args.txt in the instance's
    # working directory adds per-instance arguments (later ones win).
    extra = []
    per_instance = os.path.join(os.getcwd(), "agent_args.txt")
    if os.path.isfile(per_instance):
        with open(per_instance, encoding="utf-8") as f:
            extra = shlex.split(f.read(), comments=True)
    return ap.parse_args(sys.argv[1:] + extra)


class QuietClient(Client):
    """bottled_ai's Client without per-message logging (full JSON states made runs 8 MB+),
    keeping the reply to 'ready' so we can wait for the main menu."""

    def __init__(self):
        self.first_response = self.send_message("ready")

    def send_message(self, message, silent=True, before_run=False):
        return super().send_message(message, silent=True, before_run=before_run)


def wait_for_main_menu(client):
    state = json.loads(client.first_response)
    while state.get("in_game") or "start" not in state.get("available_commands", []):
        time.sleep(1)
        state = json.loads(client.send_message("state"))


def main():
    args = parse_args()
    if args.prompt_effects:
        import combat_prompts
        combat_prompts.use_effects(True)
    game_dir = os.getcwd()          # instance folder when run by launch_instances.ps1
    card_policy = make_policy(args.policy, args)
    combat_policy = make_policy(args.combat_policy, args)
    data_dir = os.path.join(HERE, "..", "data")
    eval_fights, attempts, mode_dir = None, 1, None
    if args.branch_tasks:
        # the replayed prefix and the continuation need no teacher labels; the branch policy
        # asks for the teacher only after the branch point
        combat_policy, args.no_teacher_labels = BranchPolicy(), True
    if args.eval_fights or args.train_fights or args.branch_tasks:
        # Banked-fight logs stay out of data/ itself, so build_sft.py never picks them up.
        path = args.eval_fights or args.train_fights or args.branch_tasks
        with open(path, encoding="utf-8") as f:
            eval_fights = [json.loads(line) for line in f if line.strip()]
        for e in eval_fights:
            e["bank"] = os.path.join(data_dir, "fight_bank", e["bank_file"])
        args.combat_groups = 1
        if args.eval_fights:
            mode_dir = os.path.join(data_dir, "eval", "logs")
        elif args.branch_tasks:
            mode_dir = os.path.join(data_dir, "branch", "logs")
        else:
            attempts, mode_dir = args.attempts, os.path.join(data_dir, "grpo", "logs")
    tag = "%s_%s" % (card_policy.name, combat_policy.name)
    if args.combat_groups > 1:
        tag += "_g%d" % args.combat_groups
    if args.eval_fights:
        tag += "_eval"
    elif args.branch_tasks:
        tag += "_branch"
    elif args.train_fights:
        tag += "_train"
    if args.tag:
        tag += "_" + args.tag
    instance = os.path.basename(game_dir.rstrip("\\/"))
    if instance != "SlayTheSpire":
        tag += "_" + instance
    out_dir = os.path.abspath(args.out_dir or mode_dir or data_dir)
    recorder = Recorder(out_dir, tag)
    bank_dir = None
    if eval_fights is None and (args.fight_bank or args.combat_groups > 1):
        bank_dir = os.path.join(out_dir, "fight_bank")
    tracker = FightTracker(recorder, game_dir, bank_dir)
    strategy = build_strategy(STRATEGIES[args.strategy], card_policy, combat_policy, recorder, tracker,
                              log_combat=not args.no_combat_log, teacher_labels=not args.no_teacher_labels)
    groups = None
    if args.branch_tasks:
        groups = BranchController(tracker, recorder, combat_policy, eval_fights, args.max_attempt_decisions)
    elif eval_fights is not None:
        groups = EvalController(tracker, recorder, eval_fights, attempts, args.max_attempt_decisions)
    elif args.combat_groups > 1:
        groups = GroupController(tracker, args.combat_groups, args.continuation, args.max_attempt_decisions)
    print("[agent] %s -> %s" % (strategy.name, recorder.path), file=sys.stderr)

    if eval_fights is not None:
        seeds = [None]     # one run; its first state only serves to load the first banked fight
    elif args.seeds_file:
        with open(args.seeds_file, encoding="utf-8") as f:
            seeds = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    else:
        seeds = [None] * args.runs

    init_log()
    log("Starting up agent with " + strategy.name)
    log_new_run_sequence()
    client = QuietClient()
    wait_for_main_menu(client)
    game = RLGame(client, strategy, tracker, groups=groups, max_fights=args.max_fights)
    game.game_over_handler = RecordingGameOverHandler(recorder)

    for i, seed in enumerate(seeds):
        seed = seed or make_random_seed()
        recorder.run = {"run_id": "%s_%d" % (seed, int(time.time())), "seed": seed, "run_index": i,
                        "policy": card_policy.name, "combat_policy": combat_policy.name,
                        "groups": args.combat_groups, "strategy": args.strategy, "tag": args.tag}
        try:
            game.start(seed)
            result = game.run()
        except Exception as e:
            recorder.write({"type": "run_abort", "error": "%s: %s" % (type(e).__name__, e)})
            log("Exception! " + str(e))
            log(traceback.format_exc())
            traceback.print_exc(file=sys.stderr)
            break   # the game is mid-run in an unknown state; stop rather than guess
        if result == "eval_done":
            recorder.write({"type": "eval_done", "fights": len(eval_fights)})
            break
        if result == "stopped":
            recorder.write({"type": "run_abort", "error": "stopped at --max-fights"})
            break
        if recorder.ended_run_id != recorder.run["run_id"]:
            recorder.write({"type": "run_abort", "error": "run ended without a game-over screen"})
            print("[agent] run %s ended without a game-over screen" % seed, file=sys.stderr)
        time.sleep(1)


if __name__ == "__main__":
    main()
