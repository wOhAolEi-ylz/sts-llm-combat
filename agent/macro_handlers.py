"""bottled_ai handlers that hand deck-building decisions to a policy and log them.

The rule-based handler stays in the loop as the teacher: it is always asked first, its
choice is logged as the label, and it is the fallback when the policy's answer is unusable.
"""
import copy
import json
import os
import time

import prompts
from rs.game.screen_type import ScreenType
from rs.machine.command import Command
from rs.machine.default_game_over import DefaultGameOverHandler
from rs.machine.handlers.handler import Handler
from rs.machine.handlers.handler_action import HandlerAction


class Recorder:
    """One JSONL file per session: 'decision' records plus a 'run_end' per run."""

    def __init__(self, out_dir, tag):
        os.makedirs(out_dir, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(out_dir, "macro_%s_%s.jsonl" % (stamp, tag))
        self.f = open(self.path, "a", encoding="utf-8")
        self.run = {}   # run_id, seed, run_index, policy, strategy; set by the main loop
        self.ended_run_id = None

    def write(self, rec):
        if rec.get("type") == "run_end":
            self.ended_run_id = self.run.get("run_id")
        rec = dict(self.run, **rec)
        rec.setdefault("t", round(time.time(), 3))
        self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.f.flush()


def teacher_choice_from_commands(commands, options):
    """Map the teacher's command list back to an index into `options`."""
    names = [o["name"] for o in options]
    for cmd in commands:
        parts = cmd.split()
        if not parts or parts[0] == "wait":
            continue
        if parts[0] == "skip" and prompts.SKIP in names:
            return names.index(prompts.SKIP)
        if parts[0] == "choose" and len(parts) == 2:
            if parts[1] == "bowl" and prompts.BOWL in names:
                return names.index(prompts.BOWL)
            if parts[1].isdigit() and int(parts[1]) < len(options):
                return int(parts[1])
        return None
    return None


class PolicyCardRewardHandler(Handler):
    """Post-combat card rewards (room_phase COMPLETE). Event, Neow and potion card choices
    keep going to the teacher, since their exit commands differ."""

    def __init__(self, teacher, policy, recorder):
        self.teacher = teacher
        self.policy = policy
        self.recorder = recorder

    def can_handle(self, state):
        gs = state.game_state()
        return (state.has_command(Command.CHOOSE)
                and state.screen_type() == ScreenType.CARD_REWARD.value
                and gs.get("room_phase") == "COMPLETE")

    def options(self, gs):
        ss = gs.get("screen_state") or {}
        opts = [prompts.card_option(c) for c in ss.get("cards", [])]
        if ss.get("bowl_available"):
            opts.append({"name": prompts.BOWL})
        if ss.get("skip_available", True):
            opts.append({"name": prompts.SKIP})
        return opts

    @staticmethod
    def commands_for(opt, index):
        if opt["name"] == prompts.SKIP:
            return ["skip", "proceed"]     # same exit the teacher uses after a combat
        if opt["name"] == prompts.BOWL:
            return ["choose bowl", "wait 30"]
        return ["choose %d" % index, "wait 30"]

    def handle(self, state):
        gs = state.game_state()
        # Read everything before the teacher runs: its helpers strip '+' from choice_list in place.
        options = self.options(gs)
        cstate = prompts.compact_state(gs)
        n_cards = len((gs.get("screen_state") or {}).get("cards", []))
        if len(gs.get("choice_list") or []) != n_cards + (1 if prompts.BOWL in [o["name"] for o in options] else 0):
            # choice_list and screen cards disagree; don't guess indices.
            return self.teacher.handle(state)

        teacher_action = self.teacher.handle(copy_state(state))
        t_idx = teacher_choice_from_commands(teacher_action.commands, options)
        idx, info = self.policy.choose("card_reward", cstate, options, t_idx)
        if idx is None:
            return teacher_action

        self.recorder.write({
            "type": "decision", "decision_type": "card_reward",
            "floor": gs.get("floor"), "act": gs.get("act"),
            "state": cstate, "options": options,
            "teacher_choice": t_idx, "teacher_commands": teacher_action.commands,
            "choice": idx, "policy": self.policy.name, **info,
        })
        if idx == t_idx:
            return teacher_action
        return HandlerAction(commands=self.commands_for(options[idx], idx))


def copy_state(state):
    """Shallow GameState copy with its own JSON, so teacher-side mutation stays local."""
    clone = copy.copy(state)
    clone.json = copy.deepcopy(state.json)
    return clone


class RecordingGameOverHandler(DefaultGameOverHandler):
    def __init__(self, recorder):
        self.recorder = recorder

    def handle(self, state, elites, bosses, strategy_name):
        gs = state.game_state()
        ss = gs.get("screen_state") or {}
        self.recorder.write({
            "type": "run_end", "floor": gs.get("floor"), "act": gs.get("act"),
            "victory": bool(ss.get("victory")), "score": ss.get("score"),
            "hp": gs.get("current_hp"), "max_hp": gs.get("max_hp"),
            "deck": [c.get("name") for c in gs.get("deck", [])],
            "relics": [r.get("name") for r in gs.get("relics", [])],
            "elites": list(elites), "bosses": list(bosses),
        })
        return super().handle(state, elites, bosses, strategy_name)
