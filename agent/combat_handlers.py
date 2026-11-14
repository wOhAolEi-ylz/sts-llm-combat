"""Combat side of the agent, on top of bottled_ai.

- FightTracker: notices fight start/end on every state and writes `fight_end` records
  (HP before/after, potions drunk, outcome, reward). At the start of a fight in a monster,
  elite or boss room it can copy the room-entry autosave into a fight bank.
- PolicyCombatHandler: hands each combat decision (play card -> target, drink potion,
  end turn) to a policy. bottled_ai's battle search and potion rules are the teacher.
- GroupController: same-start rollout groups for GRPO. After an attempt ends (win, death
  or timeout) it restores the banked save and sends RLHooks' `reload`, G times; then one
  more reload lets the continuation policy (default: teacher) play the fight for real so
  the run goes on.
- RLGame: bottled_ai's Game loop plus those hooks, and tolerant of error replies.
"""
import copy
import json
import os
import time

import combat_prompts as cp
import savefile
from rs.common.handlers.common_battle_handler import CommonBattleHandler
from rs.helper import logger as bot_logger
from rs.helper.controller import await_controller
from rs.helper.logger import log_to_run
from rs.machine.game import DEFAULT_GAME_HANDLERS, Game
from rs.machine.handlers.handler import Handler
from rs.machine.handlers.handler_action import HandlerAction
from rs.machine.state import GameState

GROUP_ROOMS = {"MonsterRoom", "MonsterRoomElite", "MonsterRoomBoss"}


def in_fight(gs):
    return bool(gs.get("combat_state")) and gs.get("room_phase") == "COMBAT" \
        and gs.get("screen_type") != "GAME_OVER"


def copy_state(state):
    clone = copy.copy(state)
    clone.json = copy.deepcopy(state.json)
    return clone


def is_teacher_combat_handler(h):
    return isinstance(h, CommonBattleHandler) or type(h).__name__.startswith("Potions")


class FightTracker:
    def __init__(self, recorder, game_dir, bank_dir=None):
        self.recorder = recorder
        self.game_dir = game_dir
        self.bank_dir = bank_dir
        self.fight = None
        self.fights_started = 0
        self.attempt = 0                 # 0..G-1 inside a group, "cont" for the continuation
        self.new_attempt_pending = False
        self.just_ended = None
        self.pending_bank = None

    def reset_run(self):
        self.fight = None
        self.attempt = 0
        self.new_attempt_pending = False
        self.just_ended = None
        self.pending_bank = None

    def observe(self, gs):
        if in_fight(gs):
            if self.fight is None or self.new_attempt_pending:
                self._start(gs)
            cs = gs["combat_state"]
            self.fight["last_turn"] = cs.get("turn")
            self.fight["monsters_alive"] = sum(cp.alive(m) for m in cs.get("monsters", []))
        elif self.fight is not None:
            # The killing blow goes straight to the reward screen, so the outcome is read
            # from the first state after the fight, not from the last fight state.
            if gs.get("screen_type") == "GAME_OVER":
                won = bool((gs.get("screen_state") or {}).get("victory"))
                self.end(gs, "win" if won else "death")
            elif gs.get("room_phase") == "COMPLETE" or gs.get("screen_type") == "COMBAT_REWARD":
                self.end(gs, "escape" if self.fight.get("escaped") else "win")
            else:
                self.end(gs, "other")

    def _start(self, gs):
        fresh = not self.new_attempt_pending
        if fresh:
            self.attempt = 0
            self.fights_started += 1
            bank = self._bank(gs)
        else:
            bank = (self.fight or {}).get("bank") or self.pending_bank
        self.new_attempt_pending = False
        cs = gs["combat_state"]
        self.fight = {
            "fight_id": "%s_f%s" % (self.recorder.run.get("run_id"), gs.get("floor")),
            "attempt": self.attempt, "floor": gs.get("floor"), "act": gs.get("act"),
            "room_type": gs.get("room_type"),
            "monsters": [m.get("name") for m in cs.get("monsters", [])],
            "start_hp": gs.get("current_hp"), "max_hp": gs.get("max_hp"),
            "start_potions": [p.get("name") for p in gs.get("potions", []) if p.get("id") != "Potion Slot"],
            "potions_used": 0, "decisions": 0, "t0": time.time(), "bank": bank,
        }

    def _bank(self, gs):
        if not self.bank_dir or gs.get("room_type") not in GROUP_ROOMS:
            return None
        src = savefile.save_path(self.game_dir, gs.get("class"))
        if not os.path.isfile(src) or savefile.floor_of(src) != gs.get("floor"):
            return None      # the autosave isn't this room's entry save
        dst = os.path.join(self.bank_dir, "%s_f%s.autosave" % (self.recorder.run.get("run_id"), gs.get("floor")))
        savefile.copy(src, dst)
        return dst

    def end(self, gs, outcome):
        f = self.fight
        rec = {"type": "fight_end", "fight_id": f["fight_id"], "attempt": f["attempt"],
               "floor": f["floor"], "act": f["act"], "room_type": f["room_type"], "monsters": f["monsters"],
               "start_hp": f["start_hp"], "end_hp": 0 if outcome == "death" else gs.get("current_hp"),
               "max_hp": f["max_hp"], "end_max_hp": gs.get("max_hp"),
               "start_potions": f["start_potions"], "potions_used": f["potions_used"],
               "turns": f.get("last_turn"), "decisions": f["decisions"], "outcome": outcome,
               "seconds": round(time.time() - f["t0"], 2), "bank": f["bank"]}
        rec["reward"] = cp.fight_reward(rec)
        self.recorder.write(rec)
        self.pending_bank = f["bank"]
        self.fight = None
        self.just_ended = rec
        return rec


class PolicyCombatHandler(Handler):
    def __init__(self, teacher_handlers, policy, recorder, tracker, continuation_policy=None, log=True):
        self.teacher_handlers = teacher_handlers
        self.policy = policy
        self.continuation_policy = continuation_policy or policy
        self.recorder = recorder
        self.tracker = tracker
        self.log = log
        self.debug_waits = 0

    def _actions(self, state):
        avail = state.json.get("available_commands", [])
        s = cp.compact_combat_state(state.game_state())
        return s, cp.enumerate_actions(s, can_play="play" in avail, can_potion="potion" in avail)

    def can_handle(self, state):
        gs = state.game_state()
        avail = state.json.get("available_commands", [])
        if not in_fight(gs) or gs.get("screen_type") not in (None, "NONE") or "end" not in avail:
            return False
        if "play" not in avail and "potion" not in avail:
            return False
        return len(self._actions(state)[1]) >= 2   # a lone "end turn" is no decision

    def teacher(self, state, s, actions):
        for h in self.teacher_handlers:
            st = copy_state(state)
            if h.can_handle(st):
                ta = h.handle(st)
                if ta and ta.commands:
                    cmd = next((c for c in ta.commands if not c.startswith("wait")), "")
                    return ta, cp.action_from_command(cmd, s, actions)
        end = next(i for i, a in enumerate(actions) if a["kind"] == "end")
        return HandlerAction(commands=["end"]), end

    def handle(self, state):
        s, actions = self._actions(state)
        # The first state of a fight often shows intent DEBUG; look again before deciding.
        if any(m["alive"] and m["intent"] == "DEBUG" for m in s["monsters"]) and self.debug_waits < 3:
            self.debug_waits += 1
            return HandlerAction(commands=["wait 30"])
        self.debug_waits = 0

        policy = self.continuation_policy if self.tracker.attempt == "cont" else self.policy
        t_action, t_idx = (None, None)
        if policy.needs_teacher or self.log:
            t_action, t_idx = self.teacher(state, s, actions)
        idx, info = policy.choose("combat", s, actions, t_idx)
        if idx is None:   # LLM reply unusable and no teacher computed yet
            if t_action is None:
                t_action, t_idx = self.teacher(state, s, actions)
            idx, info["fallback"] = t_idx, True

        f = self.tracker.fight
        if f is not None:
            f["decisions"] += 1
        if self.log:
            self.recorder.write({
                "type": "combat_decision", "fight_id": f and f["fight_id"], "attempt": f and f["attempt"],
                "floor": s["floor"], "turn": s["turn"], "state": s, "actions": actions,
                "teacher_choice": t_idx, "choice": idx, "policy": policy.name, **info})
        if t_action is not None and idx == t_idx:
            return t_action
        return HandlerAction(commands=[actions[idx]["cmd"]])


class GroupController:
    def __init__(self, tracker, group_size, continuation="teacher", max_decisions=300):
        self.tracker = tracker
        self.group_size = group_size
        self.continuation = continuation
        self.max_decisions = max_decisions

    def intercept(self, gs, game):
        t = self.tracker
        if t.fight is not None and t.fight["decisions"] >= self.max_decisions and t.attempt != "cont":
            t.end(gs, "timeout")
        ended, t.just_ended = t.just_ended, None
        if ended is None or ended["attempt"] == "cont" or not ended.get("bank"):
            return None
        k = ended["attempt"]
        if k + 1 < self.group_size:
            nxt = k + 1
        elif self.continuation == "teacher":
            nxt = "cont"
        else:
            return None       # keep the last attempt's result and carry on
        savefile.copy(ended["bank"], savefile.save_path(t.game_dir, gs.get("class")))
        t.attempt, t.new_attempt_pending = nxt, True
        game.the_bots_memory_book.set_new_battle_state()
        game.the_bots_memory_book.set_new_turn_state()
        bot_logger.current_run_log_count = 0     # bottled_ai aborts a run after 10k log lines
        return ["reload"]


class RLGame(Game):
    def __init__(self, client, strategy, tracker, groups=None, max_fights=0):
        super().__init__(client, strategy)
        self.tracker = tracker
        self.groups = groups
        self.max_fights = max_fights

    def send(self, command):
        f = self.tracker.fight
        if f is not None and command.startswith("potion use"):
            f["potions_used"] += 1
            parts = command.split()
            pots = self.last_state.game_state().get("potions", [])
            if len(parts) > 2 and parts[2].isdigit() and int(parts[2]) < len(pots) \
                    and pots[int(parts[2])].get("id") == "SmokeBomb":
                f["escaped"] = True
        log_to_run("Sending message: " + command)
        data = json.loads(self.client.send_message(command, silent=True))
        if "error" in data:
            log_to_run("Error reply to %r: %s" % (command, data["error"]))
            data = json.loads(self.client.send_message("state", silent=True))
        self.last_state = GameState(data, self.the_bots_memory_book)

    def run(self):
        """bottled_ai's Game.run with the tracker/group hooks. Returns 'stopped' at --max-fights."""
        log_to_run("Starting Run")
        self.tracker.reset_run()
        while self.last_state.is_game_running():
            await_controller(self.last_state)
            self._Game__handle_state_based_logging()
            gs = self.last_state.game_state()
            self.tracker.observe(gs)
            if self.groups:
                cmds = self.groups.intercept(gs, self)
                if cmds:
                    for c in cmds:
                        self.send(c)
                    continue
            if self.max_fights and self.tracker.fights_started > self.max_fights:
                return "stopped"
            if self.game_over_handler.can_handle(self.last_state):
                for c in self.game_over_handler.handle(self.last_state, self.run_elites, self.run_bosses,
                                                       self.strategy.name):
                    self.send(c)
                break
            for handler in self.strategy.handlers + DEFAULT_GAME_HANDLERS:
                if handler.can_handle(self.last_state):
                    log_to_run("Handler: " + str(handler))
                    action = handler.handle(self.last_state)
                    # bottled_ai's handlers can return no commands for screens they don't know
                    # (e.g. Elixir's exhaust selection); fall through to the defaults instead of
                    # re-handling the same state forever.
                    if not action or not action.commands:
                        continue
                    if action.memory_book is not None:
                        self.the_bots_memory_book = action.memory_book
                    for c in action.commands:
                        self.send(c)
                    break
            else:
                raise Exception("no handler for this state")
        return "ended"
