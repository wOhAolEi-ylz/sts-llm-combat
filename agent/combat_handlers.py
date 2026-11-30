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
- EvalController: plays a fixed list of banked fights once each (held-out evaluation), so
  every policy faces exactly the same fights, then stops the run.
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


def reload_command(save):
    """RLHooks 'reload <file>': the mod writes the save into place itself, after any save the game
    still has queued (a won fight's post-combat save would otherwise overwrite a copied file)."""
    return "reload " + os.path.abspath(save).replace("\\", "/")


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
        self.fight_id_override = None    # set by EvalController: the eval fight's own id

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
            "fight_id": self.fight_id_override or "%s_f%s" % (self.recorder.run.get("run_id"), gs.get("floor")),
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
    def __init__(self, teacher_handlers, policy, recorder, tracker, continuation_policy=None, log=True,
                 teacher_labels=True):
        self.teacher_handlers = teacher_handlers
        self.policy = policy
        self.continuation_policy = continuation_policy or policy
        self.recorder = recorder
        self.tracker = tracker
        self.log = log
        self.teacher_labels = teacher_labels   # False: skip the teacher's search unless a policy needs it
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
        if policy.needs_teacher or (self.log and self.teacher_labels):
            t_action, t_idx = self.teacher(state, s, actions)
        idx, info = policy.choose("combat", s, actions, t_idx)
        if idx is None:   # LLM reply unusable and no teacher computed yet
            if t_action is None:
                t_action, t_idx = self.teacher(state, s, actions)
            idx, info["fallback"] = t_idx, True

        f = self.tracker.fight
        if f is not None:
            f["decisions"] += 1
        if self.log and not info.pop("no_log", False):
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
        t.attempt, t.new_attempt_pending = nxt, True
        game.the_bots_memory_book.set_new_battle_state()
        game.the_bots_memory_book.set_new_turn_state()
        bot_logger.current_run_log_count = 0     # bottled_ai aborts a run after 10k log lines
        return [reload_command(ended["bank"])]


class EvalController:
    """Plays each banked fight of a fixed list `attempts` times and records an `eval_result`
    per attempt (held-out evaluation: once; GRPO collection on train fights: G times).

    A fight is rebuilt from its room-entry save (same deck, relics, HP, potions, monsters and
    RNG), so different policies, or the G attempts of a group, face identical fights. The first
    fight is loaded from whatever state the new run is in (Neow); each later attempt right
    after the previous one ends, whether it was won, lost or timed out. The fight_end records
    carry attempt 0..G-1, as GroupController's do, so build_groups.py reads them the same way.
    After the last attempt `done` is set and RLGame.run returns 'eval_done'.
    """

    def __init__(self, tracker, recorder, fights, attempts=1, max_decisions=300):
        self.tracker = tracker
        self.recorder = recorder
        self.queue = list(fights)     # dicts with fight_id, bank (path), floor
        self.total = len(self.queue)
        self.attempts = attempts
        self.max_decisions = max_decisions
        self.current = None
        self.attempt = 0
        self.seen_start = False
        self.done = False

    def intercept(self, gs, game):
        t = self.tracker
        if t.fight is not None and t.fight["decisions"] >= self.max_decisions:
            t.end(gs, "timeout")
        ended, t.just_ended = t.just_ended, None
        if self.current is not None:
            if ended is None:
                if t.fight is not None and not self.seen_start:
                    self.seen_start = True
                    if t.fight["floor"] != self.current["floor"]:
                        raise RuntimeError("eval fight %s: expected floor %s after reload, got %s"
                                           % (self.current["fight_id"], self.current["floor"], t.fight["floor"]))
                return None
            res = {k: v for k, v in ended.items() if k not in ("type", "fight_id", "bank")}
            self.recorder.write({"type": "eval_result", "eval_fight": self.current["fight_id"],
                                 "index": self.total - len(self.queue) - 1, **res})
            if self.attempt + 1 < self.attempts:
                self.attempt += 1
                self.seen_start = False
                t.attempt, t.new_attempt_pending = self.attempt, True
                game.the_bots_memory_book.set_new_battle_state()
                game.the_bots_memory_book.set_new_turn_state()
                bot_logger.current_run_log_count = 0
                return [reload_command(self.current["bank"])]
            self.current = None
        if not self.queue:
            self.done = True
            return None
        self.current, self.attempt, self.seen_start = self.queue.pop(0), 0, False
        t.fight_id_override = self.current["fight_id"]
        t.attempt, t.new_attempt_pending = 0, False
        game.the_bots_memory_book.set_new_battle_state()
        game.the_bots_memory_book.set_new_turn_state()
        bot_logger.current_run_log_count = 0
        return [reload_command(self.current["bank"])]


class BranchPolicy:
    """Combat policy for branch tasks (BranchController): replays a recorded fight's actions up to
    one decision, plays a fixed candidate action there, and the teacher's choices after it.

    Every replayed state is checked against the recorded one (fingerprint); on a mismatch, or when
    a recorded action is not legal any more, `diverged` is set and the controller abandons the
    task. Where the recording played the teacher's own action (prefix_teacher), the replay asks
    the teacher again and plays its action: that is the only record of which copy of a duplicated
    card was played (the hand order, hence the discard order, hence the next reshuffle, depend on
    it) and it carries bottled_ai's memory-book update. Only the branch decision is logged."""
    name = "branch"

    def __init__(self):
        self.start(None, None)

    def start(self, task, candidate):
        """candidate: a task's candidate dict ({"key": action_key, ...}); branch_idx is its index in
        the replayed state's action list once the branch point is reached."""
        self.task, self.candidate, self.step, self.diverged, self.branch_idx = task, candidate, 0, None, None

    @property
    def needs_teacher(self):
        """Whether the decision about to be made needs the teacher (only after the branch point)."""
        t = self.task
        if t is None or self.diverged is not None or self.step > len(t["prefix"]):
            return True
        return self.step < len(t["prefix"]) and bool(t.get("prefix_teacher", [False] * len(t["prefix"]))[self.step])

    def choose(self, decision_type, s, actions, teacher_choice):
        t = self.task
        if t is None or self.diverged is not None:
            return teacher_choice, {"no_log": True}
        i, n = self.step, len(t["prefix"])
        self.step += 1
        if i > n:
            return teacher_choice, {"no_log": True}
        fp = json.loads(json.dumps(cp.fingerprint(s)))
        if fp != t["fingerprints"][i]:
            diff = {k: [want, got] for k, want, got in zip(cp.FINGERPRINT_FIELDS, t["fingerprints"][i], fp)
                    if want != got}
            self.diverged = "state at decision %d differs from the recording (recorded, now): %s" % (i, json.dumps(diff))
            return None, {"no_log": True}
        key = t["prefix"][i] if i < n else self.candidate["key"]
        idx = cp.find_action(key, s, actions)
        if idx is None:
            self.diverged = "action %s at decision %d is not legal in the replay" % (json.dumps(key), i)
            return None, {"no_log": True}
        if i < n:
            if t.get("prefix_teacher") and t["prefix_teacher"][i]:
                if teacher_choice is None or cp.action_key(actions[teacher_choice], s) != key:
                    self.diverged = "at decision %d the teacher now picks %s, the recording %s" % (
                        i, json.dumps(teacher_choice is not None and cp.action_key(actions[teacher_choice], s)),
                        json.dumps(key))
                    return None, {"no_log": True}
                return teacher_choice, {"no_log": True}   # the handler then sends the teacher's own action
            return idx, {"no_log": True}
        self.branch_idx = idx
        return idx, {"branch_task": t["fight_id"], "candidate_key": key,
                     "src_choice": self.candidate.get("src_choice", False),
                     "src_teacher": self.candidate.get("src_teacher", False)}


class BranchController:
    """Plays branch tasks (agent/make_branch_tasks.py): for each task, every candidate action at
    one decision of a recorded fight. Per candidate it restores the fight's room-entry save
    (RLHooks reload), BranchPolicy replays the recorded actions up to that decision, plays the
    candidate, and the teacher finishes the fight. Each candidate's fight reward goes into a
    `branch_result` record; agent/build_branch_rows.py turns them into GRPO rows (one group per
    task). A task whose replay diverges from the recording is abandoned. After each task an
    `eval_result` record (eval_fight = the task id) marks it done, so scripts/run_eval.play can
    shard, resume and count tasks like held-out fights. When the queue is empty `done` is set."""

    def __init__(self, tracker, recorder, policy, tasks, max_decisions=300):
        self.tracker, self.recorder, self.policy = tracker, recorder, policy
        self.queue = list(tasks)
        self.total = len(self.queue)
        self.max_decisions = max_decisions
        self.current, self.k, self.seen_start, self.done = None, 0, False, False

    def _reload(self, game):
        game.the_bots_memory_book.set_new_battle_state()
        game.the_bots_memory_book.set_new_turn_state()
        bot_logger.current_run_log_count = 0
        return [reload_command(self.current["bank"])]

    def intercept(self, gs, game):
        t, pol = self.tracker, self.policy
        if t.fight is not None and self.current is not None:
            if pol.diverged is not None:
                t.end(gs, "diverged")
            elif t.fight["decisions"] >= self.max_decisions:
                t.end(gs, "timeout")
        ended, t.just_ended = t.just_ended, None
        if self.current is not None:
            if ended is None:
                if t.fight is not None and not self.seen_start:
                    self.seen_start = True
                    if t.fight["floor"] != self.current["floor"]:
                        raise RuntimeError("branch task %s: expected floor %s after reload, got %s"
                                           % (self.current["fight_id"], self.current["floor"], t.fight["floor"]))
                return None
            task, cands = self.current, self.current["candidates"]
            self.recorder.write({
                "type": "branch_result", "task_id": task["fight_id"], "source_fight": task.get("source_fight"),
                "k": self.k, "candidate": pol.branch_idx, "candidate_key": cands[self.k]["key"],
                "src_choice": cands[self.k].get("src_choice", False),
                "src_teacher": cands[self.k].get("src_teacher", False), "outcome": ended["outcome"],
                "reward": None if pol.diverged else ended["reward"], "diverged": pol.diverged,
                "end_hp": ended["end_hp"], "potions_used": ended["potions_used"],
                "decisions": ended["decisions"], "seconds": ended["seconds"]})
            if pol.diverged is None and self.k + 1 < len(cands):
                self.k += 1
                self.seen_start = False
                pol.start(task, cands[self.k])
                t.attempt, t.new_attempt_pending = self.k, True
                return self._reload(game)
            self.recorder.write({"type": "eval_result", "eval_fight": task["fight_id"],
                                 "index": self.total - len(self.queue) - 1,
                                 "outcome": "diverged" if pol.diverged else "done",
                                 "candidates_played": self.k + 1, "diverged": pol.diverged})
            self.current = None
            pol.start(None, None)
        if not self.queue:
            self.done = True
            return None
        self.current, self.k, self.seen_start = self.queue.pop(0), 0, False
        pol.start(self.current, self.current["candidates"][0])
        t.fight_id_override = self.current["fight_id"]
        t.attempt, t.new_attempt_pending = 0, False
        return self._reload(game)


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
        """bottled_ai's Game.run with the tracker/group hooks. Returns 'ended', 'stopped' at
        --max-fights, or 'eval_done' when an EvalController has played all its fights."""
        log_to_run("Starting Run")
        self.tracker.reset_run()
        while self.last_state.is_game_running():
            await_controller(self.last_state)
            self._Game__handle_state_based_logging()
            gs = self.last_state.game_state()
            self.tracker.observe(gs)
            if self.groups:
                cmds = self.groups.intercept(gs, self)
                if getattr(self.groups, "done", False):
                    return "eval_done"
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
