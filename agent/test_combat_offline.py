"""Offline checks for the combat pipeline, using real combat states from logs/.

  python agent/test_combat_offline.py

Covers action enumeration, teacher-label mapping (bottled_ai's battle search on each
state), prompt rendering, the LLM path against a stub server, the fight reward, and the
group exporter on synthetic records.
"""
import glob
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bottled_ai"))

from rs.ai.requested_strike.requested_strike import REQUESTED_STRIKE  # noqa: E402
from rs.machine.state import GameState  # noqa: E402
from rs.machine.the_bots_memory_book import TheBotsMemoryBook  # noqa: E402

import combat_prompts as cp  # noqa: E402
from combat_handlers import FightTracker, PolicyCombatHandler, is_teacher_combat_handler  # noqa: E402
from macro_handlers import Recorder  # noqa: E402
from policies import EndTurnPolicy, LLMPolicy, RandomPolicy, TeacherPolicy  # noqa: E402


def load_combat_states(limit=60):
    out, seen = [], set()
    for path in sorted(glob.glob(os.path.join(HERE, "..", "logs", "session_*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for line in f:
                msg = json.loads(line).get("state") or {}
                gs = msg.get("game_state") or {}
                if not gs.get("combat_state") or gs.get("screen_type") not in ("NONE", None):
                    continue
                if "play" not in msg.get("available_commands", []):
                    continue
                cs = gs["combat_state"]
                key = (gs.get("seed"), gs.get("floor"), cs.get("turn"), tuple(c["uuid"] for c in cs["hand"]))
                if key in seen:
                    continue
                seen.add(key)
                out.append(msg)
                if len(out) >= limit:
                    return out
    return out


def gstate(msg):
    book = TheBotsMemoryBook()
    book.set_new_game_state()     # what Game.start does before a run
    return GameState(json.loads(json.dumps(msg)), book)


class Stub(http.server.BaseHTTPRequestHandler):
    reply = "1"

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        data = json.dumps({"choices": [{"message": {"content": Stub.reply}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def main():
    msgs = load_combat_states()
    assert msgs, "no combat states in logs/"
    tmp = tempfile.mkdtemp()
    rec = Recorder(tmp, "test")
    rec.run = {"run_id": "TEST_1"}
    tracker = FightTracker(rec, tmp)
    teachers = [h for h in REQUESTED_STRIKE.handlers if is_teacher_combat_handler(h)]

    # 1) actions: well-formed, de-duplicated, END last; draw pile carries no order
    n_actions = []
    for m in msgs:
        s = cp.compact_combat_state(m["game_state"])
        acts = cp.enumerate_actions(s, can_potion="potion" in m["available_commands"])
        assert acts[-1]["kind"] == "end"
        keys = [(a["kind"], a.get("card") or a.get("potion"), a.get("target"),
                 s["hand"][a["hand_index"]]["cost"] if a["kind"] == "play" else None) for a in acts]
        assert len(keys) == len(set(keys)), keys
        assert s["draw"] == sorted(s["draw"])
        for a in acts:
            assert cp.action_from_command(a["cmd"], s, acts) == acts.index(a), a
        n_actions.append(len(acts))
    print("actions: %d states, %.1f actions on average (max %d)"
          % (len(msgs), sum(n_actions) / len(n_actions), max(n_actions)))

    # 2) teacher labels: bottled_ai's choice maps onto the action list
    h = PolicyCombatHandler(teachers, TeacherPolicy(), rec, tracker)
    t0, unmapped, handled, kinds = time.time(), 0, 0, {}
    for m in msgs:
        st = gstate(m)
        if not h.can_handle(st):
            continue
        handled += 1
        s, acts = h._actions(st)
        _, idx = h.teacher(gstate(m), s, acts)
        unmapped += idx is None
        if idx is not None:
            kinds[acts[idx]["kind"]] = kinds.get(acts[idx]["kind"], 0) + 1
    print("teacher: %d decisions, %d unmapped, picks %s, %.3fs per teacher call"
          % (handled, unmapped, kinds, (time.time() - t0) / max(1, handled)))
    assert handled and unmapped == 0 and kinds.get("play", 0) > handled // 2

    # DEBUG intents (first state of a fight): the handler looks again before deciding
    h = PolicyCombatHandler(teachers, TeacherPolicy(), rec, tracker)
    dbg = [m for m in msgs if any(mo.get("intent") == "DEBUG" for mo in m["game_state"]["combat_state"]["monsters"])]
    if dbg:
        assert h.handle(gstate(dbg[0])).commands == ["wait 30"]
    print("debug intents: %d states, handler waits first" % len(dbg))
    msgs = [m for m in msgs if m not in dbg]

    # 3) handler with each simple policy returns exactly one listed command
    for pol in (TeacherPolicy(), RandomPolicy(0), EndTurnPolicy()):
        h = PolicyCombatHandler(teachers, pol, rec, tracker)
        for m in msgs[:15]:
            st = gstate(m)
            if h.can_handle(st):
                s, acts = h._actions(gstate(m))
                cmds = [c for c in h.handle(st).commands if not c.startswith("wait")]
                # the teacher may name a duplicate copy of a card ("play 4" vs listed "play 2")
                assert cmds and cp.action_from_command(cmds[0], s, acts) is not None, (pol.name, cmds)
                if pol.name == "end_turn":
                    assert cmds == ["end"]
    print("policies: teacher/random/end_turn produce listed commands")

    # 4) LLM against a stub: "1" -> first action; garbage -> teacher fallback
    srv = http.server.HTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = "http://127.0.0.1:%d/v1" % srv.server_port
    m = next(m for m in msgs if PolicyCombatHandler(teachers, TeacherPolicy(), rec, tracker).can_handle(gstate(m)))
    h = PolicyCombatHandler(teachers, LLMPolicy(url, "stub"), rec, tracker, log=False)
    s, acts = h._actions(gstate(m))
    Stub.reply = "1"
    assert h.handle(gstate(m)).commands == [acts[0]["cmd"]]
    Stub.reply = "no idea"
    teacher_cmds = h.teacher(gstate(m), s, acts)[0].commands
    assert h.handle(gstate(m)).commands == teacher_cmds
    srv.shutdown()
    print("llm: choice parsing and lazy teacher fallback OK")

    # 5) reward
    base = {"start_hp": 60, "end_hp": 50, "max_hp": 80, "potions_used": 1}
    assert cp.fight_reward(dict(base, outcome="win")) == round(-10 / 80 - cp.POTION_COST, 4)
    assert cp.fight_reward(dict(base, outcome="death")) == cp.DEATH_REWARD
    assert cp.fight_reward(dict(base, outcome="timeout")) is None
    print("reward: OK")

    # 6) group exporter on synthetic records (3 attempts, one death)
    d0 = {"type": "combat_decision", "fight_id": "F", "floor": 1, "turn": 1, "policy": "random",
          "state": cp.compact_combat_state(m["game_state"]), "actions": acts, "choice": 0}
    path = os.path.join(tmp, "macro_synthetic.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for k, (hp, outcome) in enumerate([(70, "win"), (55, "win"), (0, "death")]):
            f.write(json.dumps(dict(d0, attempt=k)) + "\n")
            f.write(json.dumps({"type": "fight_end", "fight_id": "F", "attempt": k, "start_hp": 80,
                                "end_hp": hp, "max_hp": 80, "potions_used": 0, "outcome": outcome}) + "\n")
        f.write(json.dumps({"type": "fight_end", "fight_id": "F", "attempt": "cont", "start_hp": 80,
                            "end_hp": 80, "max_hp": 80, "potions_used": 0, "outcome": "win"}) + "\n")
    out = os.path.join(tmp, "groups.jsonl")
    subprocess.run([sys.executable, os.path.join(HERE, "build_groups.py"), "--inputs", path, "--out", out],
                   check=True, capture_output=True)
    rows = [json.loads(ln) for ln in open(out, encoding="utf-8")]
    advs = [r["advantage"] for r in rows]
    assert len(rows) == 3 and advs[0] > advs[1] > advs[2] and abs(sum(advs)) < 1e-3, advs
    print("groups: advantages %s" % advs)

    print("\n--- sample combat prompt ---")
    for msg in cp.combat_messages(s, acts):
        print("[%s]\n%s" % (msg["role"], msg["content"]))


if __name__ == "__main__":
    main()
