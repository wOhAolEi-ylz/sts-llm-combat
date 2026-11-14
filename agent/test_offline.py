"""Offline checks for the card-reward policy handler, using real logged game states.

  python agent/test_offline.py

Feeds CARD_REWARD states recorded by bridge.py (logs/) through the handler with each
policy (teacher, random, LLM against a local stub server) and checks the commands.
"""
import glob
import http.server
import json
import os
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bottled_ai"))

from rs.ai.requested_strike.config import DESIRED_CARDS_FOR_DECK  # noqa: E402
from rs.common.handlers.card_reward.common_card_reward_handler import CommonCardRewardHandler  # noqa: E402
from rs.machine.state import GameState  # noqa: E402
from rs.machine.the_bots_memory_book import TheBotsMemoryBook  # noqa: E402

import prompts  # noqa: E402
from macro_handlers import PolicyCardRewardHandler, Recorder  # noqa: E402
from policies import LLMPolicy, RandomPolicy, TeacherPolicy  # noqa: E402


def load_states(limit=200):
    out, seen = [], set()
    for path in sorted(glob.glob(os.path.join(HERE, "..", "logs", "session_*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if '"CARD_REWARD"' not in line:
                    continue
                msg = json.loads(line).get("state") or {}
                gs = msg.get("game_state") or {}
                if gs.get("screen_type") != "CARD_REWARD" or "choose" not in msg.get("available_commands", []):
                    continue
                key = (gs.get("seed"), gs.get("floor"), tuple(gs.get("choice_list") or []))
                if key in seen:
                    continue
                seen.add(key)
                out.append(msg)
                if len(out) >= limit:
                    return out
    return out


def game_state(msg):
    return GameState(json.loads(json.dumps(msg)), TheBotsMemoryBook())


class Stub(http.server.BaseHTTPRequestHandler):
    reply = "2"
    last_body = None

    def do_POST(self):
        Stub.last_body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        data = json.dumps({"choices": [{"message": {"content": Stub.reply}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def main():
    msgs = load_states()
    assert msgs, "no CARD_REWARD states in logs/"
    teacher = CommonCardRewardHandler(DESIRED_CARDS_FOR_DECK)
    tmp = tempfile.mkdtemp()
    rec = Recorder(tmp, "test")
    rec.run = {"run_id": "test", "seed": "TEST"}
    n_complete = 0

    # 1) teacher policy must reproduce the raw teacher exactly, and labels must be recoverable
    h = PolicyCardRewardHandler(teacher, TeacherPolicy(), rec)
    unlabeled = 0
    for msg in msgs:
        st = game_state(msg)
        if not h.can_handle(st):
            continue
        n_complete += 1
        raw = teacher.handle(game_state(msg)).commands
        got = h.handle(st).commands
        assert got == raw, (got, raw)
    with open(rec.path, encoding="utf-8") as f:
        recs = [json.loads(ln) for ln in f]
    unlabeled = sum(r["teacher_choice"] is None for r in recs)
    assert n_complete and len(recs) == n_complete, (n_complete, len(recs))
    assert unlabeled == 0, "%d teacher choices could not be mapped" % unlabeled
    picks = [r["options"][r["teacher_choice"]]["name"] for r in recs]
    print("teacher: %d post-combat card rewards, all labeled; skip rate %.0f%%"
          % (n_complete, 100.0 * picks.count(prompts.SKIP) / len(picks)))

    # 2) random policy: commands must be well-formed for the picked option
    h = PolicyCardRewardHandler(teacher, RandomPolicy(0), rec)
    for msg in msgs:
        st = game_state(msg)
        if h.can_handle(st):
            cmds = h.handle(st).commands
            assert cmds[0] in ("skip", "choose bowl") or cmds[0].startswith("choose "), cmds
    print("random: commands well-formed")

    # 3) LLM policy against a stub server
    srv = http.server.HTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = "http://127.0.0.1:%d/v1" % srv.server_port
    msg = next(m for m in msgs if PolicyCardRewardHandler(teacher, None, rec).can_handle(game_state(m)))
    n_opts = len(PolicyCardRewardHandler(teacher, None, rec).options(msg["game_state"]))

    cases = [("2", ["choose 1", "wait 30"], False),
             ("<think>hmm 3 cards</think>\n1", ["choose 0", "wait 30"], False),
             ("The deck lacks block.\nAnswer: %d" % n_opts, ["skip", "proceed"], False),
             ("I like option 99", None, True),
             ("no idea", None, True)]
    for reply, want, fallback in cases:
        Stub.reply = reply
        pol = LLMPolicy(url, "stub", extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        got = PolicyCardRewardHandler(teacher, pol, rec).handle(game_state(msg)).commands
        with open(rec.path, encoding="utf-8") as f:
            last = json.loads(f.readlines()[-1])
        assert last["fallback"] == fallback, (reply, last)
        if want:
            assert got == want, (reply, got)
        else:
            assert got == teacher.handle(game_state(msg)).commands, (reply, got)
    assert Stub.last_body["chat_template_kwargs"] == {"enable_thinking": False}
    print("llm: parsing, skip mapping, and teacher fallback OK")

    # unreachable server -> fallback, no crash
    pol = LLMPolicy("http://127.0.0.1:9/v1", "none", timeout=2)
    got = PolicyCardRewardHandler(teacher, pol, rec).handle(game_state(msg)).commands
    assert got == teacher.handle(game_state(msg)).commands
    print("llm: unreachable server falls back to teacher")
    srv.shutdown()

    print("\n--- sample prompt ---")
    r = recs[0]
    for m in prompts.card_reward_messages(r["state"], r["options"]):
        print("[%s]\n%s" % (m["role"], m["content"]))
    print("--- teacher answer: %s" % prompts.answer_text(r["teacher_choice"]))


if __name__ == "__main__":
    main()
