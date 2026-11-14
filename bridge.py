"""CommunicationMod bridge for Slay the Spire.

CommunicationMod launches this script as a child process:
  * the game writes one JSON state per line to our stdin
  * we write one command per line to our stdout
  * our stderr is appended to <game dir>/communication_mod_errors.log

Every received state is logged (with the action we answered) to logs/session_*.jsonl,
which is the raw material for LLM training data. A simple random policy drives the game
so the output can be stress-tested unattended; use --passive to only record while a
human plays.
"""
import argparse
import json
import os
import random
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))


def send(cmd):
    sys.stdout.buffer.write(cmd.encode("ascii") + b"\n")
    sys.stdout.buffer.flush()


def decode(raw):
    try:
        return raw.decode("utf-8"), False
    except UnicodeDecodeError:
        return raw.decode("gbk", errors="replace"), True


class Stats:
    def __init__(self, path):
        self.path = path
        self.d = {
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "messages": 0, "bytes": 0, "parse_errors": 0, "non_utf8_lines": 0,
            "mod_errors": 0, "commands_sent": 0, "runs_started": 0, "runs_finished": 0,
            "max_gap_s": 0.0, "last_message_at": None, "max_floor": 0,
            "floors_at_run_end": [], "screen_types": {}, "stopped_reason": None,
            "ftue_popups": 0, "max_identical_streak": 0,
        }

    def save(self):
        # Never let bookkeeping kill the bridge: on Windows os.replace fails while
        # another process has the summary open, so retry briefly, then skip.
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.d, f, indent=2)
            for _ in range(5):
                try:
                    os.replace(tmp, self.path)
                    return
                except PermissionError:
                    time.sleep(0.05)
        except OSError as e:
            print("[bridge] could not save summary: %s" % e, file=sys.stderr)


class Policy:
    """Random-but-legal policy with a stuck detector."""

    def __init__(self, character, ascension):
        self.character = character
        self.ascension = ascension
        self.last_state_key = None
        self.repeat = 0
        self.last_action = None
        self.floor = None
        self.seen = {}          # state_key -> count on the current floor (catches A->B->A cycles)
        self.shop_floor = None
        self.loop_breaks = 0

    @staticmethod
    def state_key(msg):
        gs = msg.get("game_state", {})
        return json.dumps([msg.get("available_commands"), gs.get("screen_type"),
                           gs.get("choice_list"), gs.get("floor"), gs.get("current_hp"),
                           gs.get("combat_state")], sort_keys=True)

    def act(self, msg, avoid=None):
        avail = msg.get("available_commands", [])
        if not msg.get("in_game"):
            if "start" in avail:
                return "start %s %d" % (self.character, self.ascension)
            return "wait 30"

        key = self.state_key(msg)
        self.repeat = self.repeat + 1 if key == self.last_state_key else 0
        self.last_state_key = key
        # Tutorial popups (fresh profiles) block CommunicationMod; try to dismiss them.
        if msg.get("game_state", {}).get("screen_name") == "FTUE" and "key" in avail:
            return "key Confirm" if self.repeat % 2 == 0 else "key Cancel"

        gs = msg["game_state"]
        floor = gs.get("floor")
        if floor != self.floor:
            self.floor, self.seen = floor, {}
        if gs.get("action_phase") == "WAITING_ON_USER":
            self.seen[key] = self.seen.get(key, 0) + 1
        if self.repeat >= 6 or avoid or self.seen.get(key, 0) > 8:
            if self.seen.get(key, 0) > 8:
                self.loop_breaks += 1
            return self.fallback(avail, avoid or self.last_action, gs.get("choice_list"))

        screen = gs.get("screen_type")
        if screen == "SHOP_ROOM":
            if self.shop_floor == floor and "proceed" in avail:
                return "proceed"
            self.shop_floor = floor
        choices = gs.get("choice_list") or []
        potions = gs.get("potions") or []
        potions_full = bool(potions) and all(p.get("id") != "Potion Slot" for p in potions)

        if "choose" in avail and choices:
            if screen == "SHOP_SCREEN" and random.random() < 0.5:
                for c in ("leave", "return", "proceed", "cancel"):
                    if c in avail:
                        return c
            if screen == "CARD_REWARD" and "skip" in avail and random.random() < 0.15:
                return "skip"
            if "confirm" in avail and random.random() < 0.3:
                return "confirm"
            idx = list(range(len(choices)))
            if screen == "COMBAT_REWARD" and potions_full:
                idx = [i for i in idx if choices[i] != "potion"] or idx
                if not [i for i in idx if choices[i] != "potion"] and "proceed" in avail:
                    return "proceed"
            return "choose %d" % random.choice(idx)

        cs = gs.get("combat_state")
        if cs and ("play" in avail or "end" in avail):
            alive = [i for i, m in enumerate(cs.get("monsters", []))
                     if not m.get("is_gone") and not m.get("half_dead")]
            if "potion" in avail and alive and random.random() < 0.05:
                usable = [i for i, p in enumerate(potions) if p.get("can_use")]
                if usable:
                    s = random.choice(usable)
                    if potions[s].get("requires_target"):
                        return "potion use %d %d" % (s, random.choice(alive))
                    return "potion use %d" % s
            hand = cs.get("hand", [])
            playable = [i for i, c in enumerate(hand) if c.get("is_playable")]
            if "play" in avail and playable and random.random() < 0.9:
                i = random.choice(playable)
                if hand[i].get("has_target"):
                    if not alive:
                        return "end" if "end" in avail else "wait 30"
                    return "play %d %d" % (i + 1, random.choice(alive))
                return "play %d" % (i + 1)
            if "end" in avail:
                return "end"

        for c in ("confirm", "proceed", "leave", "return", "skip", "cancel", "end"):
            if c in avail:
                return c
        return "wait 30"

    def fallback(self, avail, avoid, choices=None):
        opts = [c for c in ("proceed", "confirm", "leave", "return", "skip", "cancel", "end")
                if c in avail and c != avoid]
        if opts:
            return random.choice(opts)
        if "choose" in avail and choices:
            return "choose %d" % random.randrange(len(choices))
        return "wait 30"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passive", action="store_true", help="only record states, never send commands")
    ap.add_argument("--max-runs", type=int, default=0, help="stop driving after N runs (0 = no limit)")
    ap.add_argument("--max-minutes", type=float, default=0, help="stop driving after N minutes (0 = no limit)")
    ap.add_argument("--character", default="IRONCLAD")
    ap.add_argument("--ascension", type=int, default=0)
    ap.add_argument("--log-dir", default=os.path.join(HERE, "logs"))
    args = ap.parse_args()

    os.makedirs(args.log_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = open(os.path.join(args.log_dir, "session_%s.jsonl" % stamp), "a", encoding="utf-8")
    stats = Stats(os.path.join(args.log_dir, "summary_%s.json" % stamp))
    policy = Policy(args.character, args.ascension)
    t0 = time.time()

    send("ready")
    stats.save()

    last_t = None
    last_good = None
    driving = not args.passive
    was_in_game = False
    seq = 0

    while True:
        raw = sys.stdin.buffer.readline()
        if not raw:
            stats.d["stopped_reason"] = stats.d["stopped_reason"] or "stdin closed (game exited)"
            stats.save()
            break
        now = time.time()
        seq += 1
        s = stats.d
        s["messages"] += 1
        s["bytes"] += len(raw)
        if last_t is not None:
            s["max_gap_s"] = max(s["max_gap_s"], round(now - last_t, 3))
        last_t = now
        s["last_message_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

        text, non_utf8 = decode(raw.rstrip(b"\r\n"))
        s["non_utf8_lines"] += non_utf8
        try:
            msg = json.loads(text)
        except ValueError as e:
            s["parse_errors"] += 1
            out.write(json.dumps({"seq": seq, "t": now, "parse_error": str(e), "raw": text}) + "\n")
            out.flush()
            stats.save()
            continue

        avoid = None
        if "error" in msg:
            s["mod_errors"] += 1
            avoid = policy.last_action
            print("[bridge] mod error after %r: %s" % (policy.last_action, msg["error"]), file=sys.stderr)
        else:
            last_good = msg

        in_game = bool(msg.get("in_game")) if "error" not in msg else was_in_game
        gs = msg.get("game_state") or {}
        if gs:
            st = gs.get("screen_type") or "?"
            s["screen_types"][st] = s["screen_types"].get(st, 0) + 1
            s["max_floor"] = max(s["max_floor"], gs.get("floor") or 0)
        if in_game and not was_in_game:
            s["runs_started"] += 1
        if was_in_game and not in_game:
            s["runs_finished"] += 1
        if gs.get("screen_type") in ("GAME_OVER", "COMPLETE") and policy.last_action != "proceed":
            s["floors_at_run_end"].append(gs.get("floor"))
        was_in_game = in_game

        if driving:
            if args.max_runs and s["runs_finished"] >= args.max_runs and not in_game:
                driving, s["stopped_reason"] = False, "max runs reached"
            elif args.max_minutes and now - t0 > args.max_minutes * 60 and not in_game:
                driving, s["stopped_reason"] = False, "max minutes reached"

        if gs.get("screen_name") == "FTUE":
            s["ftue_popups"] += 1

        action = None
        if driving and last_good is not None and msg.get("ready_for_command", True):
            try:
                action = policy.act(last_good, avoid=avoid)
            except Exception:
                traceback.print_exc()
                action = "wait 30"
            policy.last_action = action
            s["max_identical_streak"] = max(s["max_identical_streak"], policy.repeat)
            s["loop_breaks"] = policy.loop_breaks

        out.write(json.dumps({"seq": seq, "t": round(now, 3), "state": msg, "action": action},
                             ensure_ascii=False) + "\n")
        out.flush()
        if action:
            send(action)
            s["commands_sent"] += 1
        stats.save()


if __name__ == "__main__":
    main()
