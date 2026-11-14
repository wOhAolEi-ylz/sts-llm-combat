"""In-game test for the RLHooks 'reload' command (run by CommunicationMod).

Point CommunicationMod's command= at this script and launch the game with mods
basemod,CommunicationMod,rlhooks. It plays a fixed seed to the first fight, then checks:
  A. reload mid-fight returns to the fight's start with identical hand/draw pile/monsters
  B. how long a reload takes
  C. after moving on to floor 2, copying the floor-1 autosave back and reloading
     restores the floor-1 fight exactly
Results go to test_results.json next to this script (rewritten after every step).
stdout is the command channel to the game: never print to it.
"""
import base64
import json
import os
import shutil
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
GAME_DIR = os.getcwd()          # CommunicationMod starts us in the game's working directory
SAVE = os.path.join(GAME_DIR, "saves", "IRONCLAD.autosave")
TAG = os.path.basename(GAME_DIR.rstrip("\\/"))   # "SlayTheSpire" or an instance dir like "i2"
BANK = os.path.join(HERE, "bank", TAG)
RESULTS = os.path.join(HERE, "test_results_%s.json" % TAG)
SEED = "RLHOOKS1"
results = {"seed": SEED, "game_dir": GAME_DIR, "steps": [], "done": False}


def save_results():
    with open(RESULTS, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def note(step, **kw):
    kw["step"] = step
    kw["t"] = round(time.time(), 2)
    results["steps"].append(kw)
    save_results()
    print("[test] %s %s" % (step, json.dumps(kw, ensure_ascii=False)[:300]), file=sys.stderr)


def watchdog():
    results["error"] = "watchdog: no progress for too long"
    save_results()
    os._exit(1)


timer = threading.Timer(900, watchdog)
timer.daemon = True
timer.start()


def send(cmd):
    sys.stdout.write(cmd + "\n")
    sys.stdout.flush()
    line = sys.stdin.readline()
    if not line:
        raise SystemExit("game closed the pipe")
    return json.loads(line)


def decode_save(path):
    raw = open(path, "rb").read().strip()
    if raw[:1] == b"{":
        return json.loads(raw)
    data = base64.b64decode(raw)
    key = b"key"
    return json.loads(bytes(b ^ key[i % len(key)] for i, b in enumerate(data)).decode("utf-8"))


def save_info(path):
    try:
        d = decode_save(path)
        return {"floor": d.get("floor_num"), "room": d.get("current_room"), "hp": d.get("current_health"),
                "mtime": round(os.path.getmtime(path), 2)}
    except Exception as e:   # noqa: BLE001 - report, don't crash the test
        return {"error": "%s: %s" % (type(e).__name__, e)}


def gs(msg):
    return msg.get("game_state") or {}


def in_combat(msg):
    g = gs(msg)
    return bool(g.get("combat_state")) and g.get("room_phase") == "COMBAT"


def at_turn_start(msg):
    return in_combat(msg) and ("play" in msg.get("available_commands", []) or "end" in msg.get("available_commands", []))


def signature(msg):
    g = gs(msg)
    cs = g.get("combat_state") or {}
    return {
        "floor": g.get("floor"), "hp": g.get("current_hp"), "turn": cs.get("turn"),
        "energy": (cs.get("player") or {}).get("energy"),
        "hand": [c["name"] for c in cs.get("hand", [])],
        "draw": [c["name"] for c in cs.get("draw_pile", [])],
        "monsters": [[m["name"], m["current_hp"], m.get("intent"), m.get("move_adjusted_damage")]
                     for m in cs.get("monsters", [])],
    }


def generic_step(msg):
    """Very simple legal policy: enough to get through Neow, the map, fights and rewards."""
    avail = msg.get("available_commands", [])
    g = gs(msg)
    screen = g.get("screen_type")
    if in_combat(msg) and screen in (None, "NONE"):
        cs = g["combat_state"]
        alive = [i for i, m in enumerate(cs["monsters"]) if not m.get("is_gone") and not m.get("half_dead")]
        if "play" in avail:
            for i, c in enumerate(cs["hand"]):
                if c.get("is_playable"):
                    if c.get("has_target"):
                        return "play %d %d" % (i + 1, alive[0])
                    return "play %d" % (i + 1)
        if "end" in avail:
            return "end"
    if screen == "CARD_REWARD" and "skip" in avail:
        return "skip"
    ss = g.get("screen_state") or {}
    if screen in ("HAND_SELECT", "GRID") and "confirm" in avail and (ss.get("selected_cards") or ss.get("selected")):
        return "confirm"
    if screen == "COMBAT_REWARD" and "proceed" in avail:
        return "proceed"
    if "choose" in avail:
        return "choose 0"
    for c in ("proceed", "confirm", "leave", "skip", "cancel", "return"):
        if c in avail:
            return c
    return "wait 30" if "wait" in avail else "state"


def drive_until(msg, cond, limit=400):
    for _ in range(limit):
        if cond(msg):
            return msg
        msg = send(generic_step(msg))
        if "error" in msg:
            msg = send("wait 30")
    raise RuntimeError("condition not reached; last screen %s" % gs(msg).get("screen_type"))


def reload_and_wait(label):
    t0 = time.time()
    msg = send("reload")
    if "error" in msg:
        note(label, ok=False, error=msg["error"])
        return None, None
    n = 0
    while not at_turn_start(msg) and n < 50:
        msg = send("wait 30")
        n += 1
    return msg, round(time.time() - t0, 2)


def main():
    os.makedirs(BANK, exist_ok=True)
    msg = send("ready")
    while msg.get("in_game") or "start" not in msg.get("available_commands", []):
        time.sleep(1)
        msg = send("state")
    msg = send("start ironclad 0 " + SEED)

    msg = drive_until(msg, at_turn_start)
    time.sleep(0.5)  # let the async saver flush the room-entry autosave
    sig0 = signature(msg)
    note("first_fight", signature=sig0, save=save_info(SAVE), avail=msg["available_commands"])
    bank_file = os.path.join(BANK, "floor%s.autosave" % sig0["floor"])
    shutil.copyfile(SAVE, bank_file)

    # A + B: play a few actions, reload, compare; three times
    times = []
    for trial in range(3):
        for _ in range(2 + trial):
            msg = send(generic_step(msg))
        mid = signature(msg)
        msg, dt = reload_and_wait("reload_%d" % trial)
        if msg is None:
            return
        sig = signature(msg)
        times.append(dt)
        diff = [k for k in sig0 if sig0[k] != sig[k]]
        note("reload_%d" % trial, seconds=dt, identical=not diff, differing=diff,
             before_reload=mid if diff else None, after=sig if diff else None)

    # C: finish the fight, enter floor 2, then restore the floor-1 save
    msg = drive_until(msg, lambda m: not in_combat(m))
    start_floor = sig0["floor"]
    msg = drive_until(msg, lambda m: (gs(m).get("floor") or 0) > start_floor)
    time.sleep(0.5)
    note("moved_on", floor=gs(msg).get("floor"), room=gs(msg).get("room_type"), save=save_info(SAVE))
    shutil.copyfile(bank_file, SAVE)
    msg, dt = reload_and_wait("restore_bank")
    if msg is None:
        return
    sig = signature(msg)
    diff = [k for k in sig0 if sig0[k] != sig[k]]
    note("restore_bank", seconds=dt, identical=not diff, differing=diff, after=sig if diff else None)
    results["reload_seconds"] = times
    results["done"] = True
    save_results()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        import traceback
        results["error"] = traceback.format_exc()
        save_results()
        traceback.print_exc(file=sys.stderr)
    finally:
        timer.cancel()
