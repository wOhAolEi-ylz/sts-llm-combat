"""Unattended data collection: run N game instances and keep them alive.

  python scripts/collect.py --instances 2 --agent-args "--runs 1000 --fight-bank --tag collect"
  python scripts/collect.py --stop               # stop the watchdog and close its games
  python scripts/collect.py --stop --keep-games  # stop only the watchdog; games keep playing
  python scripts/collect.py --instances 4        # after --keep-games: adopts i1, i2, launches i3, i4
  python scripts/collect.py --instances 8 --stop-at 80000   # finish runs and close everything at 80k decisions

For each instance (steamapps/common/SlayTheSpire_iN, set up by launch_instances.ps1) it
writes agent_args.txt, starts the game, and restarts the game when its agent has written
nothing to data/ for --stale-minutes or the game process is gone (bottled_ai crashes stop
the agent; the game then idles). Games still running from an earlier watchdog (recorded in
data/collect_pids.json) are adopted instead of relaunched, so changing --instances does not
cut runs short. Every --report-minutes it appends a summary line (runs finished, fights,
combat decisions per instance) to data/collect.log.
"""
import argparse
import ctypes
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DATA = os.path.join(REPO, "data")
PIDS = os.path.join(DATA, "collect_pids.json")
LOG = os.path.join(DATA, "collect.log")
sys.path.insert(0, HERE)
from steam_paths import game_dir, workshop_jar  # noqa: E402

GAME = game_dir()            # $STS_GAME, or found through Steam's library folders
MTS = workshop_jar("mts", GAME)
MODS = "basemod,CommunicationMod,rlhooks"

SYNCHRONIZE, QUERY_LIMITED = 0x00100000, 0x1000
WAIT_TIMEOUT = 0x102


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def instance_dir(k):
    return GAME + "_i%d" % k


def read_pids():
    """{"watchdog": pid or None, "games": {k: pid}}; also reads the older {k: pid} format."""
    if not os.path.isfile(PIDS):
        return {"watchdog": None, "games": {}}
    with open(PIDS) as f:
        d = json.load(f)
    if "games" not in d:
        d = {"watchdog": None, "games": d}
    d["games"] = {int(k): v for k, v in d["games"].items()}
    return d


def image_name(pid):
    """Lower-case exe name of a running process, or None if it is gone."""
    k32 = ctypes.windll.kernel32
    k32.OpenProcess.restype = ctypes.c_void_p
    h = k32.OpenProcess(QUERY_LIMITED | SYNCHRONIZE, False, pid)
    if not h:
        return None
    try:
        if k32.WaitForSingleObject(ctypes.c_void_p(h), 0) != WAIT_TIMEOUT:
            return None
        buf, n = ctypes.create_unicode_buffer(1024), ctypes.c_ulong(1024)
        if not k32.QueryFullProcessImageNameW(ctypes.c_void_p(h), 0, buf, ctypes.byref(n)):
            return None
        return os.path.basename(buf.value).lower()
    finally:
        k32.CloseHandle(ctypes.c_void_p(h))


class Game:
    """A game process this watchdog launched (Popen) or adopted from an earlier watchdog (pid)."""

    def __init__(self, pid, popen=None):
        self.pid, self.popen = pid, popen
        self.handle = None
        if popen is None:
            k32 = ctypes.windll.kernel32
            k32.OpenProcess.restype = ctypes.c_void_p
            self.handle = k32.OpenProcess(SYNCHRONIZE, False, pid)  # held open, so the pid cannot be reused

    def alive(self):
        if self.popen is not None:
            return self.popen.poll() is None
        return bool(self.handle) and \
            ctypes.windll.kernel32.WaitForSingleObject(ctypes.c_void_p(self.handle), 0) == WAIT_TIMEOUT


def launch(k):
    d = instance_dir(k)
    p = subprocess.Popen(
        [os.path.join(GAME, "jre", "bin", "java.exe"), "-Xmx1G", "-Dfile.encoding=UTF-8", "-jar", MTS,
         "--skip-launcher", "--skip-intro", "--mods", MODS],
        cwd=d, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    return Game(p.pid, p)


def last_write(k, since):
    files = glob.glob(os.path.join(DATA, "macro_*_SlayTheSpire_i%d.jsonl" % k))
    times = [os.path.getmtime(f) for f in files if os.path.getmtime(f) >= since - 1]
    return max(times) if times else since


def instance_of(path):
    return int(path.rsplit("_i", 1)[1][:-len(".jsonl")])


class Tail:
    """Reads the complete lines appended to the instance data files since the last call."""

    def __init__(self):
        self.pos = {}

    def new_lines(self):
        out = []
        for path in glob.glob(os.path.join(DATA, "macro_*_SlayTheSpire_i*.jsonl")):
            pos, size = self.pos.get(path, 0), os.path.getsize(path)
            if size <= pos:
                self.pos[path] = min(pos, size)
                continue
            with open(path, "rb") as f:
                f.seek(pos)
                chunk = f.read(size - pos)
            end = chunk.rfind(b"\n")
            if end < 0:
                continue
            self.pos[path] = pos + end + 1
            k = instance_of(path)
            out.extend((k, line) for line in chunk[:end].split(b"\n"))
        return out


def is_run_end(line):
    return (b'"run_end"' in line or b'"run_abort"' in line) and \
        json.loads(line).get("type") in ("run_end", "run_abort")


def trim_unfinished_run(k):
    """Drop records written after the last finished run in instance k's newest data file."""
    files = sorted(glob.glob(os.path.join(DATA, "macro_*_SlayTheSpire_i%d.jsonl" % k)), key=os.path.getmtime)
    if not files:
        return
    with open(files[-1], "rb") as f:
        lines = [line for line in f.read().split(b"\n") if line.strip()]
    ends = [i for i, line in enumerate(lines) if is_run_end(line)]
    if ends and ends[-1] < len(lines) - 1:
        with open(files[-1], "wb") as f:
            f.write(b"\n".join(lines[:ends[-1] + 1]) + b"\n")
        log("instance %d: removed %d records of an unfinished run from %s"
            % (k, len(lines) - 1 - ends[-1], os.path.basename(files[-1])))


def summary():
    out = {}
    for f in glob.glob(os.path.join(DATA, "macro_*_SlayTheSpire_i*.jsonl")):
        inst = f.rsplit("_", 1)[-1][:-6]
        s = out.setdefault(inst, {"runs": 0, "aborts": 0, "fights": 0, "combat_decisions": 0, "max_floor": 0})
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if '"run_end"' in line:
                    s["runs"] += 1
                    s["max_floor"] = max(s["max_floor"], json.loads(line).get("floor") or 0)
                elif '"run_abort"' in line:
                    s["aborts"] += 1
                elif '"fight_end"' in line:
                    s["fights"] += 1
                elif '"combat_decision"' in line:
                    s["combat_decisions"] += 1
    return dict(sorted(out.items()))


def stop(keep_games):
    d = read_pids()
    w = d["watchdog"]
    if w and image_name(w) == "python.exe":
        # no /T: the games are child processes of the watchdog and must survive --keep-games
        subprocess.run(["taskkill", "/PID", str(w), "/F"], capture_output=True)
        print("stopped watchdog (pid %s)" % w)
    elif not d["games"]:
        print("no running collection recorded")
        return
    else:
        print("no watchdog recorded (older pid file); stop it by pid if it is still running")
    if keep_games:
        d["watchdog"] = None
        with open(PIDS, "w") as f:
            json.dump(d, f)
        print("games left running: %s" % d["games"])
        return
    for k, pid in sorted(d["games"].items()):
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        print("stopped instance %s (pid %s)" % (k, pid))
    os.remove(PIDS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", type=int, default=2)
    ap.add_argument("--agent-args", default="--runs 1000 --fight-bank --tag collect")
    ap.add_argument("--stale-minutes", type=float, default=6)
    ap.add_argument("--report-minutes", type=float, default=15)
    ap.add_argument("--stop", action="store_true")
    ap.add_argument("--keep-games", action="store_true", help="with --stop: stop only the watchdog")
    ap.add_argument("--stop-at", type=int, default=0,
                    help="once data/ holds this many combat decisions, let every instance finish its current "
                         "run, close it, and exit")
    args = ap.parse_args()
    if args.stop:
        stop(args.keep_games)
        return

    os.makedirs(DATA, exist_ok=True)
    old = read_pids()
    if old["watchdog"] and image_name(old["watchdog"]) == "python.exe":
        sys.exit("a watchdog is already running (pid %d); stop it first with --stop [--keep-games]" % old["watchdog"])
    games, started = {}, {}
    for k in range(1, args.instances + 1):
        pid = old["games"].get(k)
        if pid and image_name(pid) == "java.exe":
            games[k], started[k] = Game(pid), time.time()
            log("adopted running instance %d (pid %d)" % (k, pid))
            continue
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                        os.path.join(HERE, "launch_instances.ps1"), "-First", str(k), "-Count", str(k), "-NoLaunch"],
                       check=True)
        with open(os.path.join(instance_dir(k), "agent_args.txt"), "w", encoding="utf-8") as f:
            f.write("# written by scripts/collect.py\n" + args.agent_args + "\n")
        games[k], started[k] = launch(k), time.time()
        log("started instance %d (pid %d) with: %s" % (k, games[k].pid, args.agent_args))
        time.sleep(5)
    for k, pid in old["games"].items():
        if k not in games and image_name(pid) == "java.exe":
            log("note: instance %d (pid %d) is still running but outside --instances; it is not watched" % (k, pid))
    tail = Tail()
    total = sum(1 for _, line in tail.new_lines() if b'"combat_decision"' in line)
    if args.stop_at:
        log("will stop at %d combat decisions (now %d); each instance finishes its current run first"
            % (args.stop_at, total))
    draining, done = False, set()

    def finish(k, why, trim):
        subprocess.run(["taskkill", "/PID", str(games[k].pid), "/T", "/F"], capture_output=True)
        done.add(k)
        log("instance %d stopped (%s); %d of %d stopped" % (k, why, len(done), len(games)))
        if trim:
            time.sleep(1)
            trim_unfinished_run(k)

    next_check = 0
    next_report = time.time() + args.report_minutes * 60
    restarts = {k: 0 for k in games}
    while True:
        time.sleep(2)  # short tick so a drained instance is closed before its next run writes anything
        now = time.time()
        for k, line in tail.new_lines():
            if b'"combat_decision"' in line:
                total += 1
                if args.stop_at and not draining and total >= args.stop_at:
                    draining = True
                    log("reached %d combat decisions; waiting for each instance to finish its run" % total)
            elif draining and k in games and k not in done and is_run_end(line):
                finish(k, "run finished", trim=True)
        if now >= next_check:
            next_check = now + 30
            for k, g in games.items():
                if k in done:
                    continue
                dead = not g.alive()
                stale = now - last_write(k, started[k]) > args.stale_minutes * 60
                if (dead or stale) and draining:
                    finish(k, "exited" if dead else "stale", trim=False)
                elif dead or stale:
                    restarts[k] += 1
                    log("restarting instance %d (%s, restart #%d)" % (k, "exited" if dead else "stale", restarts[k]))
                    subprocess.run(["taskkill", "/PID", str(g.pid), "/T", "/F"], capture_output=True)
                    time.sleep(3)
                    games[k], started[k] = launch(k), time.time()
            with open(PIDS, "w") as f:
                json.dump({"watchdog": os.getpid(), "games": {k: g.pid for k, g in games.items() if k not in done}}, f)
        if draining and len(done) == len(games):
            log("all instances stopped; total %d combat decisions; final " % total + json.dumps(summary()))
            os.remove(PIDS)
            return
        if now >= next_report:
            log("progress total %d " % total + json.dumps(summary()) + " restarts " + json.dumps(restarts))
            next_report = now + args.report_minutes * 60


if __name__ == "__main__":
    if sys.platform != "win32":
        sys.exit("collect.py drives the Windows game install")
    main()
