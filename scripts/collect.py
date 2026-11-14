"""Unattended data collection: run N game instances and keep them alive.

  python scripts/collect.py --instances 2 --agent-args "--runs 1000 --fight-bank --tag collect"
  python scripts/collect.py --stop          # close the games this watchdog started

For each instance (steamapps/common/SlayTheSpire_iN, set up by launch_instances.ps1) it
writes agent_args.txt, starts the game, and restarts the game when its agent has written
nothing to data/ for --stale-minutes or the game process is gone (bottled_ai crashes stop
the agent; the game then idles). Every --report-minutes it appends a summary line
(runs finished, fights, combat decisions per instance) to data/collect.log.
"""
import argparse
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
GAME = r"C:\SteamLibrary\steamapps\common\SlayTheSpire"
MTS = r"C:\SteamLibrary\steamapps\workshop\content\646570\1605060445\ModTheSpire.jar"
MODS = "basemod,CommunicationMod,rlhooks"


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def instance_dir(k):
    return GAME + "_i%d" % k


def launch(k):
    d = instance_dir(k)
    return subprocess.Popen(
        [os.path.join(GAME, "jre", "bin", "java.exe"), "-Xmx1G", "-Dfile.encoding=UTF-8", "-jar", MTS,
         "--skip-launcher", "--skip-intro", "--mods", MODS],
        cwd=d, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)


def last_write(k, since):
    files = glob.glob(os.path.join(DATA, "macro_*_SlayTheSpire_i%d.jsonl" % k))
    times = [os.path.getmtime(f) for f in files if os.path.getmtime(f) >= since - 1]
    return max(times) if times else since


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
    return out


def stop():
    if not os.path.isfile(PIDS):
        print("no running collection recorded")
        return
    with open(PIDS) as f:
        pids = json.load(f)
    for k, pid in pids.items():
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
    args = ap.parse_args()
    if args.stop:
        stop()
        return

    os.makedirs(DATA, exist_ok=True)
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                    os.path.join(HERE, "launch_instances.ps1"), "-Count", str(args.instances), "-NoLaunch"],
                   check=True)
    procs, started = {}, {}
    for k in range(1, args.instances + 1):
        with open(os.path.join(instance_dir(k), "agent_args.txt"), "w", encoding="utf-8") as f:
            f.write("# written by scripts/collect.py\n" + args.agent_args + "\n")
        procs[k], started[k] = launch(k), time.time()
        log("started instance %d (pid %d) with: %s" % (k, procs[k].pid, args.agent_args))
        time.sleep(5)
    next_report = time.time() + args.report_minutes * 60
    restarts = {k: 0 for k in procs}
    while True:
        with open(PIDS, "w") as f:
            json.dump({k: p.pid for k, p in procs.items()}, f)
        time.sleep(30)
        now = time.time()
        for k, p in procs.items():
            dead = p.poll() is not None
            stale = now - last_write(k, started[k]) > args.stale_minutes * 60
            if dead or stale:
                restarts[k] += 1
                log("restarting instance %d (%s, restart #%d)" % (k, "exited" if dead else "stale", restarts[k]))
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
                time.sleep(3)
                procs[k], started[k] = launch(k), time.time()
        if now >= next_report:
            log("progress " + json.dumps(summary()) + " restarts " + json.dumps(restarts))
            next_report = now + args.report_minutes * 60


if __name__ == "__main__":
    if sys.platform != "win32":
        sys.exit("collect.py drives the Windows game install")
    main()
