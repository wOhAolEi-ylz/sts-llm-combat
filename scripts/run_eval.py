"""Play a list of banked fights with N game instances: held-out evaluation, or GRPO groups.

  python scripts/run_eval.py --name teacher  --agent-args "--combat-policy teacher"
  python scripts/run_eval.py --name random   --agent-args "--combat-policy random --policy-seed 0"
  python scripts/run_eval.py --name end_turn --agent-args "--combat-policy end_turn"
  python scripts/run_eval.py --name sft4b --instances 2 \
      --agent-args "--combat-policy llm --llm-model sts-lora --no-think --temperature 0"

Evaluation (default) plays every fight of data/eval/fights.jsonl (agent/make_eval_set.py) once
and logs to data/eval/logs/macro_*_eval_<name>_SlayTheSpire_iK.jsonl; agent/eval_report.py then
prints the summary. scripts/grpo_loop.py calls play() with mode "train": each fight is played
--attempts times in a row (one GRPO group) and the logs go to data/grpo/logs.

The fight list is split round-robin into one shard per instance. Each instance gets an
agent_args.txt with --eval-fights/--train-fights <its shard> --tag <name>, is launched and plays
its fights. An instance that exits or writes nothing for --stale-minutes is restarted with only
its unfinished fights (at most --max-restarts times); in train mode a fight whose group was cut
short is played again under the id <fight_id>~r<n>, so no group mixes two launches. When every
shard is done the games are closed.

Steam must be running, and no collection watchdog (scripts/collect.py) may use the instances.
A name that already has logs is refused unless --resume (finish its missing fights) is given.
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
sys.path.insert(0, HERE)
from collect import image_name, instance_dir, launch, read_pids  # noqa: E402

DATA = os.path.join(REPO, "data")
MODES = {"eval": ("--eval-fights", os.path.join(DATA, "eval")),
         "train": ("--train-fights", os.path.join(DATA, "grpo")),
         # DAgger collection (scripts/dagger.py): training fights played once like an evaluation,
         # logged apart from the held-out results
         "dagger": ("--eval-fights", os.path.join(DATA, "dagger")),
         # branch tasks (scripts/branch_grpo.py): one task = all candidate actions at one decision
         "branch": ("--branch-tasks", os.path.join(DATA, "branch"))}
LOG_KIND = {"--eval-fights": "eval", "--train-fights": "train", "--branch-tasks": "branch"}   # run_agent.py's names


def base_id(fight_id):
    return fight_id.split("~")[0]


class Logs:
    def __init__(self, mode, name):
        self.mode, self.name = mode, name
        self.dir = os.path.join(MODES[mode][1], "logs")
        self.kind = LOG_KIND[MODES[mode][0]]

    def files(self, k="*"):
        return glob.glob(os.path.join(self.dir, "macro_*_%s_%s_SlayTheSpire_i%s.jsonl" % (self.kind, self.name, k)))

    def results(self, k):
        """({fight id as played: attempts finished}, last write time) over instance k's logs."""
        done, last = {}, 0.0
        for path in self.files(k):
            last = max(last, os.path.getmtime(path))
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if '"eval_result"' in line:
                        fid = json.loads(line)["eval_fight"]
                        done[fid] = done.get(fid, 0) + 1
        return done, last


def steam_running():
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq steam.exe", "/NH"], capture_output=True, text=True).stdout
    return "steam.exe" in out.lower()


def kill(game):
    subprocess.run(["taskkill", "/PID", str(game.pid), "/T", "/F"], capture_output=True)


def play(name, fights, agent_args, instances=4, mode="eval", attempts=1, stale_minutes=6.0, max_restarts=3,
         resume=False, quiet=False, first=1):
    """Play `fights` (dicts from make_eval_set.py) on `instances` games; returns {fight_id: attempts done}."""
    say = (lambda *a: None) if quiet else (lambda msg: print("%s %s" % (time.strftime("%H:%M:%S"), msg), flush=True))
    if not steam_running():
        raise SystemExit("Steam is not running; ModTheSpire needs it to load the Workshop mods")
    w = read_pids().get("watchdog")
    if w and image_name(w) == "python.exe":
        raise SystemExit("a collection watchdog is running (pid %d); stop it with scripts/collect.py --stop" % w)
    logs = Logs(mode, name)
    if logs.files() and not resume:
        raise SystemExit("logs for %s %r already exist in %s; pick another name or resume" % (mode, name, logs.dir))
    flag, root = MODES[mode]
    os.makedirs(os.path.join(root, "shards"), exist_ok=True)
    os.makedirs(logs.dir, exist_ok=True)
    # instance numbers first..first+instances-1 (SlayTheSpire_iK), so two jobs can run side by side
    shards = {first + i: fights[i::instances] for i in range(instances)}
    need = 1 if mode == "eval" else attempts

    def finished_ids(k):
        done, _ = logs.results(k)
        full = {base_id(f) for f, n in done.items() if n >= need}
        return full, done

    def start(k, restart_no):
        full, done = finished_ids(k)
        todo = []
        for e in shards[k]:
            if e["fight_id"] in full:
                continue
            e = dict(e)
            if mode == "train" and any(base_id(f) == e["fight_id"] for f in done):
                e["fight_id"] = "%s~r%d" % (e["fight_id"], restart_no)   # cut-short group: replay under a new id
            todo.append(e)
        shard = os.path.join(root, "shards", "%s_i%d.jsonl" % (name, k))
        with open(shard, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in todo)
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                        os.path.join(HERE, "launch_instances.ps1"), "-First", str(k), "-Count", str(k), "-NoLaunch"],
                       check=True, capture_output=True)
        extra = " --attempts %d" % attempts if mode == "train" else ""
        if mode == "dagger":
            extra += " --out-dir %s" % logs.dir.replace("\\", "/")
        with open(os.path.join(instance_dir(k), "agent_args.txt"), "w", encoding="utf-8") as f:
            f.write("# written by scripts/run_eval.py\n%s %s --tag %s%s %s\n"
                    % (flag, shard.replace("\\", "/"), name, extra, agent_args))
        g = launch(k)
        say("instance %d (pid %d): %d fights to play" % (k, g.pid, len(todo)))
        return g, time.time()

    games, started, restarts, finished = {}, {}, {k: 0 for k in shards}, set()
    for k in shards:
        if not shards[k] or len(finished_ids(k)[0]) >= len(shards[k]):
            finished.add(k)
            continue
        games[k], started[k] = start(k, 0)
        time.sleep(5)

    t0, next_report = time.time(), 0
    try:
        while len(finished) < len(shards):
            time.sleep(10)
            now = time.time()
            for k, g in list(games.items()):
                if k in finished:
                    continue
                full, _ = finished_ids(k)
                _, last = logs.results(k)
                if len(full) >= len(shards[k]):
                    kill(g)
                    finished.add(k)
                    say("instance %d done (%d fights)" % (k, len(full)))
                    continue
                dead = not g.alive()
                stale = now - max(last, started[k]) > stale_minutes * 60
                if dead or stale:
                    kill(g)
                    if restarts[k] >= max_restarts:
                        finished.add(k)
                        say("instance %d given up after %d restarts; %d of %d fights done"
                            % (k, restarts[k], len(full), len(shards[k])))
                        continue
                    restarts[k] += 1
                    say("instance %d %s; restart #%d" % (k, "exited" if dead else "stalled", restarts[k]))
                    time.sleep(3)
                    games[k], started[k] = start(k, restarts[k])
            if now >= next_report:
                next_report = now + 60
                n = sum(len(finished_ids(k)[0]) for k in shards)
                say("%d/%d fights, %.1f min" % (n, len(fights), (now - t0) / 60))
    finally:
        for g in games.values():
            if g.alive():
                kill(g)
    out = {}
    for k in shards:
        for f, n in logs.results(k)[0].items():
            out[f] = out.get(f, 0) + n
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="label for this policy's results (goes into file names)")
    ap.add_argument("--agent-args", required=True, help="policy arguments for run_agent.py")
    ap.add_argument("--fights", default=os.path.join(DATA, "eval", "fights.jsonl"))
    ap.add_argument("--instances", type=int, default=4)
    ap.add_argument("--first-instance", type=int, default=1, help="use SlayTheSpire_iK from this K up")
    ap.add_argument("--stale-minutes", type=float, default=6)
    ap.add_argument("--max-restarts", type=int, default=3)
    ap.add_argument("--resume", action="store_true", help="keep this name's existing logs and play only missing fights")
    args = ap.parse_args()
    with open(args.fights, encoding="utf-8") as f:
        fights = [json.loads(line) for line in f if line.strip()]
    play(args.name, fights, args.agent_args, args.instances, "eval", 1, args.stale_minutes, args.max_restarts,
         args.resume, first=args.first_instance)
    subprocess.run([sys.executable, os.path.join(REPO, "agent", "eval_report.py"), "--names", args.name])


if __name__ == "__main__":
    if sys.platform != "win32":
        sys.exit("run_eval.py drives the Windows game install")
    main()
