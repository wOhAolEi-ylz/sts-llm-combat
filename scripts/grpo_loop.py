"""Iterated GRPO on banked fights: roll out groups, update the LoRA policy, redeploy, repeat.

  # everything on this laptop (4B fits on the 16 GB GPU); STS_TRAIN_PY is the Python with
  # torch/transformers/peft if that is not the one running this script
  python scripts/grpo_loop.py --run smoke4b --model Qwen/Qwen3-4B --sft runs/lora_smoke \
      --rounds 1 --fights 6 --attempts 4 --instances 2 --eval-fights data/eval/fights_smoke.jsonl

  # the model on a rented GPU server (see cloud/README.md), the game instances on this laptop
  python scripts/grpo_loop.py --run grpo14b --model Qwen/Qwen3-14B --sft runs/sft14b \
      --remote root@HOST --ssh-port PORT --instances 6

Each round r, starting from the SFT adapter:
  1. sample --fights banked fights from training runs only (never the validation runs the
     held-out eval set comes from), a --hard-frac share of them elite or boss fights;
  2. serve the current adapter: agent/serve_lora.py on this GPU, or with --remote vLLM on the
     server (cloud/serve_vllm.sh), reached through an SSH tunnel this script keeps open;
  3. play every fight --attempts times on the game instances, sampling at --temperature
     (run_eval.play, mode "train"): one same-start group per fight;
  4. stop the server, so training has the GPU;
  5. build_groups.py (on this laptop): group-normalised advantages -> data/grpo/<run>-r<r>.jsonl;
  6. train_grpo.py: current adapter -> runs/grpo/<run>/r<r+1>, KL to the SFT adapter. With
     --remote the rows are uploaded, the update runs in the background on the server
     (cloud/train_grpo.sh, polled every 30 s), and the new adapter is copied back here;
  7. every --eval-every rounds, play the held-out set greedily with the new adapter
     (logged under the name <run>-r<r+1> in data/eval/logs, summarised by eval_report.py).
Progress is kept in runs/grpo/<run>/loop.json; run the same command again to continue.

Adapter paths (--sft, loop.json) are relative to the repo: this one for a local run, the repo copy
on the server (--remote-dir) for a remote run, where --sft can also be an absolute server path.
A remote run uploads agent/*.py and cloud/*.sh when it starts; the server must have been set up
with cloud/setup.sh. ssh and scp run non-interactively, so key-based login must work and the
server's host key must already be known (connect once by hand, e.g. with cloud/sync.ps1).
"""
import argparse
import glob
import json
import os
import random
import shlex
import socket
import subprocess
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
AGENT = os.path.join(REPO, "agent")
DATA = os.path.join(REPO, "data")
sys.path.insert(0, HERE)
sys.path.insert(0, AGENT)
from run_eval import play  # noqa: E402
from build_sft import is_val  # noqa: E402

# Python with torch/transformers/peft for local serving and training (not used with --remote)
TRAIN_PY = os.environ.get("STS_TRAIN_PY") or sys.executable
# ssh and scp commands; GRPO_SSH / GRPO_SCP (JSON lists) replace them, for testing without a server
SSH = json.loads(os.environ.get("GRPO_SSH", '["ssh"]'))
SCP = json.loads(os.environ.get("GRPO_SCP", '["scp"]'))


def say(msg):
    print("%s %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def train_fights(val_frac=0.1):
    """Banked teacher fights from training runs (the complement of make_eval_set.py's pool)."""
    out = []
    for path in glob.glob(os.path.join(DATA, "macro_*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if '"fight_end"' not in line:
                    continue
                r = json.loads(line)
                if (r.get("type") != "fight_end" or r.get("attempt") != 0 or not r.get("bank")
                        or r.get("combat_policy") != "teacher" or is_val(r["run_id"], val_frac)):
                    continue
                bank = os.path.basename(r["bank"])
                if os.path.isfile(os.path.join(DATA, "fight_bank", bank)):
                    out.append({"fight_id": r["fight_id"], "bank_file": bank, "act": r["act"], "floor": r["floor"],
                                "room_type": r["room_type"], "monsters": r["monsters"]})
    return sorted(out, key=lambda e: e["fight_id"])


def sample_round(pool, n, hard_frac, seed):
    rng = random.Random(seed)
    hard = [e for e in pool if e["room_type"] != "MonsterRoom"]
    easy = [e for e in pool if e["room_type"] == "MonsterRoom"]
    k = min(len(hard), round(n * hard_frac))
    pick = rng.sample(hard, k) + rng.sample(easy, min(len(easy), n - k))
    rng.shuffle(pick)
    return pick


def start_recording(name, agent_args, instances, wins, max_hours):
    """scripts/record_runs.py in the background: full runs with agent_args on the given instances,
    recorded to video until `wins` wins are kept (data/record/videos/<name>_win*.mp4); its output
    goes to data/record_<name>.log. Returns the process (finish_recording waits for it)."""
    log = open(os.path.join(DATA, "record_%s.log" % name), "a", encoding="utf-8")
    cmd = [sys.executable, "-u", os.path.join(HERE, "record_runs.py"), "--name", name, "--wins", str(wins),
           "--max-hours", str(max_hours), "--agent-args", agent_args, "--instances", *map(str, instances)]
    say("recording full runs of %s on instances %s until %d win(s); log data/record_%s.log"
        % (name, " ".join(map(str, instances)), wins, name))
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=REPO)


def finish_recording(proc, max_hours):
    """Wait for a start_recording process (it stops by itself after its wins or max_hours); kill it
    and its games if it is still running well after that."""
    if proc is None:
        return
    try:
        proc.wait(timeout=max_hours * 3600 + 600)
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        say("stopped the recording (pid %d) after %.1f h" % (proc.pid, max_hours))
        return
    say("recording finished (exit %s)" % proc.returncode)


def stop_recording(proc):
    if proc is not None and proc.poll() is None:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)


def run(cmd, log_path):
    say("running: " + " ".join(os.path.basename(c) if i == 0 else c for i, c in enumerate(cmd)))
    with open(log_path, "a", encoding="utf-8") as log:
        r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=AGENT)
    if r.returncode:
        raise RuntimeError("%s failed (exit %d); see %s" % (os.path.basename(cmd[1]), r.returncode, log_path))


def served_models(port):
    """The model list served on 127.0.0.1:port, or None if nothing answers."""
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/v1/models" % port, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8")).get("data", [])
    except (OSError, ValueError):
        return None


def port_in_use(port):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


class LocalBackend:
    """agent/serve_lora.py and agent/train_grpo.py on this machine's GPU."""

    def __init__(self, args, log_path):
        self.model, self.port, self.log_path = args.model, args.port, log_path
        self.proc = None

    def path(self, p):
        return os.path.join(REPO, p)

    def check(self, sft, run_name):
        if not os.path.isfile(os.path.join(self.path(sft), "adapter_config.json")):
            sys.exit("no LoRA adapter in %s" % self.path(sft))
        if port_in_use(self.port):
            sys.exit("port %d is already in use; stop whatever listens there or pass --port" % self.port)

    def serve(self, adapter):
        log = open(self.log_path, "a", encoding="utf-8")
        self.proc = subprocess.Popen([TRAIN_PY, os.path.join(AGENT, "serve_lora.py"), "--model", self.model,
                                      "--adapter", self.path(adapter), "--name", "policy", "--port", str(self.port)],
                                     stdout=log, stderr=subprocess.STDOUT, cwd=AGENT)
        t0 = time.time()
        while time.time() - t0 < 600:
            if self.proc.poll() is not None:
                raise RuntimeError("serve_lora.py exited; see %s" % self.log_path)
            if served_models(self.port) is not None:
                say("serving %s as 'policy' on port %d (%.0f s)" % (adapter, self.port, time.time() - t0))
                return
            time.sleep(3)
        raise RuntimeError("serve_lora.py did not come up in 10 minutes")

    def has_update(self, out):
        return False   # local updates run in this process; an interrupted one is redone

    def stop(self):
        if self.proc and self.proc.poll() is None:
            subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"], capture_output=True)
            self.proc.wait()
        self.proc = None

    def train(self, rows, adapter, ref, out, extra):
        run([TRAIN_PY, os.path.join(AGENT, "train_grpo.py"), self.path(rows), "--adapter", self.path(adapter),
             "--ref", self.path(ref), "--out", self.path(out), "--model", self.model, *extra], self.log_path)
        with open(os.path.join(self.path(out), "stats.json")) as f:
            return json.load(f)

    def close(self):
        self.stop()


class RemoteBackend:
    """vLLM and agent/train_grpo.py on a GPU server over ssh; the game stays on this laptop.

    vLLM listens on the server's 127.0.0.1:8000. An `ssh -N -L` tunnel makes it 127.0.0.1:--port
    here, and a watchdog thread reopens the tunnel whenever it drops. Long server jobs run in the
    background there, so a dropped connection never kills them."""

    POLL_S = 30
    SMALL_FILES = ("stats.json", "train_log.jsonl", "args.json", "stdout.txt")

    def __init__(self, args, log_path):
        self.host, self.ssh_port, self.dir = args.remote, str(args.ssh_port), args.remote_dir.rstrip("/")
        self.port, self.model, self.log_path = args.port, args.model, log_path
        self.fetch_adapters = not args.no_fetch_adapters
        self.opts = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
                     "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4"]
        self.tunnel, self.closing, self.lock = None, False, threading.Lock()

    def path(self, p):
        return p

    def log(self, text):
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(text.rstrip() + "\n")

    def ssh(self, cmd, check=True, retries=3):
        """Run a shell command in the repo folder on the server -> (exit code, output).
        Connection failures (ssh exit code 255) are retried every 20 s."""
        argv = SSH + ["-p", self.ssh_port] + self.opts + [self.host, "cd %s && %s" % (self.dir, cmd)]
        for i in range(retries):
            r = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", errors="replace",
                               stdin=subprocess.DEVNULL)
            if r.returncode != 255:
                break
            say("ssh to %s failed: %s" % (self.host, r.stderr.strip()[-300:]))
            if i + 1 < retries:
                time.sleep(20)
        out = (r.stderr + r.stdout).strip()   # stdout last: callers read its last line
        self.log("[server] $ %s\n%s" % (cmd, out))
        if check and r.returncode:
            raise RuntimeError("on %s, `%s` failed (exit %d):\n%s" % (self.host, cmd, r.returncode, out[-3000:]))
        return r.returncode, out

    def scp(self, *argv):
        """scp with local paths relative to the repo (no drive letters for scp to misread as hosts)."""
        for i in range(3):
            r = subprocess.run(SCP + ["-q", "-P", self.ssh_port] + self.opts + list(argv), cwd=REPO,
                               capture_output=True, text=True, encoding="utf-8", errors="replace",
                               stdin=subprocess.DEVNULL)
            if r.returncode == 0:
                return
            say("scp failed: %s" % r.stderr.strip()[-300:])
            if i < 2:
                time.sleep(20)
        raise RuntimeError("scp %s failed: %s" % (" ".join(argv), r.stderr.strip()[-2000:]))

    def at(self, p):
        """p (relative to the repo) as an scp location on the server."""
        return "%s:%s/%s" % (self.host, self.dir, p)

    def check(self, sft, run_name, dirs=("data/grpo", "runs/grpo/{run}")):
        code, out = self.ssh("true", check=False, retries=1)
        if code:
            sys.exit("cannot ssh to %s (port %s): %s\nCheck that key-based login works: ssh -p %s %s"
                     % (self.host, self.ssh_port, out, self.ssh_port, self.host))
        if port_in_use(self.port):
            sys.exit("port %d on this laptop is already in use (another tunnel or a local server?); "
                     "close it or pass --port" % self.port)
        self.ssh("mkdir -p agent cloud " + " ".join(shlex.quote(d.format(run=run_name)) for d in dirs))
        code_files = sorted("agent/" + f for f in os.listdir(AGENT) if f.endswith(".py"))
        cloud_files = sorted("cloud/" + f for f in os.listdir(os.path.join(REPO, "cloud"))
                             if f.endswith(".sh") and f != "env.sh")
        self.scp(*code_files, self.at("agent/"))
        self.scp(*cloud_files, self.at("cloud/"))
        say("uploaded %d agent files and %d cloud scripts to %s:%s"
            % (len(code_files), len(cloud_files), self.host, self.dir))
        q = shlex.quote
        _, out = self.ssh(
            'p=""; [ -f cloud/env.sh ] || p="$p cloud/env.sh is missing (run cloud/setup.sh);"; '
            '[ -x .venv-vllm/bin/vllm ] || p="$p no vLLM environment (.venv-vllm);"; '
            '[ -x .venv-train/bin/python ] || p="$p no training environment (.venv-train);"; '
            '[ -f %s/adapter_config.json ] || p="$p no LoRA adapter in %s;"; '
            '[ -f cloud/env.sh ] && . cloud/env.sh; '
            '[ "${MODEL:-}" = %s ] || p="$p the server is set up for model ${MODEL:-?}, not %s;"; '
            'echo "PROBLEMS:$p"' % (q(sft), sft, q(self.model), self.model), check=False)
        problems = out.rsplit("PROBLEMS:", 1)[-1].strip()
        if problems:
            sys.exit("server %s is not ready:%s" % (self.host, problems.replace(";", "\n ")))
        self.open_tunnel()
        threading.Thread(target=self.watch_tunnel, daemon=True).start()

    def open_tunnel(self):
        with self.lock:
            if self.closing:
                return
            log = open(self.log_path, "a", encoding="utf-8")
            self.tunnel = subprocess.Popen(
                SSH + ["-N", "-p", self.ssh_port] + self.opts
                + ["-o", "ExitOnForwardFailure=yes", "-L", "%d:127.0.0.1:8000" % self.port, self.host],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        say("ssh tunnel: 127.0.0.1:%d here -> 127.0.0.1:8000 on %s" % (self.port, self.host))

    def watch_tunnel(self):
        while not self.closing:
            time.sleep(5)
            if self.tunnel.poll() is not None and not self.closing:
                say("ssh tunnel closed (exit %s); reopening" % self.tunnel.returncode)
                time.sleep(5)
                self.open_tunnel()

    def serve(self, adapter):
        t0 = time.time()
        self.ssh("bash cloud/stop_vllm.sh")
        self.ssh("bash cloud/serve_vllm.sh %s" % shlex.quote(adapter))
        while time.time() - t0 < 900:   # the server is up; wait for the tunnel to reach it
            models = served_models(self.port) or []
            policy = [m for m in models if m.get("id") == "policy"]
            if policy:
                root = (policy[0].get("root") or "").rstrip("/")
                if not root.endswith(adapter.strip("/").lstrip("./")):
                    raise RuntimeError("the server is serving %s as 'policy', not %s" % (root, adapter))
                say("serving %s as 'policy' on %s (%.0f s)" % (adapter, self.host, time.time() - t0))
                return
            time.sleep(3)
        raise RuntimeError("vLLM on %s is not reachable through the tunnel on port %d" % (self.host, self.port))

    def stop(self):
        code, out = self.ssh("bash cloud/stop_vllm.sh", check=False, retries=10)
        if code:
            say("could not stop vLLM on %s: %s" % (self.host, out[-300:]))

    def train_status(self, out):
        q = shlex.quote(out)
        _, s = self.ssh('if [ -f %s/exit_code ]; then echo "exit $(cat %s/exit_code)"; '
                        'elif [ -f %s/pid ] && kill -0 "$(cat %s/pid)" 2>/dev/null; then echo running; '
                        'elif [ -e %s ]; then echo dead; else echo none; fi' % (q, q, q, q, q), retries=10)
        return s.strip().splitlines()[-1]

    def has_update(self, out):
        """Whether the update to out was already started (e.g. before this loop was restarted)."""
        return self.train_status(out) in ("running", "exit 0")

    def train(self, rows, adapter, ref, out, extra):
        q = shlex.quote
        self.scp(rows, self.at(os.path.dirname(rows) + "/"))
        status = self.train_status(out)
        if status == "running":
            say("the update to %s is already running on the server; waiting for it" % out)
        elif status != "exit 0":
            if status != "none":
                say("removing the unfinished update in %s on the server (%s)" % (out, status))
                self.ssh("rm -rf %s" % q(out))
            self.ssh("bash cloud/train_grpo.sh %s %s --adapter %s --ref %s %s"
                     % (q(out), q(rows), q(adapter), q(ref), " ".join(map(q, extra))))
        t0 = last = time.time()
        while status != "exit 0":
            time.sleep(self.POLL_S)
            status = self.train_status(out)
            if status not in ("running", "exit 0"):
                _, tail = self.ssh("tail -n 40 %s/stdout.txt" % q(out), check=False)
                raise RuntimeError("the update on the server ended with %r:\n%s" % (status, tail))
            if time.time() - last >= 300:
                _, line = self.ssh("tail -n 1 %s/stdout.txt" % q(out), check=False)
                say("  training on the server for %.0f min: %s" % ((time.time() - t0) / 60, line[-200:]))
                last = time.time()
        os.makedirs(os.path.join(REPO, out), exist_ok=True)
        if self.fetch_adapters:
            self.scp("-r", self.at(out), os.path.dirname(out))
        else:
            for name in self.SMALL_FILES:
                self.scp(self.at("%s/%s" % (out, name)), out + "/")
        say("fetched %s%s" % (out, "" if self.fetch_adapters else " (stats and logs only)"))
        with open(os.path.join(REPO, out, "stats.json")) as f:
            return json.load(f)

    def close(self):
        with self.lock:
            self.closing = True
            if self.tunnel and self.tunnel.poll() is None:
                self.tunnel.terminate()
                self.tunnel.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="name of this GRPO run (folders, log names)")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--sft", required=True, help="SFT adapter: the starting policy and the KL reference")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--fights", type=int, default=150, help="fights (groups) per round")
    ap.add_argument("--attempts", type=int, default=8, help="group size G")
    ap.add_argument("--hard-frac", type=float, default=0.5, help="share of elite/boss fights per round")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--instances", type=int, default=4)
    ap.add_argument("--first-instance", type=int, default=1, help="use SlayTheSpire_iK from this K up")
    ap.add_argument("--port", type=int, default=8000, help="port of the policy server on this laptop")
    ap.add_argument("--eval-every", type=int, default=1, help="rounds between held-out evaluations (0: never)")
    ap.add_argument("--eval-fights", default=os.path.join(DATA, "eval", "fights.jsonl"))
    ap.add_argument("--train-args", default="", help="extra arguments for train_grpo.py, e.g. \"--lr 1e-5 --beta 0.02\"")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--remote", metavar="USER@HOST", help="serve and train on this GPU server over ssh")
    ap.add_argument("--ssh-port", type=int, default=22)
    ap.add_argument("--remote-dir", default="sts-rl", help="repo copy on the server, relative to the login's home")
    ap.add_argument("--no-fetch-adapters", action="store_true",
                    help="with --remote: copy back only each round's stats and logs, not the adapter weights")
    args = ap.parse_args()
    args.eval_fights = os.path.abspath(args.eval_fights)
    if args.remote:
        sft = args.sft.replace("\\", "/").rstrip("/")
    else:
        sft = os.path.abspath(args.sft)
        if os.path.commonpath([sft, REPO]) == REPO:
            sft = os.path.relpath(sft, REPO).replace("\\", "/")

    run_dir = "runs/grpo/%s" % args.run
    out_dir = os.path.join(REPO, run_dir)
    os.makedirs(out_dir, exist_ok=True)
    state_path = os.path.join(out_dir, "loop.json")
    state = {"round": 0, "adapter": sft, "sft": sft, "remote": args.remote, "history": []}
    if os.path.isfile(state_path):
        with open(state_path) as f:
            state = json.load(f)
        if state.get("remote") != args.remote:
            sys.exit("%s was run %s; continue it the same way" % (
                args.run, "on %s" % state["remote"] if state.get("remote") else "locally"))
        say("continuing %s at round %d from %s" % (args.run, state["round"], state["adapter"]))
    log_path = os.path.join(out_dir, "loop.log")
    backend = (RemoteBackend if args.remote else LocalBackend)(args, log_path)
    url = "http://127.0.0.1:%d/v1" % args.port
    with open(args.eval_fights, encoding="utf-8") as f:
        eval_set = [json.loads(line) for line in f if line.strip()]
    pool = train_fights()
    say("%d banked training fights available" % len(pool))

    def save_state():
        with open(state_path, "w") as f:
            json.dump(state, f, indent=2)

    def evaluate(adapter, name):
        backend.serve(adapter)
        try:
            play(name, eval_set, "--combat-policy llm --llm-model policy --llm-url %s --no-think --temperature 0" % url,
                 args.instances, "eval", resume=True, first=args.first_instance)
        finally:
            backend.stop()
        run([sys.executable, os.path.join(AGENT, "eval_report.py"), "--names", name,
             "--fights", args.eval_fights, "--json", os.path.join(out_dir, "eval_%s.json" % name)], log_path)

    state.setdefault("sft", sft)
    backend.check(state["sft"], args.run)
    try:
        if state["round"] == 0 and args.eval_every and not any(h.get("eval") for h in state["history"]):
            evaluate(state["adapter"], "%s-r0" % args.run)
            state["history"].append({"round": 0, "adapter": state["adapter"], "eval": "%s-r0" % args.run})
            save_state()

        while state["round"] < args.rounds:
            r = state["round"]
            name = "%s-r%d" % (args.run, r)
            fights = sample_round(pool, args.fights, args.hard_frac, args.seed * 1000 + r)
            with open(os.path.join(out_dir, "fights_r%d.jsonl" % r), "w", encoding="utf-8") as f:
                f.writelines(json.dumps(e) + "\n" for e in fights)
            say("round %d: %d fights x %d attempts with %s" % (r, len(fights), args.attempts, state["adapter"]))

            nxt = "%s/r%d" % (run_dir, r + 1)
            if backend.has_update(nxt):   # rollouts done and training started before a restart
                say("round %d: the update to %s was already started; skipping the rollouts" % (r, nxt))
            else:
                backend.serve(state["adapter"])
                try:
                    play(name, fights, "--combat-policy llm --llm-model policy --llm-url %s --no-think "
                         "--temperature %s --no-teacher-labels" % (url, args.temperature), args.instances,
                         "train", args.attempts, resume=True, first=args.first_instance)
                finally:
                    backend.stop()

            rows = "data/grpo/%s.jsonl" % name
            logs = glob.glob(os.path.join(DATA, "grpo", "logs", "macro_*_train_%s_SlayTheSpire_i*.jsonl" % name))
            run([sys.executable, os.path.join(AGENT, "build_groups.py"), "--inputs", *logs,
                 "--out", os.path.join(REPO, rows)], log_path)
            with open(os.path.join(REPO, rows), encoding="utf-8") as f:
                n_rows = sum(1 for line in f if line.strip())
            if n_rows == 0:
                say("round %d: no group had different rewards; the adapter stays %s" % (r, state["adapter"]))
                state["history"].append({"round": r + 1, "adapter": state["adapter"], "rows": rows, "train": None})
                state["round"] = r + 1
                save_state()
                continue
            stats = backend.train(rows, state["adapter"], state["sft"], nxt,
                                  ["--temperature", str(args.temperature), *args.train_args.split()])
            say("round %d trained on %d rows: %s" % (r, n_rows, json.dumps(stats)))
            state["history"].append({"round": r + 1, "adapter": nxt, "rows": rows, "train": stats})
            state["round"], state["adapter"] = r + 1, nxt
            save_state()
            if args.eval_every and (r + 1) % args.eval_every == 0:
                evaluate(nxt, "%s-r%d" % (args.run, r + 1))
                state["history"][-1]["eval"] = "%s-r%d" % (args.run, r + 1)
                save_state()
    finally:
        backend.close()
    say("done: %d rounds, final adapter %s" % (state["round"], state["adapter"]))


if __name__ == "__main__":
    if sys.platform != "win32":
        sys.exit("grpo_loop.py drives the Windows game install")
    main()
