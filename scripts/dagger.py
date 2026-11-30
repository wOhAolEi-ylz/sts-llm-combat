"""DAgger for the combat policy: the student plays training fights, the teacher labels every state it reaches.

  python scripts/dagger.py --run dagger14b --model Qwen/Qwen3-14B --start runs/sft14b \
      --remote root@HOST --ssh-port PORT --instances 8 --fights 700 --rounds 1

Imitation learning only ever shows the student the states the teacher visits; once the student
deviates, it is in states it never saw labelled, and its errors compound. DAgger labels the
student's own states with the teacher's choice and trains on them. Each round d, starting from
the --start adapter (normally the SFT one):
  1. sample --fights banked fights from training runs only (grpo_loop.py's pool, never the
     validation runs the held-out set comes from), a --hard-frac share of them elite or boss;
  2. serve the current adapter (vLLM on the server, reached through an ssh tunnel) and play every
     fight once, greedily, with teacher labels on (run_eval.play, mode "dagger": the logs go to
     data/dagger/logs, apart from the held-out results);
  3. build data/dagger/<run>-d<d>/ on this laptop: every state the student reached in rounds
     0..d, labelled with the teacher's action (build_sft.py --label teacher), plus --old-ratio times
     as many examples drawn from the original SFT train set (data/sft_combat/train.jsonl), so the
     teacher's own states stay in the mix; val.jsonl is the original SFT val set, unchanged, so val
     loss and agreement stay comparable with the SFT run;
  4. upload it; on the server tokenize it and fine-tune the current adapter on it (cloud/
     train_lora_bg.sh, in the background, polled), then fetch the adapter as runs/dagger/<run>/d<d+1>.
     The default --train-args keep the last adapter: the val set holds teacher states only, so its
     loss is not the measure DAgger improves;
  5. evaluate the new adapter on the held-out fights (name <run>-d<d+1> in data/eval/logs,
     summarised by agent/eval_report.py; also written to runs/dagger/<run>/eval_<name>.json).
     Meanwhile scripts/record_runs.py plays full runs with the same served adapter on
     --record-instances and keeps --record-wins winning runs on video (data/record/videos/
     <run>-d<d+1>_win*.mp4); the server is stopped once both are done.
Progress is kept in runs/dagger/<run>/loop.json; run the same command again to continue.
Remote only (a 14B model does not fit on the laptop); the server needs cloud/setup.sh, as for
grpo_loop.py --remote, and the same non-interactive ssh.
"""
import argparse
import glob
import json
import os
import random
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
AGENT = os.path.join(REPO, "agent")
DATA = os.path.join(REPO, "data")
sys.path.insert(0, HERE)
sys.path.insert(0, AGENT)
import grpo_loop as gl  # noqa: E402
from grpo_loop import say  # noqa: E402
from run_eval import play  # noqa: E402

SFT_DIR = os.path.join(DATA, "sft_combat")
TRAIN_ARGS = "--lr 1e-4 --epochs 1 --batch-size 16 --grad-accum 1 --eval-examples 2000 --keep last"


class Remote(gl.RemoteBackend):
    def train_sft(self, data_dir, adapter, out, extra, max_len=None):
        """Upload data_dir/{train,val}.jsonl, then tokenize and fine-tune `adapter` (None: a fresh
        LoRA on the base model) on them on the server into `out` (all paths relative to the repo),
        wait, fetch `out`, return its eval.json. max_len: tokenize_sft.py --max-len (default 1024)."""
        q = shlex.quote
        status = self.train_status(out)
        if status == "running":
            say("the SFT job for %s is already running on the server; waiting for it" % out)
        elif status != "exit 0":
            if status != "none":
                say("removing the unfinished SFT job in %s on the server (%s)" % (out, status))
                self.ssh("rm -rf %s" % q(out))
            self.ssh("mkdir -p %s" % q(data_dir))
            t0 = time.time()
            self.scp("-C", data_dir + "/train.jsonl", data_dir + "/val.jsonl", self.at(data_dir + "/"))
            say("uploaded %s (%.0f s)" % (data_dir, time.time() - t0))
            self.ssh("%sbash cloud/train_lora_bg.sh %s %s %s%s"
                     % ("MAX_LEN=%d " % max_len if max_len else "", q(out), q(data_dir),
                        "--adapter %s " % q(adapter) if adapter else "", " ".join(map(q, extra))))
        t0 = last = time.time()
        while status != "exit 0":
            time.sleep(self.POLL_S)
            status = self.train_status(out)
            if status not in ("running", "exit 0"):
                _, tail = self.ssh("tail -n 40 %s/stdout.txt" % q(out), check=False)
                raise RuntimeError("the SFT job on the server ended with %r:\n%s" % (status, tail))
            if time.time() - last >= 600:
                _, line = self.ssh("tail -n 1 %s/stdout.txt" % q(out), check=False)
                say("  training on the server for %.0f min: %s"
                    % ((time.time() - t0) / 60, (line.splitlines() or [""])[-1][-200:]))
                last = time.time()
        os.makedirs(os.path.join(REPO, os.path.dirname(out)), exist_ok=True)
        self.scp("-r", self.at(out), os.path.dirname(out))
        say("fetched %s" % out)
        with open(os.path.join(REPO, out, "eval.json")) as f:
            return json.load(f)


def student_logs(run, upto):
    return sorted(f for d in range(upto + 1) for f in glob.glob(os.path.join(
        DATA, "dagger", "logs", "macro_*_eval_%s-d%d_SlayTheSpire_i*.jsonl" % (run, d))))


def agreement(paths):
    """(teacher-labelled student decisions, share where the student picked the teacher's action)."""
    n = agree = 0
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if '"combat_decision"' not in line:
                    continue
                r = json.loads(line)
                if r.get("type") == "combat_decision" and r.get("teacher_choice") is not None:
                    n += 1
                    agree += r["choice"] == r["teacher_choice"]
    return n, round(agree / max(1, n), 4)


def build_dataset(run, d, old_ratio, seed, log_path):
    """data/dagger/<run>-d<d>/: the student's labelled states of rounds 0..d plus old SFT examples."""
    rel = "data/dagger/%s-d%d" % (run, d)
    out = os.path.join(REPO, rel)
    logs = student_logs(run, d)
    if not logs:
        raise RuntimeError("no DAgger logs for %s rounds 0..%d in data/dagger/logs" % (run, d))
    student_dir = os.path.join(out, "student")
    gl.run([sys.executable, os.path.join(AGENT, "build_sft.py"), "--task", "combat", "--label", "teacher",
            "--val-frac", "0", "--out", student_dir, "--inputs", *logs], log_path)
    with open(os.path.join(student_dir, "train.jsonl"), encoding="utf-8") as f:
        new = f.readlines()
    with open(os.path.join(SFT_DIR, "train.jsonl"), encoding="utf-8") as f:
        old = f.readlines()
    rng = random.Random(seed * 1000 + d)
    pick = rng.sample(old, min(len(old), int(round(len(new) * old_ratio))))
    rows = new + pick
    rng.shuffle(rows)
    with open(os.path.join(out, "train.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(rows)
    with open(os.path.join(SFT_DIR, "val.jsonl"), encoding="utf-8") as src, \
            open(os.path.join(out, "val.jsonl"), "w", encoding="utf-8") as dst:
        dst.writelines(src)
    n, agree = agreement(logs)
    stats = {"student_examples": len(new), "old_examples": len(pick), "train_examples": len(rows),
             "student_logs": len(logs), "student_teacher_agreement": agree, "labelled_decisions": n}
    with open(os.path.join(out, "dagger_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    say("data set %s: %d student states (teacher agreement %.1f%%) + %d original SFT examples"
        % (rel, len(new), 100 * agree, len(pick)))
    return rel, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="name of this DAgger run (folders, log names)")
    ap.add_argument("--model", default="Qwen/Qwen3-14B")
    ap.add_argument("--start", required=True, help="adapter the student starts from, normally the SFT one")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--fights", type=int, default=700, help="training fights the student plays per round")
    ap.add_argument("--hard-frac", type=float, default=0.5, help="share of elite/boss fights per round")
    ap.add_argument("--old-ratio", type=float, default=1.0,
                    help="original SFT examples added per student example")
    ap.add_argument("--train-args", default=TRAIN_ARGS, help="train_lora.py options (--adapter, --out, --model are set here)")
    ap.add_argument("--instances", type=int, default=8)
    ap.add_argument("--first-instance", type=int, default=1, help="use SlayTheSpire_iK from this K up")
    ap.add_argument("--port", type=int, default=8000, help="port of the tunnel to vLLM on this laptop")
    ap.add_argument("--eval-fights", default=os.path.join(DATA, "eval", "fights.jsonl"))
    ap.add_argument("--no-eval", action="store_true", help="skip the held-out evaluation after each round")
    ap.add_argument("--record-wins", type=int, default=1, help="winning full runs to record during the eval (0: none)")
    ap.add_argument("--record-instances", type=int, nargs="+", default=[9, 10, 11])
    ap.add_argument("--record-max-hours", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--remote", metavar="USER@HOST", required=True, help="GPU server for vLLM and training")
    ap.add_argument("--ssh-port", type=int, default=22)
    ap.add_argument("--remote-dir", default="sts-rl", help="repo copy on the server, relative to the login's home")
    args = ap.parse_args()
    args.no_fetch_adapters = False

    run_dir = "runs/dagger/%s" % args.run
    out_dir = os.path.join(REPO, run_dir)
    os.makedirs(out_dir, exist_ok=True)
    state_path = os.path.join(out_dir, "loop.json")
    start = args.start.replace("\\", "/").rstrip("/")
    state = {"round": 0, "adapter": start, "start": start, "remote": args.remote, "history": []}
    if os.path.isfile(state_path):
        with open(state_path) as f:
            state = json.load(f)
        if state.get("remote") != args.remote:
            sys.exit("%s was run on %s; continue it there" % (args.run, state.get("remote")))
        say("continuing %s at round %d from %s" % (args.run, state["round"], state["adapter"]))
    log_path = os.path.join(out_dir, "loop.log")

    def save_state():
        with open(state_path, "w") as f:
            json.dump(state, f, indent=2)

    backend = Remote(args, log_path)
    url = "http://127.0.0.1:%d/v1" % args.port
    llm = "--combat-policy llm --llm-model policy --llm-url %s --no-think --temperature 0" % url
    with open(args.eval_fights, encoding="utf-8") as f:
        eval_set = [json.loads(line) for line in f if line.strip()]
    pool = gl.train_fights()
    say("%d banked training fights available" % len(pool))
    backend.check(state["adapter"], args.run, dirs=("data/dagger", run_dir))

    def pending_eval():
        """Evaluate the newest adapter on the held-out fights unless that was done (or is not wanted)."""
        h = state["history"]
        want_video = args.record_wins > 0 and not h[-1].get("recorded") if h else False
        if args.no_eval or not h or (h[-1].get("eval") and not want_video):
            return
        ev_name = "%s-d%d" % (args.run, h[-1]["round"])
        backend.serve(h[-1]["adapter"])
        rec = None
        try:
            if want_video:
                rec = gl.start_recording(ev_name, llm + " --no-teacher-labels", args.record_instances,
                                         args.record_wins, args.record_max_hours)
            play(ev_name, eval_set, llm, args.instances, "eval", resume=True, first=args.first_instance)
            gl.finish_recording(rec, args.record_max_hours)
            if want_video:
                h[-1]["recorded"] = True
        finally:
            gl.stop_recording(rec)
            backend.stop()
        gl.run([sys.executable, os.path.join(AGENT, "eval_report.py"), "--names", ev_name,
                "--fights", args.eval_fights, "--json", os.path.join(out_dir, "eval_%s.json" % ev_name)], log_path)
        h[-1]["eval"] = ev_name
        save_state()

    try:
        while state["round"] < args.rounds:
            pending_eval()
            d = state["round"]
            name = "%s-d%d" % (args.run, d)
            nxt = "%s/d%d" % (run_dir, d + 1)
            if backend.train_status(nxt) in ("running", "exit 0"):
                say("round %d: the SFT job for %s was already started; skipping the collection" % (d, nxt))
                rel = "data/dagger/%s-d%d" % (args.run, d)
                with open(os.path.join(REPO, rel, "dagger_stats.json")) as f:
                    stats = json.load(f)
            else:
                fights = gl.sample_round(pool, args.fights, args.hard_frac, 7919 + args.seed * 1000 + d)
                with open(os.path.join(out_dir, "fights_d%d.jsonl" % d), "w", encoding="utf-8") as f:
                    f.writelines(json.dumps(e) + "\n" for e in fights)
                say("round %d: the student (%s) plays %d training fights" % (d, state["adapter"], len(fights)))
                backend.serve(state["adapter"])
                try:
                    play(name, fights, llm, args.instances, "dagger", resume=True, first=args.first_instance)
                finally:
                    backend.stop()
                rel, stats = build_dataset(args.run, d, args.old_ratio, args.seed, log_path)
            ev = backend.train_sft(rel, state["adapter"], nxt, args.train_args.split())
            say("round %d: SFT on %d examples -> %s; full val loss %s, teacher agreement %s"
                % (d, stats["train_examples"], nxt, ev.get("loss"), ev.get("acc")))
            state["history"].append({"round": d + 1, "adapter": nxt, "data": rel, "data_stats": stats,
                                     "val": {k: ev.get(k) for k in ("loss", "acc", "n", "kept_step")}})
            state["round"], state["adapter"] = d + 1, nxt
            save_state()
        pending_eval()
    finally:
        backend.close()
    say("done: %d rounds, final adapter %s" % (state["round"], state["adapter"]))


if __name__ == "__main__":
    if sys.platform != "win32":
        sys.exit("dagger.py drives the Windows game install")
    main()
