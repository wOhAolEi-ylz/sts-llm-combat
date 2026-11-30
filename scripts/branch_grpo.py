"""Single-decision GRPO ("branch GRPO"): one group = every candidate action at one decision.

  # 1. collection on this laptop, no GPU: branch points in the student's DAgger logs
  python scripts/branch_grpo.py --run branch14b --inputs "data/dagger/logs/macro_*_eval_dagger14b-d0_*" \
      --tasks 500 --instances 8 --collect-only
  # 2. with the GPU server up: one GRPO update of the adapter on those groups, then the held-out eval
  python scripts/branch_grpo.py --run branch14b --inputs "data/dagger/logs/macro_*_eval_dagger14b-d0_*" \
      --adapter runs/dagger/dagger14b/d1 --ref runs/sft14b --remote root@HOST --ssh-port PORT

Fight-level GRPO gives one reward to the ~30 decisions of a fight, so the policy cannot tell
which decision made the difference. Here the reward difference inside a group comes from a
single decision:
  1. agent/make_branch_tasks.py picks --tasks decisions in recorded fights (training runs only;
     decisions where the recorded policy and the teacher disagreed first) and up to
     --max-candidates legal actions at each;
  2. the game instances play the tasks (run_eval.play, mode "branch"; run_agent.py
     --branch-tasks): per candidate, reload the fight's room-entry save, replay the recorded
     actions to the decision, play the candidate, let the teacher finish the fight. No model is
     needed, so this runs without the GPU server;
  3. agent/build_branch_rows.py: advantage (r - mean) / max(std, --min-std) inside each task's
     group -> data/branch/<run>-r<r>.jsonl (build_groups.py's row format);
  4. agent/train_grpo.py on the server (cloud/train_grpo.sh): --adapter -> runs/branch/<run>/r<r+1>,
     KL to --ref, fetched here;
  5. the held-out evaluation of the new adapter (name <run>-r<r+1>, data/eval/logs), while
     scripts/record_runs.py records --record-wins winning full runs of it on --record-instances
     (data/record/videos/<run>-r<r+1>_win*.mp4).
Progress is kept in runs/branch/<run>/loop.json; run the same command again to continue.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
AGENT = os.path.join(REPO, "agent")
DATA = os.path.join(REPO, "data")
sys.path.insert(0, HERE)
sys.path.insert(0, AGENT)
import grpo_loop as gl  # noqa: E402
from grpo_loop import say  # noqa: E402
from run_eval import play  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="name of this run (folders, log names)")
    ap.add_argument("--round", type=int, default=0, help="round index (new --inputs for each round)")
    ap.add_argument("--inputs", nargs="+", required=True, help="logs with recorded fights (globs, relative to the repo)")
    ap.add_argument("--tasks", type=int, default=500)
    ap.add_argument("--per-fight", type=int, default=2)
    ap.add_argument("--max-candidates", type=int, default=8)
    ap.add_argument("--min-std", type=float, default=0.05)
    ap.add_argument("--instances", type=int, default=8)
    ap.add_argument("--first-instance", type=int, default=1)
    ap.add_argument("--collect-only", action="store_true", help="stop after the rows are built (no server needed)")
    ap.add_argument("--adapter", help="adapter to update (on the server, relative to its repo copy)")
    ap.add_argument("--ref", help="reference adapter for the KL term (default: --adapter)")
    ap.add_argument("--model", default="Qwen/Qwen3-14B")
    ap.add_argument("--train-args", default="", help="extra arguments for train_grpo.py, e.g. \"--lr 5e-5 --beta 0.04\"")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--record-wins", type=int, default=1, help="winning full runs to record during the eval (0: none)")
    ap.add_argument("--record-instances", type=int, nargs="+", default=[9, 10, 11])
    ap.add_argument("--record-max-hours", type=float, default=2.0)
    ap.add_argument("--eval-fights", default=os.path.join(DATA, "eval", "fights.jsonl"))
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--remote", metavar="USER@HOST")
    ap.add_argument("--ssh-port", type=int, default=22)
    ap.add_argument("--remote-dir", default="sts-rl")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.no_fetch_adapters = False
    if not args.collect_only and not (args.remote and args.adapter):
        sys.exit("training needs --remote and --adapter (or pass --collect-only)")

    run_dir = "runs/branch/%s" % args.run
    out_dir = os.path.join(REPO, run_dir)
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "loop.log")
    state_path = os.path.join(out_dir, "loop.json")
    state = {"rounds": {}}
    if os.path.isfile(state_path):
        with open(state_path) as f:
            state = json.load(f)
    st = state["rounds"].setdefault(str(args.round), {})

    def save_state():
        with open(state_path, "w") as f:
            json.dump(state, f, indent=2)

    r, name = args.round, "%s-r%d" % (args.run, args.round)
    tasks_path = os.path.join(out_dir, "tasks_r%d.jsonl" % r)
    if not os.path.isfile(tasks_path):
        gl.run([sys.executable, os.path.join(AGENT, "make_branch_tasks.py"), "--out", tasks_path,
                "--tasks", str(args.tasks), "--per-fight", str(args.per_fight),
                "--max-candidates", str(args.max_candidates), "--seed", str(args.seed * 1000 + r),
                "--inputs", *[os.path.join(REPO, p) for p in args.inputs]], log_path)
    with open(tasks_path, encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f if line.strip()]
    say("round %d: %d branch tasks, %d candidate plays" % (r, len(tasks), sum(len(t["candidates"]) for t in tasks)))

    rows = "data/branch/%s.jsonl" % name
    if not st.get("rows"):
        play(name, tasks, "", args.instances, "branch", resume=True, first=args.first_instance)
        out = subprocess.run([sys.executable, os.path.join(AGENT, "build_branch_rows.py"), "--out",
                              os.path.join(REPO, rows), "--min-std", str(args.min_std), "--inputs",
                              os.path.join(DATA, "branch", "logs", "macro_*_branch_%s_SlayTheSpire_i*.jsonl" % name)],
                             cwd=AGENT, capture_output=True, text=True)
        if out.returncode:
            raise RuntimeError("build_branch_rows.py failed:\n" + out.stderr[-3000:])
        st["rows"], st["row_stats"] = rows, json.loads(out.stdout)
        save_state()
    say("rows %s: %s" % (rows, json.dumps(st["row_stats"])))
    if args.collect_only:
        return

    backend = gl.RemoteBackend(args, log_path)
    backend.check(args.adapter, args.run, dirs=("data/branch", run_dir))
    try:
        nxt = "%s/r%d" % (run_dir, r + 1)
        if not st.get("train"):
            st["train"] = backend.train(rows, args.adapter, args.ref or args.adapter, nxt,
                                        ["--temperature", "1.0", *args.train_args.split()])
            st["adapter"] = nxt
            save_state()
            say("round %d trained: %s" % (r, json.dumps(st["train"])))
        want_video = args.record_wins > 0 and not st.get("recorded")
        if not args.no_eval and (not st.get("eval") or want_video):
            ev_name = "%s-r%d" % (args.run, r + 1)
            llm = "--combat-policy llm --llm-model policy --llm-url http://127.0.0.1:%d/v1 --no-think --temperature 0" \
                % args.port
            with open(args.eval_fights, encoding="utf-8") as f:
                eval_set = [json.loads(line) for line in f if line.strip()]
            backend.serve(nxt)
            rec = None
            try:
                if want_video:
                    rec = gl.start_recording(ev_name, llm + " --no-teacher-labels", args.record_instances,
                                             args.record_wins, args.record_max_hours)
                play(ev_name, eval_set, llm, args.instances, "eval", resume=True, first=args.first_instance)
                gl.finish_recording(rec, args.record_max_hours)
                if want_video:
                    st["recorded"] = True
            finally:
                gl.stop_recording(rec)
                backend.stop()
            gl.run([sys.executable, os.path.join(AGENT, "eval_report.py"), "--names", ev_name, "--fights",
                    args.eval_fights, "--json", os.path.join(out_dir, "eval_%s.json" % ev_name)], log_path)
            st["eval"] = ev_name
            save_state()
    finally:
        backend.close()
    say("done: round %d, adapter %s" % (r, st.get("adapter")))


if __name__ == "__main__":
    if sys.platform != "win32":
        sys.exit("branch_grpo.py drives the Windows game install")
    main()
