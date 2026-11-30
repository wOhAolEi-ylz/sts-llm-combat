"""Full-run evaluation: every policy plays the same fixed seeds (data/eval/seeds_full50.txt) once.

  # the teacher alone (no model server needed)
  python scripts/full_eval.py --models teacher --instances 1 2 3 4 5 6 7 8
  # LLM policies: their adapters are served together by one vLLM on the GPU server, and they play
  # side by side, the instances split between them
  python scripts/full_eval.py --models sft14b=runs/sft14b grpo14b-r2=runs/grpo/grpo14b/r2 \
      --remote root@HOST --ssh-port PORT --instances 1 2 3 4 5 6 7 8 9
  # an adapter trained on prompts with action effects (agent/build_sft.py --effects) plays with the
  # same prompts; --held-out first plays the held-out fights with it as well
  python scripts/full_eval.py --models sft14b_fx=runs/sft14b_fx --agent-extra sft14b_fx=--prompt-effects \
      --held-out --remote root@HOST --ssh-port PORT --instances 1 2 3 4 5 6 7 8 9 10 11 12

--held-out: before the full runs, each LLM policy in turn plays every held-out fight
(data/eval/fights.jsonl) once on all instances, as scripts/run_eval.py --name NAME (logs in
data/eval/logs, teacher labels on, so agreement is measured; resumes), and agent/eval_report.py
writes data/eval/eval_NAME.json, paired against --held-out-ref.

Each policy NAME plays through scripts/record_runs.py --name full-NAME --seeds-file ..., which logs
to data/record/ and keeps the first winning run on video (--wins; 0 for none). A second call with the
same names resumes: seeds already played are skipped. At the end agent/full_report.py compares the
policies seed by seed against --ref (default full-teacher when it has been played) and writes
data/eval/report_full.json. The combat policy differs, everything else (map, card picks, shops,
events) is bottled_ai's REQUESTED_STRIKE strategy, as in the training runs.
Final metrics of the project: win rate and mean floor here, not the per-fight held-out reward.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DATA = os.path.join(REPO, "data")
sys.path.insert(0, HERE)
import grpo_loop as gl  # noqa: E402
from grpo_loop import say  # noqa: E402

LLM_ARGS = "--combat-policy llm --llm-model %s --llm-url http://127.0.0.1:%d/v1 --no-think --temperature 0"
FULL_RUN_ARGS = " --no-teacher-labels"   # LLM policies in full runs: no teacher search at each decision


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True,
                    help="'teacher', or NAME=ADAPTER (adapter path on the server, relative to its repo copy)")
    ap.add_argument("--seeds-file", default=os.path.join(DATA, "eval", "seeds_full50.txt"))
    ap.add_argument("--instances", type=int, nargs="+", default=list(range(1, 9)))
    ap.add_argument("--wins", type=int, default=1, help="winning runs kept on video per policy (0: no video)")
    ap.add_argument("--ref", help="policy name the report pairs the others against")
    ap.add_argument("--max-hours", type=float, default=8.0)
    ap.add_argument("--model", default="Qwen/Qwen3-14B")
    ap.add_argument("--remote", metavar="USER@HOST", help="GPU server (needed for NAME=ADAPTER models)")
    ap.add_argument("--ssh-port", type=int, default=22)
    ap.add_argument("--remote-dir", default="sts-rl")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--agent-extra", action="append", default=[], metavar="NAME=ARGS",
                    help="more agent arguments for policy NAME, e.g. sft14b_fx=--prompt-effects (repeatable)")
    ap.add_argument("--held-out", action="store_true", help="first play the held-out fights with each LLM policy")
    ap.add_argument("--held-out-ref", default="sft14b", help="eval_report.py --ref for --held-out")
    args = ap.parse_args()
    args.no_fetch_adapters = True

    extra_args = {}
    for e in args.agent_extra:
        name, _, a = e.partition("=")
        extra_args[name] = (extra_args.get(name, "") + " " + a).strip()
    models = []                       # (name, agent args, adapter or None)
    adapters = []
    for m in args.models:
        if m == "teacher":
            models.append(("teacher", "--combat-policy teacher", None))
        elif "=" in m:
            name, adapter = m.split("=", 1)
            served = "policy" if not adapters else "m%d" % len(adapters)
            adapters.append((served, adapter))
            models.append((name, LLM_ARGS % (served, args.port), adapter))
        else:
            sys.exit("--models: %r is neither 'teacher' nor NAME=ADAPTER" % m)
    unknown = set(extra_args) - {name for name, _, _ in models}
    if unknown:
        sys.exit("--agent-extra for unknown policies: %s" % ", ".join(sorted(unknown)))
    models = [(name, (a + " " + extra_args[name]) if name in extra_args else a, ad) for name, a, ad in models]
    if adapters and not args.remote:
        sys.exit("LLM policies need --remote (the GPU server that serves them)")
    if len(args.instances) < len(models):
        sys.exit("need at least one instance per policy")
    first = min(args.instances)
    if args.held_out and sorted(args.instances) != list(range(first, first + len(args.instances))):
        sys.exit("--held-out needs consecutive --instances (scripts/run_eval.py plays on K..K+N-1)")

    # split the instances between the policies, in turn
    share = {name: args.instances[i::len(models)] for i, (name, _, _) in enumerate(models)}
    log_path = os.path.join(DATA, "record", "full_eval.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    backend = None
    if adapters:
        backend = gl.RemoteBackend(args, log_path)
        backend.check(adapters[0][1], "full_eval", dirs=())
        extra = " ".join(shlex.quote("%s=%s" % (s, a)) for s, a in adapters[1:])
        backend.ssh("bash cloud/stop_vllm.sh")
        backend.ssh("bash cloud/serve_vllm.sh %s %s" % (shlex.quote(adapters[0][1]), extra))
        want = {s for s, _ in adapters}
        t0 = time.time()
        while want - {m.get("id") for m in (gl.served_models(args.port) or [])}:
            if time.time() - t0 > 900:
                raise RuntimeError("vLLM is not reachable through the tunnel with models %s" % sorted(want))
            time.sleep(3)
        say("serving %s" % ", ".join("%s as '%s'" % (a, s) for s, a in adapters))
    procs = []
    try:
        if args.held_out:
            from run_eval import play
            fights_path = os.path.join(DATA, "eval", "fights.jsonl")
            with open(fights_path, encoding="utf-8") as f:
                fights = [json.loads(line) for line in f if line.strip()]
            for name, agent_args, adapter in models:
                if not adapter:
                    continue
                say("held-out fights: %d with %s on instances %d-%d"
                    % (len(fights), name, first, first + len(args.instances) - 1))
                play(name, fights, agent_args, len(args.instances), "eval", resume=True, first=first)
                names = list(dict.fromkeys(["teacher", args.held_out_ref, name]))
                subprocess.run([sys.executable, os.path.join(REPO, "agent", "eval_report.py"), "--names", *names,
                                "--ref", args.held_out_ref, "--fights", fights_path,
                                "--json", os.path.join(DATA, "eval", "eval_%s.json" % name)])
        for name, agent_args, adapter in models:
            cmd = [sys.executable, "-u", os.path.join(HERE, "record_runs.py"), "--name", "full-" + name,
                   "--seeds-file", args.seeds_file, "--max-hours", str(args.max_hours),
                   "--agent-args", agent_args + (FULL_RUN_ARGS if adapter else ""),
                   "--instances", *map(str, share[name])]
            cmd += ["--wins", str(args.wins)] if args.wins > 0 else ["--no-video"]
            log = open(os.path.join(DATA, "record_full-%s.log" % name), "a", encoding="utf-8")
            procs.append((name, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=REPO)))
            say("full-%s plays on instances %s (log data/record_full-%s.log)"
                % (name, " ".join(map(str, share[name])), name))
            time.sleep(20)
        for name, p in procs:
            p.wait()
            say("full-%s finished (exit %s)" % (name, p.returncode))
    finally:
        for _, p in procs:
            gl.stop_recording(p)
        if backend:
            backend.stop()
            backend.close()
    names = ["full-" + n for n, _, _ in models]
    played_ref = os.path.join(DATA, "record")
    ref = args.ref or ("full-teacher" if any(
        f.endswith(".jsonl") and "_rec-full-teacher_" in f for f in os.listdir(played_ref)) else names[0])
    if ref not in names:
        names.insert(0, ref)
    subprocess.run([sys.executable, os.path.join(REPO, "agent", "full_report.py"), "--names", *names,
                    "--ref", ref, "--seeds", args.seeds_file,
                    "--json", os.path.join(DATA, "eval", "report_full.json")])


if __name__ == "__main__":
    if sys.platform != "win32":
        sys.exit("full_eval.py drives the Windows game install")
    main()
