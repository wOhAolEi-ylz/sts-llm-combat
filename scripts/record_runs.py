"""Record full runs on video and keep only the wins; or play a fixed list of seeds (full-run evaluation).

  python scripts/record_runs.py --name teacher --instances 9 10 --agent-args "--combat-policy teacher"
  python scripts/record_runs.py --name sft14b --instances 9 10 \
      --agent-args "--combat-policy llm --llm-model policy --no-think --temperature 0 --no-teacher-labels"
  # full-run evaluation: every seed of the list once, on 8 instances; the first win is kept on video
  python scripts/record_runs.py --name full-teacher --seeds-file data/eval/seeds_full50.txt \
      --instances 1 2 3 4 5 6 7 8 --agent-args "--combat-policy teacher"
  python agent/full_report.py --names full-teacher full-sft14b --ref full-teacher

With --seeds-file each instance plays one seed per game launch, taking the next unplayed seed of
the list when its run ends (a shared queue, so long runs don't hold up the rest); a seed whose run
aborts or stalls is retried up to twice. It stops when every seed has a run_end, and resumes: seeds
that already have one in this --name's logs are skipped. --wins then only caps the videos kept
(--no-video records none). Every model gets the same maps, cards and events, so floors and wins
can be compared seed by seed (agent/full_report.py).

Each instance (SlayTheSpire_iK, set up here through launch_instances.ps1 -NoLaunch) plays full
runs: bottled_ai does the map, card picks, shops and events, --agent-args picks the combat
policy. Its game window is captured with PrintWindow (which also works while other windows cover
it) into one video per run. A few seconds after the agent logs a run's run_end the video is
closed: a win is kept as data/record/videos/<name>_win<N>_<time>.mp4, anything else is deleted.
After --wins wins (over all instances) the games are closed. Run logs go to data/record/.
Without --seeds-file it uses instance numbers of its own (default 9) so it can run next to
run_eval.py / grpo_loop.py (i1..i8). Steam must be running.
"""
import argparse
import ctypes
import glob
import json
import os
import subprocess
import sys
import threading
import time

ctypes.windll.shcore.SetProcessDpiAwareness(2)   # window rects in real pixels

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import win32gui  # noqa: E402
import win32process  # noqa: E402
import win32ui  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from collect import instance_dir, launch  # noqa: E402

OUT = os.path.join(REPO, "data", "record")
VIDEOS = os.path.join(OUT, "videos")
PW_CLIENTONLY_FULLCONTENT = 3


def say(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def kill(game):
    subprocess.run(["taskkill", "/PID", str(game.pid), "/T", "/F"], capture_output=True)


def find_window(pid):
    found = []

    def cb(h, _):
        if win32gui.IsWindowVisible(h) and win32gui.GetWindowText(h) == "Modded Slay the Spire" \
                and win32process.GetWindowThreadProcessId(h)[1] == pid:
            found.append(h)
    win32gui.EnumWindows(cb, None)
    return found[0] if found else None


class Grabber:
    """PrintWindow into a reused bitmap; returns BGR frames of the window's client area."""

    def __init__(self, hwnd):
        self.hwnd = hwnd
        _, _, self.w, self.h = win32gui.GetClientRect(hwnd)
        self.wdc = win32gui.GetWindowDC(hwnd)
        self.mfc = win32ui.CreateDCFromHandle(self.wdc)
        self.sdc = self.mfc.CreateCompatibleDC()
        self.bmp = win32ui.CreateBitmap()
        self.bmp.CreateCompatibleBitmap(self.mfc, self.w, self.h)
        self.sdc.SelectObject(self.bmp)

    def grab(self):
        if not ctypes.windll.user32.PrintWindow(self.hwnd, self.sdc.GetSafeHdc(), PW_CLIENTONLY_FULLCONTENT):
            return None
        buf = np.frombuffer(self.bmp.GetBitmapBits(True), np.uint8).reshape(self.h, self.w, 4)
        return np.ascontiguousarray(buf[:, :, :3])

    def close(self):
        try:
            win32gui.DeleteObject(self.bmp.GetHandle())
            self.sdc.DeleteDC()
            self.mfc.DeleteDC()
            win32gui.ReleaseDC(self.hwnd, self.wdc)
        except Exception:
            pass


class Segment:
    """One run's video, written in real time (the last frame is repeated when capture lags)."""

    def __init__(self, path, size, fps):
        self.path, self.fps = path, fps
        # H.264 through Windows Media Foundation; MPEG-4 part 2 if that is unavailable
        self.writer = cv2.VideoWriter(path, cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"avc1"), fps, size)
        if not self.writer.isOpened():
            self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        self.t0, self.frames = time.time(), 0

    def add(self, frame):
        due = int((time.time() - self.t0) * self.fps) + 1
        while self.frames < due:
            self.writer.write(frame)
            self.frames += 1

    def close(self, keep_as=None):
        self.writer.release()
        if keep_as:
            os.replace(self.path, keep_as)
        else:
            try:
                os.remove(self.path)
            except OSError:
                pass


class Instance(threading.Thread):
    def __init__(self, k, args, rec):
        super().__init__(daemon=True)
        self.k, self.args, self.rec = k, args, rec
        self.lock = threading.Lock()
        self.end_at = None          # (time, victory, floor): close the current video at this time
        self.restart = threading.Event()
        self.stop = threading.Event()
        self.game, self.seg, self.runs = None, None, 0
        self.seed = None            # --seeds-file: the seed this launch plays

    def start_game(self):
        d = instance_dir(self.k)
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                        os.path.join(HERE, "launch_instances.ps1"), "-First", str(self.k), "-Count", str(self.k),
                        "-NoLaunch"], check=True, capture_output=True)
        runs = "--runs 1000"
        if self.seed is not None:
            shard = os.path.join(OUT, "shards", "%s_i%d.txt" % (self.args.name, self.k))
            os.makedirs(os.path.dirname(shard), exist_ok=True)
            with open(shard, "w", encoding="utf-8") as f:
                f.write(self.seed + "\n")
            runs = "--seeds-file %s" % shard.replace("\\", "/")
            say("instance %d plays seed %s" % (self.k, self.seed))
        with open(os.path.join(d, "agent_args.txt"), "w", encoding="utf-8") as f:
            f.write("# written by scripts/record_runs.py\n%s --tag rec-%s --out-dir %s %s\n"
                    % (runs, self.args.name, OUT.replace("\\", "/"), self.args.agent_args))
        self.started = time.time()
        self.game = launch(self.k)
        say("instance %d (pid %d) launched" % (self.k, self.game.pid))

    def new_segment(self, size):
        self.runs += 1
        path = os.path.join(VIDEOS, "_rec_%s_i%d_run%d.mp4" % (self.args.name, self.k, self.runs))
        self.seg = Segment(path, size, self.args.fps)

    def run(self):
        try:
            self.record()
        except Exception:
            import traceback
            say("instance %d recorder crashed:\n%s" % (self.k, traceback.format_exc()))
            self.stop.set()

    def record(self):
        grabber = None
        while not self.stop.is_set():
            if self.game is None or self.restart.is_set():
                if self.game is not None:
                    kill(self.game)
                if self.seg:
                    self.seg.close()
                    self.seg = None
                if grabber:
                    grabber.close()
                    grabber = None
                self.restart.clear()
                with self.lock:
                    self.end_at = None
                self.start_game()
            if self.args.no_video:
                self.restart.wait(1.0)
                continue
            if grabber is None:
                hwnd = find_window(self.game.pid)
                if hwnd is None:
                    time.sleep(1)
                    continue
                grabber = Grabber(hwnd)
            frame = grabber.grab()
            if frame is None:
                grabber.close()
                grabber = None
                time.sleep(1)
                continue
            if self.seg is None:
                self.new_segment((grabber.w, grabber.h))
            self.seg.add(frame)
            with self.lock:
                end = self.end_at
            if end and time.time() >= end[0]:
                with self.lock:
                    self.end_at = None
                _, victory, floor = end
                keep = None
                if victory and self.rec.claim_win():
                    keep = os.path.join(VIDEOS, "%s_win%d_%s.mp4" % (
                        self.args.name, self.rec.wins, time.strftime("%Y%m%d_%H%M")))
                self.seg.close(keep)
                say("instance %d run %d: %s on floor %s%s" % (
                    self.k, self.runs, "WIN" if victory else "lost", floor, " -> " + keep if keep else ""))
                self.seg = None
            time.sleep(max(0.0, 1.0 / self.args.fps - 0.02))
        if self.seg:
            self.seg.close()
        if grabber:
            grabber.close()
        if self.game is not None:
            kill(self.game)


class Recorder:
    def __init__(self, args):
        self.args, self.wins, self.lock = args, 0, threading.Lock()
        self.pos = {}
        self.queue, self.done, self.tries = [], {}, {}   # --seeds-file bookkeeping

    def next_seed(self):
        with self.lock:
            return self.queue.pop(0) if self.queue else None

    def retry(self, seed):
        """Put a seed whose run aborted or stalled back in front, at most twice; False if given up."""
        with self.lock:
            self.tries[seed] = self.tries.get(seed, 0) + 1
            if self.tries[seed] > 2:
                self.done[seed] = None
                return False
            self.queue.insert(0, seed)
            return True

    def claim_win(self):
        with self.lock:
            if self.wins >= self.args.wins:
                return False
            self.wins += 1
            return True

    def new_records(self, k):
        """run_end and run_abort records appended to instance k's logs since the last call, and the
        last write time."""
        out, last = [], 0.0
        for path in glob.glob(os.path.join(OUT, "macro_*_rec-%s_SlayTheSpire_i%d.jsonl" % (self.args.name, k))):
            last = max(last, os.path.getmtime(path))
            pos, size = self.pos.get(path, 0), os.path.getsize(path)
            if size <= pos:
                continue
            with open(path, "rb") as f:
                f.seek(pos)
                data = f.read()
            end = data.rfind(b"\n") + 1
            self.pos[path] = pos + end
            for line in data[:end].splitlines():
                if b'"run_end"' in line or b'"run_abort"' in line:
                    out.append(json.loads(line))
        return out, last


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="label for logs and videos")
    ap.add_argument("--instances", type=int, nargs="+", default=[9], help="instance numbers (SlayTheSpire_iK)")
    ap.add_argument("--agent-args", default="", help="extra run_agent.py arguments (the combat policy)")
    ap.add_argument("--wins", type=int, default=1, help="stop after this many recorded wins "
                    "(with --seeds-file: keep at most this many win videos)")
    ap.add_argument("--seeds-file", help="play exactly these seeds, once each (full-run evaluation)")
    ap.add_argument("--no-video", action="store_true", help="play without recording")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--tail-seconds", type=float, default=6.0, help="keep recording this long after run_end")
    ap.add_argument("--stale-minutes", type=float, default=8.0, help="restart a game whose agent logs nothing")
    ap.add_argument("--max-hours", type=float, default=6.0)
    args = ap.parse_args()
    os.makedirs(VIDEOS, exist_ok=True)

    rec = Recorder(args)
    seeds_mode = bool(args.seeds_file)
    if args.no_video:
        args.wins = 0 if seeds_mode else args.wins
    earlier = []
    for path in glob.glob(os.path.join(OUT, "macro_*_rec-%s_SlayTheSpire_i*.jsonl" % args.name)):
        k = int(path.rsplit("_i", 1)[1].split(".")[0])
        earlier += rec.new_records(k)[0]       # skip what earlier recordings already logged
    if seeds_mode:
        with open(args.seeds_file, encoding="utf-8") as f:
            seeds = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
        played = {e.get("seed") for e in earlier if e.get("type") == "run_end"}
        rec.queue = [x for x in seeds if x not in played]
        rec.done = {x: True for x in seeds if x in played}
        say("%d seeds, %d already played, %d to play" % (len(seeds), len(rec.done), len(rec.queue)))
    insts = [Instance(k, args, rec) for k in args.instances]
    for i in insts:
        if seeds_mode:
            i.seed = rec.next_seed()
            if i.seed is None:
                continue
        i.start()
        time.sleep(5)
    insts = [i for i in insts if i.is_alive()]
    t_end = time.time() + args.max_hours * 3600

    def finished():
        if seeds_mode:
            return not rec.queue and all(i.seed is None for i in insts)
        return rec.wins >= args.wins

    try:
        while not finished() and time.time() < t_end:
            time.sleep(5)
            for i in insts:
                if i.stop.is_set() and i.seed is None:
                    continue
                ends, last = rec.new_records(i.k)
                for e in ends:
                    if e.get("type") == "run_abort":
                        if seeds_mode and i.seed is not None and e.get("seed") == i.seed:
                            say("instance %d: run of seed %s aborted (%s)" % (i.k, i.seed, e.get("error")))
                            if not rec.retry(i.seed):
                                say("seed %s given up" % i.seed)
                            i.seed = rec.next_seed()
                            i.started = time.time()
                            i.restart.set()
                        continue
                    if seeds_mode:
                        rec.done[e.get("seed")] = True
                    with i.lock:
                        i.end_at = (time.time() + args.tail_seconds, e.get("victory"), e.get("floor"))
                if seeds_mode and i.seed is not None and rec.done.get(i.seed):
                    with i.lock:
                        closing = i.end_at is not None and not args.no_video
                    if not closing:                  # this seed's video is closed: next seed
                        i.seed = rec.next_seed()
                        if i.seed is None:
                            i.stop.set()
                        else:
                            i.started = time.time()
                            i.restart.set()
                        continue
                if i.game is None:
                    continue
                stale = time.time() - max(last, i.started) > args.stale_minutes * 60
                if not i.game.alive() or stale:
                    say("instance %d %s; restarting" % (i.k, "exited" if not i.game.alive() else "stalled"))
                    if seeds_mode and i.seed is not None:
                        seed = i.seed
                        if not rec.retry(seed):
                            say("seed %s given up" % seed)
                        i.seed = rec.next_seed()
                        if i.seed is None:
                            i.stop.set()
                            continue
                    i.started = time.time()
                    i.restart.set()
            if not seeds_mode and rec.wins >= args.wins:
                time.sleep(args.tail_seconds + 2)    # let the winning video close
    finally:
        for i in insts:
            i.stop.set()
        for i in insts:
            i.join(timeout=30)
    if seeds_mode:
        say("done: %d of %d seeds played, %d win video(s) in %s"
            % (sum(1 for v in rec.done.values() if v), len(rec.done) + len(rec.queue), rec.wins, VIDEOS))
    else:
        say("done: %d win(s) recorded in %s" % (rec.wins, VIDEOS))


if __name__ == "__main__":
    main()
