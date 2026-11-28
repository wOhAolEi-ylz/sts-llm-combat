"""Check that this machine is ready to run the agent, and fix what can be fixed safely.

  python scripts/check_setup.py                  # report only
  python scripts/check_setup.py --write-config   # point Communication Mod at this repo and this Python
  python scripts/check_setup.py --fix-prefs      # game settings the agent relies on (game must be closed)

Checks: bottled_ai submodule, Git LFS data, the game and its Workshop mods, RLHooks.jar,
Communication Mod's command, game settings (English, Fast Mode, tutorial tips off, a named
profile), the tokenized SFT data, and ssh for the cloud steps.
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import steam_paths  # noqa: E402

CONFIG = os.path.join(os.environ.get("LOCALAPPDATA", ""), "ModTheSpire", "CommunicationMod", "config.properties")
# tutorial popups block Communication Mod; all set to "true" means already seen
TIPS = ["NEOW_SKIP", "NEOW_INTRO", "NO_FTUE", "COMBAT_TIP", "BLOCK_TIP", "BLOCK TIP", "POWER_TIP", "M_POWER_TIP",
        "ENERGY_USE_TIP", "SHUFFLE_TIP", "POTION_TIP", "CARD_REWARD_TIP", "INTENT_TIP", "RELIC_TIP"]
# card, relic and monster names in the prompts are the game's English names
GAMEPLAY = {"LANGUAGE": "ENG", "Fast Mode": "true", "Particle Effects": "false", "Screen Shake": "false"}

problems = []


def report(ok, what, hint=""):
    print("  %s %s%s" % ("OK " if ok else "-- ", what, "" if ok or not hint else "\n       " + hint))
    if not ok:
        problems.append(what)
    return ok


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write_json(path, d):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)


def is_lfs_pointer(path):
    with open(path, "rb") as f:
        return f.read(40).startswith(b"version https://git-lfs")


def agent_command():
    """The Communication Mod command for this repo and this Python (properties-escaped)."""
    py = sys.executable.replace("\\", "/")
    agent = os.path.join(REPO, "agent", "run_agent.py").replace("\\", "/")
    if " " in py + agent:
        sys.exit("Communication Mod splits its command on spaces: move the repo or Python to a path without spaces\n"
                 "  %s\n  %s" % (py, agent))
    return "%s -u %s --runs 1" % (py, agent)


def read_properties(path):
    lines = []
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
    props = {}
    for ln in lines:
        if "=" in ln and not ln.lstrip().startswith("#"):
            k, v = ln.split("=", 1)
            props[k.strip()] = v.replace("\\:", ":").replace("\\\\", "\\")
    return props


def write_config():
    props = read_properties(CONFIG)
    props.setdefault("verbose", "false")
    props.setdefault("maxInitializationTimeout", "20")
    props["command"] = agent_command()
    props["runAtGameStart"] = "true"
    os.makedirs(os.path.dirname(CONFIG), exist_ok=True)
    if os.path.isfile(CONFIG):
        os.replace(CONFIG, CONFIG + ".bak")
    with open(CONFIG, "w", encoding="utf-8") as f:
        for k, v in props.items():
            f.write("%s=%s\n" % (k, v.replace(":", "\\:")))
    print("wrote %s (old file kept as config.properties.bak)" % CONFIG)


def fix_prefs(game):
    prefs = os.path.join(game, "preferences")
    os.makedirs(prefs, exist_ok=True)
    tips = read_json(os.path.join(prefs, "STSTips")) or {}
    tips.update({k: "true" for k in TIPS})
    write_json(os.path.join(prefs, "STSTips"), tips)
    gp = read_json(os.path.join(prefs, "STSGameplaySettings")) or {}
    gp.update(GAMEPLAY)
    write_json(os.path.join(prefs, "STSGameplaySettings"), gp)
    print("updated STSTips and STSGameplaySettings in %s" % prefs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write-config", action="store_true", help="set Communication Mod's command to this repo")
    ap.add_argument("--fix-prefs", action="store_true", help="tips off, English, Fast Mode (game must be closed)")
    args = ap.parse_args()

    print("repo:")
    report(sys.version_info >= (3, 10), "Python %d.%d (%s)" % (sys.version_info[:2] + (sys.executable,)),
           "the agent needs Python 3.10 or newer")
    report(os.path.isdir(os.path.join(REPO, "bottled_ai", "rs")), "bottled_ai submodule",
           "git submodule update --init")
    banks = glob.glob(os.path.join(REPO, "data", "fight_bank", "*.autosave"))
    logs = glob.glob(os.path.join(REPO, "data", "macro_*.jsonl"))
    report(banks and logs and not is_lfs_pointer(banks[0]) and not is_lfs_pointer(logs[0]),
           "Git LFS data (%d logs, %d banked fights)" % (len(logs), len(banks)), "git lfs install; git lfs pull")
    report(os.path.isfile(os.path.join(REPO, "data", "sft_combat", "train.tok.npz")),
           "tokenized SFT data (data/sft_combat)", "git lfs pull, or rebuild with agent/build_sft.py + tokenize_sft.py")
    evals = os.path.join(REPO, "data", "eval", "fights.jsonl")
    if report(os.path.isfile(evals), "held-out evaluation set (data/eval/fights.jsonl)"):
        with open(evals, encoding="utf-8") as f:
            missing = [r["bank_file"] for r in map(json.loads, f)
                       if not os.path.isfile(os.path.join(REPO, "data", "fight_bank", r["bank_file"]))]
        report(not missing, "every evaluation fight is in data/fight_bank", "%d missing" % len(missing))

    print("game:")
    try:
        game = steam_paths.game_dir()
    except SystemExit as e:
        report(False, "Slay the Spire", str(e))
        game = None
    if game:
        report(True, "Slay the Spire at %s" % game)
        report(os.path.isfile(os.path.join(game, "jre", "bin", "java.exe")) or sys.platform != "win32",
               "the game's bundled Java (jre/)")
        for name, item in [("mts", "ModTheSpire"), ("basemod", "BaseMod"), ("commod", "Communication Mod")]:
            report(os.path.isfile(steam_paths.workshop_jar(name, game)), item + " (Workshop)",
                   "subscribe to it in the Steam Workshop: " + steam_paths.WORKSHOP_IDS[name].split("/")[0])
        report(os.path.isfile(os.path.join(game, "mods", "RLHooks.jar")), "mods/RLHooks.jar", "bash rlhooks/build.sh")
        if args.fix_prefs:
            fix_prefs(game)
        prefs = os.path.join(game, "preferences")
        tips = read_json(os.path.join(prefs, "STSTips")) or {}
        report(all(tips.get(k) == "true" for k in TIPS), "tutorial tips marked as seen", "--fix-prefs")
        gp = read_json(os.path.join(prefs, "STSGameplaySettings")) or {}
        report(all(gp.get(k) == v for k, v in GAMEPLAY.items()), "settings: " +
               ", ".join("%s=%s" % kv for kv in GAMEPLAY.items()), "--fix-prefs")
        slots = read_json(os.path.join(prefs, "STSSaveSlots")) or {}
        report(bool(slots.get("PROFILE_NAME")), "a named profile (otherwise the Save Slot screen blocks the agent)",
               "start the game once with scripts/launch.ps1 and name the profile")

    print("Communication Mod:")
    if args.write_config:
        write_config()
    cmd = read_properties(CONFIG).get("command", "")
    agent = os.path.join(REPO, "agent", "run_agent.py").replace("\\", "/")
    report(agent.lower() in cmd.replace("\\", "/").lower(), "command runs this repo's agent/run_agent.py",
           "--write-config (now: %s)" % (cmd or "no config.properties"))
    exe = cmd.split(" ")[0] if cmd else ""
    report(os.path.isfile(exe), "the command's Python exists (%s)" % exe, "--write-config")

    print("cloud (optional):")
    ssh = [os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "OpenSSH", "ssh.exe")]
    report(any(os.path.isfile(p) for p in ssh) or sys.platform != "win32", "OpenSSH client")
    keys = glob.glob(os.path.join(os.path.expanduser("~"), ".ssh", "id_*.pub"))
    report(bool(keys), "an SSH key (%s)" % (", ".join(os.path.basename(k) for k in keys) or "none"),
           "ssh-keygen -t ed25519 with an empty passphrase, then add the .pub to the GPU platform account")

    print("\n%s" % ("all set" if not problems else "%d to fix: %s" % (len(problems), "; ".join(problems))))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
