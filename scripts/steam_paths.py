"""Find the Slay the Spire game folder and the Workshop mods on this machine.

  python scripts/steam_paths.py          # game folder
  python scripts/steam_paths.py mts      # ModTheSpire.jar (also: basemod, commod, workshop)

The game folder is $STS_GAME if set; otherwise the Steam library that has Slay the Spire
(app 646570), found through the Steam install path in the registry and its
steamapps/libraryfolders.vdf. The Workshop mods live in <library>/steamapps/workshop/content/646570.
"""
import os
import re
import sys

APP_ID = "646570"
WORKSHOP_IDS = {"mts": "1605060445/ModTheSpire.jar", "basemod": "1605833019/BaseMod.jar",
                "commod": "2131373661/CommunicationMod.jar"}


def _steam_roots():
    roots = []
    if sys.platform == "win32":
        import winreg
        for hive, key, value in [(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamPath"),
                                 (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath"),
                                 (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Valve\Steam", "InstallPath")]:
            try:
                with winreg.OpenKey(hive, key) as k:
                    roots.append(os.path.normpath(winreg.QueryValueEx(k, value)[0]))
            except OSError:
                pass
        roots.append(r"C:\Program Files (x86)\Steam")
    else:
        roots += [os.path.expanduser("~/.steam/steam"), os.path.expanduser("~/.local/share/Steam")]
    return roots


def _libraries():
    libs = []
    for root in _steam_roots():
        libs.append(root)
        for vdf in ("steamapps/libraryfolders.vdf", "config/libraryfolders.vdf"):
            path = os.path.join(root, vdf)
            if os.path.isfile(path):
                with open(path, encoding="utf-8", errors="replace") as f:
                    libs += [p.replace("\\\\", "\\") for p in re.findall(r'"path"\s+"([^"]+)"', f.read())]
    seen, out = set(), []
    for lib in libs:
        key = os.path.normcase(os.path.normpath(lib))
        if key not in seen:
            seen.add(key)
            out.append(os.path.normpath(lib))
    return out


def game_dir():
    """The game folder (the one with desktop-1.0.jar). Exits with a message if not found."""
    env = os.environ.get("STS_GAME")
    if env:
        if not os.path.isfile(os.path.join(env, "desktop-1.0.jar")):
            sys.exit("STS_GAME=%s has no desktop-1.0.jar" % env)
        return os.path.normpath(env)
    for lib in _libraries():
        game = os.path.join(lib, "steamapps", "common", "SlayTheSpire")
        if os.path.isfile(os.path.join(game, "desktop-1.0.jar")):
            return game
    sys.exit("Slay the Spire not found in any Steam library; set STS_GAME to the game folder")


def workshop_dir(game=None):
    game = game or game_dir()
    return os.path.normpath(os.path.join(game, "..", "..", "workshop", "content", APP_ID))


def workshop_jar(name, game=None):
    """Path of a Workshop mod jar: 'mts', 'basemod' or 'commod' (it may not exist)."""
    return os.path.join(workshop_dir(game), *WORKSHOP_IDS[name].split("/"))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "game"
    if what == "game":
        print(game_dir())
    elif what == "workshop":
        print(workshop_dir())
    elif what in WORKSHOP_IDS:
        print(workshop_jar(what))
    else:
        sys.exit("usage: steam_paths.py [game|workshop|mts|basemod|commod]")
