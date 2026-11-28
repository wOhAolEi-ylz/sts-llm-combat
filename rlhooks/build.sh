#!/usr/bin/env bash
# Build RLHooks.jar and install it into the game's mods/ folder.
#   bash rlhooks/build.sh
# The game folder is $GAME, else $STS_GAME, else found through Steam (scripts/steam_paths.py).
# Needs a JDK 8+ (javac/jar, compiled with --release 8): $JDK (its bin folder), else javac on
# PATH, else a conda env named "stsmod" (conda create -n stsmod -c conda-forge openjdk=11).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ -z "${GAME:-}" ]; then
    GAME="${STS_GAME:-}"
    if [ -z "$GAME" ]; then
        PY="$(command -v python || command -v python3 || true)"
        [ -n "$PY" ] || { echo "no python to find the game; set GAME=/path/to/SlayTheSpire" >&2; exit 1; }
        GAME="$("$PY" "$HERE/../scripts/steam_paths.py" game)"
    fi
fi
if command -v cygpath >/dev/null; then GAME="$(cygpath -u "$GAME")"; fi
WS="$GAME/../../workshop/content/646570"
if [ -z "${JDK:-}" ]; then
    if command -v javac >/dev/null; then
        JDK="$(dirname "$(command -v javac)")"
    else
        for base in "${CONDA_PREFIX:-/nonexistent}/.." "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3"; do
            for d in "$base/envs/stsmod/Library/bin" "$base/envs/stsmod/bin"; do
                if [ -e "$d/javac" ] || [ -e "$d/javac.exe" ]; then JDK="$d"; break 2; fi
            done
        done
    fi
fi
[ -n "${JDK:-}" ] || { echo "no JDK found: set JDK to its bin folder, or create the conda env stsmod" >&2; exit 1; }
SEP=";"   # Windows classpath separator

winpath() { if command -v cygpath >/dev/null; then cygpath -w "$1"; else echo "$1"; fi; }
CP=""
for j in "$GAME/desktop-1.0.jar" "$WS/1605060445/ModTheSpire.jar" "$WS/1605833019/BaseMod.jar" "$WS/2131373661/CommunicationMod.jar"; do
    [ -f "$j" ] || { echo "missing $j" >&2; exit 1; }
    CP="$CP${CP:+$SEP}$(winpath "$j")"
done
OUT="$HERE/build"
rm -rf "$OUT" && mkdir -p "$OUT/classes"

"$JDK/javac" --release 8 -encoding UTF-8 -cp "$CP" -d "$OUT/classes" $(find "$HERE/src" -name '*.java')
cp "$HERE/ModTheSpire.json" "$OUT/classes/"
mkdir -p "$GAME/mods"
(cd "$OUT/classes" && "$JDK/jar" cf "$GAME/mods/RLHooks.jar" .)
echo "built $GAME/mods/RLHooks.jar"
