#!/usr/bin/env bash
# Build RLHooks.jar and install it into the game's mods/ folder.
#   bash rlhooks/build.sh             (GAME=/path/to/SlayTheSpire to override)
# Needs a JDK (javac/jar); defaults to the conda env "stsmod" (openjdk 11, --release 8).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
GAME="${GAME:-/c/SteamLibrary/steamapps/common/SlayTheSpire}"
WS="$GAME/../../workshop/content/646570"
JDK="${JDK:-/c/Users/HP/miniconda3/envs/stsmod/Library/bin}"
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
