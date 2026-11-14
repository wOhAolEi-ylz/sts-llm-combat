# RLHooks

A small ModTheSpire mod that adds one command to Communication Mod:

| Command | Available | Effect |
|---|---|---|
| `reload` | During a run, when `saves/<CLASS>.autosave` exists | Rebuilds the current room from the autosave the game wrote when the room was entered. The game replies with the reloaded room's state. |

## What this gives you

- **Restart a fight.** Sending `reload` mid-combat puts you back at the start of that fight. Verified on 2026-11-14: hand, draw-pile order, monster HP and intents were identical across repeated reloads.
- **Replay any saved fight.** Copy the room-entry autosave somewhere at the start of a fight (a "fight bank"). Later, copy it back to `saves/IRONCLAD.autosave` and send `reload`, even from a different floor, and that exact fight starts again.
- **Speed.** One reload takes about 1.5–1.7 s with Fast Mode on.

The reload sequence follows erasels' Quick Restart mod: `AbstractDungeon.reset()`, then
`CardCrawlGame.loadingSave = true`, then mode `CHAR_SELECT`. The mod also resets Communication
Mod's state tracker, so the reloaded room is reported as a fresh state and no out-of-game
state is sent in between.

## Build and install

```bash
bash rlhooks/build.sh     # -> <game>/mods/RLHooks.jar
```

The build needs a JDK, which is set up in the conda env `stsmod` (OpenJDK 11, compiled with
`--release 8`). It compiles against the game jar and the Workshop copies of ModTheSpire,
BaseMod and CommunicationMod. Launch with mods `basemod,CommunicationMod,rlhooks`; both
`../scripts/launch.ps1` and `../scripts/launch_instances.ps1` already do this.

## Parallel instances

`../scripts/launch_instances.ps1 -Count N` creates `steamapps\common\SlayTheSpire_i1..N`. Each one
gets a hard link to `desktop-1.0.jar`, a junction to the game's `jre\`, and copies of
`mods\` and `preferences\`, then launches. Every instance keeps its own `saves\`, so reloads
don't interfere.

Two instances ran side by side on 2026-11-14, each passing the full reload test.

All instances share `%LOCALAPPDATA%\ModTheSpire`, so they all run the same Communication
Mod command. A script can tell which instance it is in from its working directory.

Before deleting an instance folder, remove its junction first:
`cmd /c rmdir ...\SlayTheSpire_iN\jre`

## Test

`test_reload.py` is a Communication Mod script that plays seed `RLHOOKS1` to the first
fight and checks the reload behaviour described above. Results are written to
`test_results_<instance>.json`.
