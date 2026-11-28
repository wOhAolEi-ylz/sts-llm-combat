# RLHooks

A small ModTheSpire mod that adds one command to Communication Mod:

| Command | Available | Effect |
|---|---|---|
| `reload` | During a run, when `saves/<CLASS>.autosave` exists | Rebuilds the current room from the autosave the game wrote when the room was entered. The game replies with the reloaded room's state. |
| `reload <file>` | During a run, also on the death screen | Writes `<file>` (a saved autosave) in place of the autosave, then reloads it. |

## What this gives you

- **Restart a fight.** Sending `reload` mid-combat puts you back at the start of that fight. Verified on 2026-11-14: hand, draw-pile order, monster HP and intents were identical across repeated reloads.
- **Replay any saved fight.** Copy the room-entry autosave somewhere at the start of a fight (a "fight bank"). Later send `reload <that file>`, even from a different floor or the death screen, and that exact fight starts again. On the 240 held-out fights (2026-11-27), teacher replays ended with the HP of the original play in 230; 8 of the 10 others were boss fights where the teacher drank a potion that creates random cards (Attack Potion, Power Potion, Entropic Brew), whose cards can come out differently after a reload. Replaying 12 of those fights a second time gave the same result as the first replay in 11.
- **Speed.** One reload takes about 1.5–1.7 s with Fast Mode on.

`reload <file>` writes the file through the game's own `AsyncSaver` queue and waits until it is
on disk before reloading. Copying the file into `saves/` from outside is not safe: winning a fight
enqueues a post-combat save that the save thread writes a few milliseconds later, over the copied
file, and the reload then brings back the fight just won (seen on 2026-11-27). The agent therefore
always sends `reload <bank file>`.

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
