package rlhooks;

import com.evacipated.cardcrawl.modthespire.lib.SpirePatch;
import com.evacipated.cardcrawl.modthespire.lib.SpireReturn;
import communicationmod.InvalidCommandException;

import java.util.ArrayList;

/** Hooks the new commands into CommunicationMod's command parser and command list. */
public class CommandPatches {

    @SpirePatch(cls = "communicationmod.CommandExecutor", method = "executeCommand")
    public static class Execute {
        public static SpireReturn<Boolean> Prefix(String command) throws InvalidCommandException {
            String[] tokens = command.trim().split("\\s+", 2);   // "reload" or "reload <save file>"
            if (tokens.length == 0 || !tokens[0].toLowerCase().equals("reload")) {
                return SpireReturn.Continue();
            }
            String source = tokens.length > 1 ? tokens[1].trim() : null;
            if (source != null && !new java.io.File(source).isFile()) {
                throw new InvalidCommandException("reload: no such save file: " + source);
            }
            if (!RLHooks.canReload(source != null)) {
                throw new InvalidCommandException("reload is only available during a run that has an autosave");
            }
            RLHooks.reloadSource = source;
            RLHooks.reloadQueued = true;
            return SpireReturn.Return(true);   // true: CommunicationMod waits for the next stable state
        }
    }

    @SpirePatch(cls = "communicationmod.CommandExecutor", method = "getAvailableCommands")
    public static class Available {
        public static ArrayList<String> Postfix(ArrayList<String> __result) {
            if (RLHooks.canReload() && !__result.contains("reload")) {
                __result.add("reload");
            }
            return __result;
        }
    }
}
