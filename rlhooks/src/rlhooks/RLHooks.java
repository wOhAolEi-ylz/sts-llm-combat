package rlhooks;

import basemod.BaseMod;
import basemod.ReflectionHacks;
import basemod.interfaces.PostRenderSubscriber;
import com.badlogic.gdx.graphics.g2d.SpriteBatch;
import com.evacipated.cardcrawl.modthespire.lib.SpireInitializer;
import com.megacrit.cardcrawl.core.CardCrawlGame;
import com.megacrit.cardcrawl.core.Settings;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.megacrit.cardcrawl.helpers.AsyncSaver;
import communicationmod.GameStateListener;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.concurrent.BlockingQueue;

/**
 * Adds a "reload" command to CommunicationMod: the current room is rebuilt from the
 * autosave the game wrote when the room was entered (saves/<CLASS>.autosave). Mid-combat
 * this restarts the fight with the same RNG.
 *
 * "reload <file>" loads another autosave instead (a banked fight). The file is written into
 * place here, through the game's own AsyncSaver queue, and the reload waits until it is on
 * disk. Copying it from outside is not safe: winning a fight enqueues a post-combat save that
 * the save thread may write a few milliseconds later, over the copied file.
 *
 * Reload sequence follows erasels' Quick Restart mod: reset the dungeon, set
 * CardCrawlGame.loadingSave, and drop to CHAR_SELECT so the game loads the save next frame.
 */
@SpireInitializer
public class RLHooks implements PostRenderSubscriber {
    private static final Logger logger = LogManager.getLogger(RLHooks.class.getName());
    static boolean reloadQueued = false;
    static String reloadSource = null;
    private static final long WRITE_TIMEOUT_MS = 5000;

    public static void initialize() {
        BaseMod.subscribe(new RLHooks());
        logger.info("RLHooks loaded: CommunicationMod command 'reload' available in runs");
    }

    static File saveFile() {
        if (AbstractDungeon.player == null) {
            return null;
        }
        return new File("saves" + File.separator + AbstractDungeon.player.chosenClass.name() + ".autosave");
    }

    static boolean canReload() {
        return canReload(false);
    }

    /** In a run, with an autosave to reload, or a source save to install (dying deletes the autosave). */
    static boolean canReload(boolean haveSource) {
        File f = saveFile();
        return CardCrawlGame.mode == CardCrawlGame.GameMode.GAMEPLAY
                && AbstractDungeon.isPlayerInDungeon()
                && f != null && (haveSource || f.isFile());
    }

    /**
     * Put the source save in place of the autosave. AsyncSaver's queue is first in, first out
     * with a single writer thread, so this write lands after every save the game enqueued
     * before it; then wait until the queue is empty and the file holds exactly these bytes.
     */
    static boolean installSave(String source, File target) {
        byte[] want;
        try {
            want = Files.readAllBytes(Paths.get(source));
        } catch (IOException e) {
            logger.error("reload: cannot read " + source, e);
            return false;
        }
        AsyncSaver.save(target.getPath(), new String(want, StandardCharsets.UTF_8));
        BlockingQueue<?> queue = ReflectionHacks.getPrivateStatic(AsyncSaver.class, "saveQueue");
        long t0 = System.currentTimeMillis();
        while (System.currentTimeMillis() - t0 < WRITE_TIMEOUT_MS) {
            try {
                if (queue.isEmpty() && target.isFile() && Arrays.equals(Files.readAllBytes(target.toPath()), want)) {
                    logger.info("reload: installed " + source + " in " + (System.currentTimeMillis() - t0) + " ms");
                    return true;
                }
            } catch (IOException ignored) {
                // the save thread replaces the file (backup, delete, write); look again
            }
            try {
                Thread.sleep(5);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                return false;
            }
        }
        logger.error("reload: " + source + " was not on disk after " + WRITE_TIMEOUT_MS + " ms");
        return false;
    }

    // Runs at the end of a frame, like Quick Restart's room restart, so nothing in the
    // dungeon is mid-update when it is torn down.
    @Override
    public void receivePostRender(SpriteBatch sb) {
        if (!reloadQueued) {
            return;
        }
        reloadQueued = false;
        String source = reloadSource;
        reloadSource = null;
        if (!canReload(source != null)) {
            logger.warn("reload dropped: no longer in a run with a save file");
            return;
        }
        if (source != null && !installSave(source, saveFile())) {
            logger.warn("reload dropped: could not install " + source);
            return;
        }
        logger.info("Reloading room from " + saveFile());
        if (CardCrawlGame.chosenCharacter == null) {
            CardCrawlGame.chosenCharacter = AbstractDungeon.player.chosenClass;
        }
        CardCrawlGame.music.fadeAll();
        if (Settings.AMBIANCE_ON) {
            CardCrawlGame.sound.stop("WIND");
        }
        if (AbstractDungeon.scene != null) {
            AbstractDungeon.scene.fadeOutAmbiance();
        }
        // Quick Restart avoids closeCurrentScreen() on the death/victory screens (can crash);
        // reloading from the death screen is the normal path after a lost rollout.
        AbstractDungeon.CurrentScreen screen = AbstractDungeon.screen;
        if (screen != AbstractDungeon.CurrentScreen.DEATH && screen != AbstractDungeon.CurrentScreen.VICTORY) {
            AbstractDungeon.closeCurrentScreen();
        }
        AbstractDungeon.dungeonMapScreen.closeInstantly();
        AbstractDungeon.reset();

        // CommunicationMod compares the new state against what it saw before the reload;
        // clear that memory so the reloaded room is reported as a fresh state, and mark the
        // brief CHAR_SELECT frame as already presented so no out-of-game state is sent.
        GameStateListener.resetStateVariables();
        ReflectionHacks.setPrivateStatic(GameStateListener.class, "hasPresentedOutOfGameState", true);

        CardCrawlGame.loadingSave = true;
        CardCrawlGame.mode = CardCrawlGame.GameMode.CHAR_SELECT;
    }
}
