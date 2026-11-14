package rlhooks;

import basemod.BaseMod;
import basemod.ReflectionHacks;
import basemod.interfaces.PostRenderSubscriber;
import com.badlogic.gdx.graphics.g2d.SpriteBatch;
import com.evacipated.cardcrawl.modthespire.lib.SpireInitializer;
import com.megacrit.cardcrawl.core.CardCrawlGame;
import com.megacrit.cardcrawl.core.Settings;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import communicationmod.GameStateListener;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;

import java.io.File;

/**
 * Adds a "reload" command to CommunicationMod: the current room is rebuilt from the
 * autosave the game wrote when the room was entered (saves/<CLASS>.autosave). Mid-combat
 * this restarts the fight with the same RNG. Copying another autosave file into place
 * before sending "reload" loads that run state instead, which is how a fixed bank of
 * fights is replayed.
 *
 * Reload sequence follows erasels' Quick Restart mod: reset the dungeon, set
 * CardCrawlGame.loadingSave, and drop to CHAR_SELECT so the game loads the save next frame.
 */
@SpireInitializer
public class RLHooks implements PostRenderSubscriber {
    private static final Logger logger = LogManager.getLogger(RLHooks.class.getName());
    static boolean reloadQueued = false;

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
        File f = saveFile();
        return CardCrawlGame.mode == CardCrawlGame.GameMode.GAMEPLAY
                && AbstractDungeon.isPlayerInDungeon()
                && f != null && f.isFile();
    }

    // Runs at the end of a frame, like Quick Restart's room restart, so nothing in the
    // dungeon is mid-update when it is torn down.
    @Override
    public void receivePostRender(SpriteBatch sb) {
        if (!reloadQueued) {
            return;
        }
        reloadQueued = false;
        if (!canReload()) {
            logger.warn("reload dropped: no longer in a run with a save file");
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
