package viberden.android;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Context;
import android.content.Intent;
import android.graphics.Color;
import android.os.Bundle;
import android.view.Gravity;
import android.view.KeyEvent;
import android.view.MotionEvent;
import android.view.View;
import android.view.WindowInsets;
import android.view.WindowInsetsController;
import android.view.WindowManager;
import android.widget.FrameLayout;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.nio.ByteBuffer;

/** The screen of a running game. */
public final class GameActivity extends Activity implements Session.Listener {
    private static final String GAME = "game";
    private static final String TITLE = "title";
    private static final String DOCKED = "docked";

    private final Pad pad = new Pad();
    private FrameView frames;
    private TouchPad touchPad;
    private TextView status;
    private FpsView fps;
    private SideMenu menu;
    private TextView pauseLine;
    private TextView padLine;
    private TextView saveLine;
    private TextView loadLine;
    private TextView fpsLine;
    private TextView leaveLine;
    private Emulator emulator;
    private States states;
    private Session session;
    private boolean isShown;
    private boolean isPlaying;
    private boolean isPaused;
    private boolean hidesPad;
    private boolean isSaving;
    /** The state that the game goes on from once it has closed, or null. */
    private File next;
    private boolean hasEnded;

    // Only the thread that receives the frames uses this.
    private boolean hasFrame;

    static Intent open(Context context, String game, String title, boolean docked) {
        return new Intent(context, GameActivity.class)
            .putExtra(GAME, game)
            .putExtra(TITLE, title)
            .putExtra(DOCKED, docked);
    }

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        frames = new FrameView(this);
        touchPad = new TouchPad(this, this::sendInput);
        status = new TextView(this);
        status.setText(R.string.starting);
        status.setTextSize(18);
        status.setTextColor(Color.WHITE);
        status.setShadowLayer(4, 0, 0, Color.BLACK);
        fps = new FpsView(this);
        FrameLayout root = new FrameLayout(this);
        root.addView(frames);
        root.addView(touchPad);
        int wrap = FrameLayout.LayoutParams.WRAP_CONTENT;
        root.addView(status, new FrameLayout.LayoutParams(wrap, wrap, Gravity.CENTER));
        root.addView(fps);
        menu = new SideMenu(this, root);
        menu.setTitle(getIntent().getStringExtra(TITLE), getString(R.string.system));
        pauseLine = menu.add(this::switchPause);
        padLine = menu.add(this::switchPad);
        saveLine = menu.add(() -> states.chooseToSave(this::saveState, this::updateMenu));
        loadLine = menu.add(() -> states.chooseToLoad(this::loadState, this::updateMenu));
        fpsLine = menu.add(() -> FpsView.choose(this, () -> {
            fps.place();
            updateMenu();
        }));
        leaveLine = menu.add(this::askToLeave);
        setContentView(menu);
        getWindow().setDecorFitsSystemWindows(false);

        emulator = new Emulator(this);
        states = new States(this, getIntent().getStringExtra(GAME));
        play(null);
    }

    /** @param from the state that the game goes on from, or null to start it */
    private void play(File from) {
        hasFrame = false;
        session = new Session(emulator, this);
        session.setPaused(!isShown || isPaused);
        session.start(getIntent().getStringExtra(GAME),
            getIntent().getBooleanExtra(DOCKED, false), from);
        updateMenu();
    }

    private void updateMenu() {
        boolean isReady = isPlaying && !isSaving;
        menu.tell(pauseLine, isPaused ? R.drawable.menu_play : R.drawable.menu_pause,
            getString(isPaused ? R.string.go_on : R.string.pause), "", isReady);
        menu.tell(padLine, R.drawable.menu_pad,
            getString(hidesPad ? R.string.pad_show : R.string.pad_hide), "", true);
        menu.tell(saveLine, R.drawable.menu_save, getString(R.string.state_save),
            isSaving ? getString(R.string.state_saving)
                : isPaused ? getString(R.string.state_paused) : "", isReady && !isPaused);
        menu.tell(fpsLine, R.drawable.menu_fps, getString(R.string.fps_title),
            FpsView.placeName(this), true);
        menu.tell(leaveLine, R.drawable.menu_leave, getString(R.string.leave_game), "", true);
        menu.tell(loadLine, R.drawable.menu_load, getString(R.string.state_load),
            states.describe(), isReady && !states.toLoad().isEmpty());
    }

    private void switchPause() {
        isPaused = !isPaused;
        session.setPaused(isPaused);
        status.setText(R.string.paused);
        status.setVisibility(isPaused ? View.VISIBLE : View.GONE);
        updateMenu();
    }

    private void switchPad() {
        hidesPad = !hidesPad;
        touchPad.setVisibility(hidesPad ? View.INVISIBLE : View.VISIBLE);
        updateMenu();
    }

    private void saveState(File state) {
        // The game may have ended while the player was choosing.
        if (!isPlaying) {
            return;
        }
        isSaving = true;
        updateMenu();
        say(R.string.state_saving);
        Intent service = new Intent(this, SavingService.class);
        startService(service);
        session.saveState(state, states.backup(), problem -> runOnUiThread(() -> {
            stopService(service);
            isSaving = false;
            updateMenu();
            if (problem == null) {
                say(R.string.state_saved);
            } else if (!hasEnded && !isDestroyed()) {
                new AlertDialog.Builder(this)
                    .setTitle(R.string.state_not_saved)
                    .setMessage(problem)
                    .setPositiveButton(R.string.ok, null)
                    .show();
            }
        }));
    }

    private void loadState(File state) {
        if (!isPlaying) {
            return;
        }
        next = state;
        close(R.string.state_loading);
    }

    private void close(int why) {
        isPlaying = false;
        isPaused = false;
        updateMenu();
        status.setText(why);
        status.setVisibility(View.VISIBLE);
        session.quit();
    }

    private void say(int text) {
        Toast.makeText(this, text, Toast.LENGTH_SHORT).show();
    }

    @Override
    public void onWindowFocusChanged(boolean hasFocus) {
        super.onWindowFocusChanged(hasFocus);
        if (hasFocus) {
            WindowInsetsController bars = getWindow().getInsetsController();
            bars.setSystemBarsBehavior(
                WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE);
            bars.hide(WindowInsets.Type.systemBars());
        } else {
            // The key that goes up while a dialog is open does not arrive here.
            pad.release();
            sendInput();
        }
    }

    @Override
    protected void onStart() {
        super.onStart();
        isShown = true;
        session.setPaused(isPaused);
    }

    @Override
    protected void onStop() {
        super.onStop();
        isShown = false;
        session.setPaused(true);
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        session.quit();
    }

    @Override
    public void onBackPressed() {
        if (hasEnded) {
            finish();
            return;
        }
        if (menu.isOpen()) {
            menu.close();
        } else {
            menu.open();
        }
    }

    private void askToLeave() {
        new AlertDialog.Builder(this)
            .setTitle(R.string.leave_title)
            .setMessage(R.string.leave_text)
            .setNegativeButton(R.string.stay, null)
            .setPositiveButton(R.string.leave, (dialog, which) -> {
                next = null;
                close(R.string.closing);
            })
            .show();
    }

    @Override
    public boolean dispatchKeyEvent(KeyEvent event) {
        if (pad.onKey(event)) {
            useRealPad();
            return true;
        }
        return super.dispatchKeyEvent(event);
    }

    @Override
    public boolean dispatchGenericMotionEvent(MotionEvent event) {
        if (pad.onMotion(event)) {
            useRealPad();
            return true;
        }
        return super.dispatchGenericMotionEvent(event);
    }

    @Override
    public boolean dispatchTouchEvent(MotionEvent event) {
        if (!hidesPad) {
            touchPad.setVisibility(View.VISIBLE);
        }
        return super.dispatchTouchEvent(event);
    }

    private void useRealPad() {
        touchPad.setVisibility(View.INVISIBLE);
        sendInput();
    }

    private void sendInput() {
        session.setInput(pad, touchPad);
    }

    @Override
    public void onFrame(ByteBuffer pixels, int width, int height, long guestFrame) {
        frames.show(pixels, width, height);
        fps.onFrame(guestFrame);
        if (!hasFrame) {
            hasFrame = true;
            runOnUiThread(() -> {
                status.setVisibility(View.GONE);
                isPlaying = true;
                updateMenu();
            });
        }
    }

    @Override
    public void onEnd(boolean wasAsked, int exitCode, String lastLines) {
        runOnUiThread(() -> {
            isPlaying = false;
            updateMenu();
            if (next != null && !isDestroyed()) {
                File from = next;
                next = null;
                play(from);
                return;
            }
            hasEnded = true;
            if (wasAsked || isDestroyed()) {
                finish();
                return;
            }
            new AlertDialog.Builder(this)
                .setTitle(R.string.stopped_title)
                .setMessage(lastLines + "\n(" + exitCode + ")")
                .setPositiveButton(R.string.ok, null)
                .setOnDismissListener(dialog -> finish())
                .show();
        });
    }
}
