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

import java.nio.ByteBuffer;

/** The screen of a running game. */
public final class GameActivity extends Activity implements Session.Listener {
    private static final String GAME = "game";
    private static final String DOCKED = "docked";

    private final Pad pad = new Pad();
    private FrameView frames;
    private TouchPad touchPad;
    private TextView status;
    private FpsView fps;
    private Session session;
    private boolean hasEnded;

    // Only the thread that receives the frames uses this.
    private boolean hasFrame;

    static Intent open(Context context, String game, boolean docked) {
        return new Intent(context, GameActivity.class)
            .putExtra(GAME, game)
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
        setContentView(root);

        session = new Session(new Emulator(this), this);
        session.start(getIntent().getStringExtra(GAME),
            getIntent().getBooleanExtra(DOCKED, false));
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
        session.setPaused(false);
    }

    @Override
    protected void onStop() {
        super.onStop();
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
        boolean isShown = FpsView.isWanted(this);
        new AlertDialog.Builder(this)
            .setTitle(R.string.leave_title)
            .setMessage(R.string.leave_text)
            .setNeutralButton(isShown ? R.string.hide_fps : R.string.show_fps, (dialog, which) -> {
                FpsView.setWanted(this, !isShown);
                fps.setVisibility(isShown ? View.GONE : View.VISIBLE);
            })
            .setNegativeButton(R.string.stay, null)
            .setPositiveButton(R.string.leave, (dialog, which) -> {
                status.setText(R.string.closing);
                status.setVisibility(View.VISIBLE);
                session.quit();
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
        touchPad.setVisibility(View.VISIBLE);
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
            runOnUiThread(() -> status.setVisibility(View.GONE));
        }
    }

    @Override
    public void onEnd(boolean wasAsked, int exitCode, String lastLines) {
        runOnUiThread(() -> {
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
