package viberden.android;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Context;
import android.content.Intent;
import android.graphics.Color;
import android.os.Bundle;
import android.os.SystemClock;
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
    private static final long RATE_PERIOD_MS = 1000;

    private final Pad pad = new Pad();
    private FrameView frames;
    private TouchPad touchPad;
    private TextView status;
    private TextView rate;
    private Session session;
    private boolean hasEnded;

    // Only the thread that receives the frames uses these.
    private long rateSince;
    private long rateFrame;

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
        status = text(18, getString(R.string.starting));
        rate = text(12, "");
        FrameLayout root = new FrameLayout(this);
        root.addView(frames);
        root.addView(touchPad);
        root.addView(status, place(Gravity.CENTER));
        root.addView(rate, place(Gravity.TOP | Gravity.CENTER_HORIZONTAL));
        setContentView(root);

        session = new Session(new Emulator(this), this);
        session.start(getIntent().getStringExtra(GAME),
            getIntent().getBooleanExtra(DOCKED, false));
    }

    private TextView text(int size, String content) {
        TextView view = new TextView(this);
        view.setText(content);
        view.setTextSize(size);
        view.setTextColor(Color.WHITE);
        view.setShadowLayer(4, 0, 0, Color.BLACK);
        return view;
    }

    private static FrameLayout.LayoutParams place(int gravity) {
        int wrap = FrameLayout.LayoutParams.WRAP_CONTENT;
        return new FrameLayout.LayoutParams(wrap, wrap, gravity);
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
        new AlertDialog.Builder(this)
            .setTitle(R.string.leave_title)
            .setMessage(R.string.leave_text)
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
        session.setInput(pad.buttons() | touchPad.buttons(),
            pad.leftX != 0 ? pad.leftX : touchPad.leftX(),
            pad.leftY != 0 ? pad.leftY : touchPad.leftY(),
            pad.rightX != 0 ? pad.rightX : touchPad.rightX(),
            pad.rightY != 0 ? pad.rightY : touchPad.rightY());
    }

    @Override
    public void onFrame(ByteBuffer pixels, int width, int height, long guestFrame) {
        frames.show(pixels, width, height);
        long now = SystemClock.elapsedRealtime();
        if (rateSince == 0) {
            rateSince = now;
            rateFrame = guestFrame;
            runOnUiThread(() -> status.setVisibility(View.GONE));
        } else if (now - rateSince >= RATE_PERIOD_MS) {
            long perSecond = Math.round((guestFrame - rateFrame) * 1000.0 / (now - rateSince));
            rateSince = now;
            rateFrame = guestFrame;
            runOnUiThread(() -> rate.setText(perSecond + " FPS"));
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
