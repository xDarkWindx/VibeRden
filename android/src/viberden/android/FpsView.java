package viberden.android;

import android.content.Context;
import android.content.SharedPreferences;
import android.graphics.Color;
import android.graphics.Typeface;
import android.os.SystemClock;
import android.view.Gravity;
import android.view.View;
import android.widget.FrameLayout;
import android.widget.TextView;

import java.util.concurrent.atomic.AtomicLong;

/**
 * Says how many frames a second reach the screen, and how many the game makes when it makes more.
 * It counts by the clock, not by the frames, so that it falls to 0 when the game stands still.
 */
final class FpsView extends TextView {
    private static final String WANTED = "show_fps";
    private static final long PERIOD_MS = 1000;
    /** Frames that one look at the clock may count and the next one not. */
    private static final long JITTER = 1;

    private final Runnable count = this::count;
    private final AtomicLong shown = new AtomicLong();
    private volatile long made;

    // What the last look found. Only the main thread uses these.
    private long then;
    private long shownThen;
    private long madeThen;

    FpsView(Context context) {
        super(context);
        float density = getResources().getDisplayMetrics().density;
        int side = Math.round(8 * density);
        setPadding(side, side / 4, side, side / 4);
        setTextSize(18);
        setTypeface(Typeface.DEFAULT_BOLD);
        setTextColor(Color.WHITE);
        int wrap = FrameLayout.LayoutParams.WRAP_CONTENT;
        setLayoutParams(new FrameLayout.LayoutParams(
            wrap, wrap, Gravity.TOP | Gravity.CENTER_HORIZONTAL));
        setVisibility(isWanted(context) ? View.VISIBLE : View.GONE);
    }

    /** Whether the player wants to see it. */
    static boolean isWanted(Context context) {
        return settings(context).getBoolean(WANTED, true);
    }

    static void setWanted(Context context, boolean isWanted) {
        settings(context).edit().putBoolean(WANTED, isWanted).apply();
    }

    private static SharedPreferences settings(Context context) {
        return context.getSharedPreferences("settings", Context.MODE_PRIVATE);
    }

    /** Called from the thread that receives the frames, with the number that the game gave this one. */
    void onFrame(long number) {
        made = number;
        shown.incrementAndGet();
    }

    @Override
    public void onVisibilityAggregated(boolean isVisible) {
        super.onVisibilityAggregated(isVisible);
        removeCallbacks(count);
        if (isVisible) {
            look();
            postDelayed(count, PERIOD_MS);
        }
    }

    private void count() {
        long time = SystemClock.elapsedRealtime() - then;
        long shownBefore = shownThen;
        long madeBefore = madeThen;
        look();
        // Before the first frame there is no game to speak of.
        if (shownBefore != 0) {
            long onScreen = perSecond(shownThen - shownBefore, time);
            long ofGame = perSecond(madeThen - madeBefore, time);
            setText(ofGame > onScreen + JITTER
                ? getContext().getString(R.string.fps_of_both, onScreen, ofGame)
                : getContext().getString(R.string.fps, onScreen));
            setBackgroundColor(Color.argb(128, 0, 0, 0));
        }
        postDelayed(count, PERIOD_MS);
    }

    private void look() {
        then = SystemClock.elapsedRealtime();
        shownThen = shown.get();
        madeThen = made;
    }

    private static long perSecond(long frames, long milliseconds) {
        return Math.round(frames * 1000.0 / Math.max(milliseconds, 1));
    }
}
