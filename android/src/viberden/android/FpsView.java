package viberden.android;

import android.app.AlertDialog;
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
    private static final String PLACE = "fps_place";
    private static final long PERIOD_MS = 1000;
    /** Frames that one look at the clock may count and the next one not. */
    private static final long JITTER = 1;
    /** From the sides, past the round corners of the screen. Above and below there are buttons. */
    private static final int MARGIN = 20;

    /** Where the player wants it, in the order that they choose from. */
    private enum Place {
        HIDDEN(R.string.fps_hidden, Gravity.NO_GRAVITY),
        TOP_LEFT(R.string.fps_top_left, Gravity.TOP | Gravity.LEFT),
        TOP_MIDDLE(R.string.fps_top_middle, Gravity.TOP | Gravity.CENTER_HORIZONTAL),
        TOP_RIGHT(R.string.fps_top_right, Gravity.TOP | Gravity.RIGHT),
        BOTTOM_LEFT(R.string.fps_bottom_left, Gravity.BOTTOM | Gravity.LEFT),
        BOTTOM_RIGHT(R.string.fps_bottom_right, Gravity.BOTTOM | Gravity.RIGHT);

        final int name;
        final int gravity;

        Place(int name, int gravity) {
            this.name = name;
            this.gravity = gravity;
        }

        static Place wanted(Context context) {
            String name = settings(context).getString(PLACE, null);
            for (Place place : values()) {
                if (place.name().equals(name)) {
                    return place;
                }
            }
            return TOP_MIDDLE;
        }
    }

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
        place();
    }

    /** Goes where the player wants it. */
    void place() {
        Place place = Place.wanted(getContext());
        int wrap = FrameLayout.LayoutParams.WRAP_CONTENT;
        FrameLayout.LayoutParams at = new FrameLayout.LayoutParams(wrap, wrap, place.gravity);
        int margin = Math.round(MARGIN * getResources().getDisplayMetrics().density);
        at.setMargins(margin, 0, margin, 0);
        setLayoutParams(at);
        setVisibility(place == Place.HIDDEN ? View.GONE : View.VISIBLE);
    }

    /** What the player reads about where it is. */
    static String describe(Context context) {
        return context.getString(R.string.fps_where, placeName(context));
    }

    static String placeName(Context context) {
        return context.getString(Place.wanted(context).name);
    }

    /** Asks the player where they want it, and calls `chosen` after they said. */
    static void choose(Context context, Runnable chosen) {
        Place[] places = Place.values();
        String[] names = new String[places.length];
        for (int at = 0; at < places.length; at++) {
            names[at] = context.getString(places[at].name);
        }
        new AlertDialog.Builder(context)
            .setTitle(R.string.fps_title)
            .setSingleChoiceItems(names, Place.wanted(context).ordinal(), (dialog, which) -> {
                settings(context).edit().putString(PLACE, places[which].name()).apply();
                dialog.dismiss();
                chosen.run();
            })
            .show();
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
