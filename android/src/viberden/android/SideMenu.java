package viberden.android;

import android.animation.ValueAnimator;
import android.content.Context;
import android.graphics.Color;
import android.graphics.Insets;
import android.graphics.Rect;
import android.graphics.drawable.GradientDrawable;
import android.text.SpannableStringBuilder;
import android.text.Spanned;
import android.text.style.ForegroundColorSpan;
import android.text.style.RelativeSizeSpan;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.VelocityTracker;
import android.view.View;
import android.view.ViewConfiguration;
import android.view.WindowInsets;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.util.List;

/**
 * Holds the game and a menu that `open` or a finger draws out of the left edge over it. Dragging it
 * back, a touch beside it or `close` puts it away.
 */
final class SideMenu extends FrameLayout {
    /** Where a finger has to start, in dp: what lies left of the drawn stick. */
    private static final int EDGE = 24;
    private static final int WIDTH = 272;
    /** From this speed on, in dp per second, the direction counts and not how far it went. */
    private static final int FLING = 400;
    private static final int SLIDE_MS = 180;
    /** Of what stands below the text of a line, against that text. */
    static final float NOTE_SIZE = 0.75f;

    private final float dp;
    private final int slop;
    private final View game;
    private final View shade;
    private final ScrollView panel;
    private final LinearLayout lines;
    private final ValueAnimator slide = new ValueAnimator();
    private final VelocityTracker speed = VelocityTracker.obtain();

    /** Width of what the camera takes from the left edge, where a drag may start too. */
    private int camera;
    /** How much of the menu is there, from 0 to 1. */
    private float shown;
    private int finger = MotionEvent.INVALID_POINTER_ID;
    private float fromX;
    private float fromY;
    private float fromShown;
    private boolean isDragged;

    SideMenu(Context context, View game) {
        super(context);
        dp = getResources().getDisplayMetrics().density;
        slop = ViewConfiguration.get(context).getScaledTouchSlop();
        this.game = game;
        addView(game);

        // Shows where to drag: between ZL and the stick, as the camera may cover the middle.
        GradientDrawable line = new GradientDrawable();
        line.setColor(Color.argb(130, 255, 255, 255));
        line.setCornerRadius(2 * dp);
        View handle = new View(context);
        handle.setBackground(line);
        LayoutParams place = new LayoutParams(px(4), px(36), Gravity.TOP | Gravity.LEFT);
        place.setMargins(px(3), px(66), 0, 0);
        addView(handle, place);

        shade = new View(context);
        shade.setBackgroundColor(Color.argb(140, 0, 0, 0));
        shade.setOnClickListener(view -> close());
        addView(shade);

        lines = new LinearLayout(context);
        lines.setOrientation(LinearLayout.VERTICAL);
        lines.setPadding(0, px(20), 0, px(12));
        float round = 24 * dp;
        GradientDrawable card = new GradientDrawable();
        card.setColor(context.getColor(R.color.card));
        card.setCornerRadii(new float[] {0, 0, round, round, round, round, 0, 0});
        panel = new ScrollView(context);
        panel.setBackground(card);
        panel.setVerticalScrollBarEnabled(false);
        panel.addView(lines);
        addView(panel, new LayoutParams(px(WIDTH), LayoutParams.MATCH_PARENT, Gravity.LEFT));

        slide.setDuration(SLIDE_MS);
        slide.addUpdateListener(step -> show((float) step.getAnimatedValue()));
        show(0);
    }

    /** Says above the lines what is running. */
    void setTitle(String title, String note) {
        TextView head = new TextView(getContext());
        head.setTextSize(24);
        head.setTextColor(getContext().getColor(R.color.text));
        head.setPadding(px(24), 0, px(20), px(12));
        head.setText(withNote(getContext(), title, note, 0.6f));
        lines.addView(head, 0);
    }

    /** Adds a line that puts the menu away and does `chosen`. */
    TextView add(Runnable chosen) {
        TextView line = new TextView(getContext());
        line.setTextSize(17);
        line.setTextColor(getContext().getColor(R.color.text));
        line.setGravity(Gravity.CENTER_VERTICAL);
        line.setMinHeight(px(56));
        line.setPadding(px(24), px(6), px(20), px(6));
        line.setCompoundDrawablePadding(px(18));
        TypedValue ripple = new TypedValue();
        getContext().getTheme().resolveAttribute(
            android.R.attr.selectableItemBackground, ripple, true);
        line.setBackgroundResource(ripple.resourceId);
        line.setOnClickListener(view -> {
            close();
            chosen.run();
        });
        lines.addView(line);
        return line;
    }

    /** What a line shows, and whether it can be chosen. */
    void tell(TextView line, int icon, String text, String note, boolean isEnabled) {
        line.setCompoundDrawablesRelativeWithIntrinsicBounds(icon, 0, 0, 0);
        line.setText(withNote(getContext(), text, note, NOTE_SIZE));
        line.setEnabled(isEnabled);
        line.setAlpha(isEnabled ? 1 : 0.4f);
    }

    /** `text` and below it the `note`, which is that much smaller. */
    static CharSequence withNote(Context context, String text, String note, float size) {
        SpannableStringBuilder all = new SpannableStringBuilder(text);
        if (!note.isEmpty()) {
            int start = all.append('\n').length();
            all.append(note);
            all.setSpan(new RelativeSizeSpan(size), start, all.length(),
                Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
            all.setSpan(new ForegroundColorSpan(context.getColor(R.color.text_dim)), start,
                all.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
        }
        return all;
    }

    boolean isOpen() {
        return shown > 0;
    }

    void open() {
        panel.scrollTo(0, 0);
        slideTo(1);
    }

    void close() {
        slideTo(0);
    }

    private int px(int size) {
        return Math.round(size * dp);
    }

    private void slideTo(float end) {
        slide.cancel();
        slide.setFloatValues(shown, end);
        slide.start();
    }

    private void show(float part) {
        shown = part;
        int visibility = part > 0 ? View.VISIBLE : View.INVISIBLE;
        shade.setVisibility(visibility);
        shade.setAlpha(part);
        panel.setVisibility(visibility);
        panel.setTranslationX((part - 1) * panel.getLayoutParams().width);
    }

    @Override
    public WindowInsets onApplyWindowInsets(WindowInsets insets) {
        // The menu has the whole screen, as a drag starts at the edge of the phone. The game and
        // the lines of the menu stay clear of the camera.
        Insets taken = insets.getInsets(
            WindowInsets.Type.displayCutout() | WindowInsets.Type.systemBars());
        LayoutParams place = (LayoutParams) game.getLayoutParams();
        place.setMargins(taken.left, taken.top, taken.right, taken.bottom);
        game.setLayoutParams(place);
        camera = taken.left;
        panel.setPadding(camera, 0, 0, 0);
        panel.getLayoutParams().width = px(WIDTH) + camera;
        panel.requestLayout();
        show(shown);
        return WindowInsets.CONSUMED;
    }

    @Override
    protected void onLayout(boolean hasChanged, int left, int top, int right, int bottom) {
        super.onLayout(hasChanged, left, top, right, bottom);
        // Or Android takes the same drag for "back". It may refuse more than 200 dp of an edge, but
        // not while its bars are hidden as they are here.
        setSystemGestureExclusionRects(List.of(new Rect(0, 0, camera + px(EDGE), getHeight())));
    }

    /** Keeps track of the finger that may drag the menu, whoever else gets its touches. */
    @Override
    public boolean dispatchTouchEvent(MotionEvent event) {
        int action = event.getActionMasked();
        int index = event.getActionIndex();
        if (action == MotionEvent.ACTION_DOWN) {
            finger = MotionEvent.INVALID_POINTER_ID;
            isDragged = false;
            speed.clear();
        }
        speed.addMovement(event);
        if ((action == MotionEvent.ACTION_DOWN || action == MotionEvent.ACTION_POINTER_DOWN)
                && finger == MotionEvent.INVALID_POINTER_ID
                && (isOpen() || event.getX(index) <= camera + px(EDGE))) {
            finger = event.getPointerId(index);
            fromX = event.getX(index);
            fromY = event.getY(index);
        }
        boolean isTaken = super.dispatchTouchEvent(event);
        if (action == MotionEvent.ACTION_UP || action == MotionEvent.ACTION_CANCEL
                || action == MotionEvent.ACTION_POINTER_UP
                    && event.getPointerId(index) == finger) {
            if (isDragged) {
                settle();
            }
            finger = MotionEvent.INVALID_POINTER_ID;
            isDragged = false;
        }
        return isTaken;
    }

    /** Lets the game have every touch until a finger has clearly begun to drag the menu. */
    @Override
    public boolean onInterceptTouchEvent(MotionEvent event) {
        return follows(event);
    }

    @Override
    public boolean onTouchEvent(MotionEvent event) {
        if (event.getActionMasked() == MotionEvent.ACTION_MOVE && follows(event)) {
            float moved = event.getX(event.findPointerIndex(finger)) - fromX;
            show(Math.max(0, Math.min(1, fromShown + moved / panel.getLayoutParams().width)));
        }
        return true;
    }

    /** Whether a finger drags the menu: from its first clear move to the side on. */
    private boolean follows(MotionEvent event) {
        int at = event.findPointerIndex(finger);
        if (at < 0 || isDragged || event.getActionMasked() != MotionEvent.ACTION_MOVE) {
            return at >= 0 && isDragged;
        }
        float across = event.getX(at) - fromX;
        float along = Math.abs(event.getY(at) - fromY);
        if (Math.abs(across) > slop && Math.abs(across) > along && (isOpen() || across > 0)) {
            slide.cancel();
            if (!isOpen()) {
                panel.scrollTo(0, 0);
            }
            fromX = event.getX(at);
            fromShown = shown;
            isDragged = true;
        }
        return isDragged;
    }

    private void settle() {
        speed.computeCurrentVelocity(1000);
        float across = speed.getXVelocity(finger);
        boolean opens = Math.abs(across) > FLING * dp ? across > 0 : shown > 0.5f;
        slideTo(opens ? 1 : 0);
    }
}
