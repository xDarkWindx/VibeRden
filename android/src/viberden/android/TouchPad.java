package viberden.android;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.view.MotionEvent;
import android.view.View;

/**
 * The buttons and sticks drawn over the game, placed as on the console: stick over cross on the
 * left, letters over stick on the right.
 */
final class TouchPad extends View {
    private static final int FILL = Color.argb(70, 255, 255, 255);
    private static final int FILL_HELD = Color.argb(150, 94, 200, 180);
    private static final int LINE = Color.argb(110, 255, 255, 255);
    private static final int LABEL = Color.argb(200, 255, 255, 255);

    /** Reach of a finger beyond the edge of what it presses. */
    private static final float SLACK = 1.25f;
    /** Tangent of the angle up to which the cross takes a direction alone (22.5 degrees). */
    private static final float STRAIGHT = 0.414f;

    private record Button(long bit, String label, float x, float y, float radius) {}

    private static final class Stick {
        final float radius;
        float x;
        float y;
        int finger = MotionEvent.INVALID_POINTER_ID;
        float atX;
        float atY;

        Stick(float radius) {
            this.radius = radius;
        }

        int outX() {
            return Math.round(atX * Pad.STICK_MAX);
        }

        int outY() {
            return Math.round(-atY * Pad.STICK_MAX);
        }

        void follow(float fingerX, float fingerY) {
            float dx = (fingerX - x) / radius;
            float dy = (fingerY - y) / radius;
            float length = Math.max(1, (float) Math.hypot(dx, dy));
            atX = dx / length;
            atY = dy / length;
        }

        void release() {
            finger = MotionEvent.INVALID_POINTER_ID;
            atX = 0;
            atY = 0;
        }
    }

    private final Runnable changed;
    private final float dp;
    private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Stick left;
    private final Stick right;
    private Button[] buttons = {};
    private float crossX;
    private float crossY;
    private final float crossRadius;
    private long held;

    TouchPad(Context context, Runnable changed) {
        super(context);
        this.changed = changed;
        dp = getResources().getDisplayMetrics().density;
        left = new Stick(56 * dp);
        right = new Stick(48 * dp);
        crossRadius = 56 * dp;
    }

    long buttons() {
        return held;
    }

    int leftX() {
        return left.outX();
    }

    int leftY() {
        return left.outY();
    }

    int rightX() {
        return right.outX();
    }

    int rightY() {
        return right.outY();
    }

    /** Middle of a button by its label, null for the directions, which are one cross. */
    float[] centerOf(String label) {
        for (Button button : buttons) {
            if (button.label.equals(label)) {
                return new float[] {button.x, button.y};
            }
        }
        return null;
    }

    @Override
    protected void onSizeChanged(int width, int height, int oldWidth, int oldHeight) {
        float outer = 92 * dp;
        float inner = 190 * dp;
        float upper = height - 218 * dp;
        float lower = height - 74 * dp;
        left.x = outer;
        left.y = upper;
        crossX = inner;
        crossY = lower;
        right.x = width - inner;
        right.y = lower;
        float letters = width - outer;
        float apart = 44 * dp;
        float letter = 25 * dp;
        float shoulder = 24 * dp;
        float small = 17 * dp;
        buttons = new Button[] {
            new Button(Pad.A, "A", letters + apart, upper, letter),
            new Button(Pad.B, "B", letters, upper + apart, letter),
            new Button(Pad.X, "X", letters, upper - apart, letter),
            new Button(Pad.Y, "Y", letters - apart, upper, letter),
            new Button(Pad.ZL, "ZL", 46 * dp, 34 * dp, shoulder),
            new Button(Pad.L, "L", 116 * dp, 34 * dp, shoulder),
            new Button(Pad.R, "R", width - 116 * dp, 34 * dp, shoulder),
            new Button(Pad.ZR, "ZR", width - 46 * dp, 34 * dp, shoulder),
            new Button(Pad.MINUS, "−", width / 2f - 52 * dp, height - 26 * dp, small),
            new Button(Pad.PLUS, "+", width / 2f + 52 * dp, height - 26 * dp, small),
        };
    }

    @Override
    public boolean onTouchEvent(MotionEvent event) {
        int action = event.getActionMasked();
        int index = event.getActionIndex();
        if (action == MotionEvent.ACTION_DOWN || action == MotionEvent.ACTION_POINTER_DOWN) {
            float x = event.getX(index);
            float y = event.getY(index);
            for (Stick stick : new Stick[] {left, right}) {
                if (stick.finger == MotionEvent.INVALID_POINTER_ID
                        && isNear(x, y, stick.x, stick.y, stick.radius)) {
                    stick.finger = event.getPointerId(index);
                }
            }
        }
        int lifted = action == MotionEvent.ACTION_UP || action == MotionEvent.ACTION_POINTER_UP
            ? index : -1;
        boolean isOver = action == MotionEvent.ACTION_CANCEL;
        long pressed = 0;
        for (int i = 0; i < event.getPointerCount(); i++) {
            float x = event.getX(i);
            float y = event.getY(i);
            Stick owner = stickOf(event.getPointerId(i));
            if (isOver || i == lifted) {
                if (owner != null) {
                    owner.release();
                }
            } else if (owner != null) {
                owner.follow(x, y);
            } else {
                pressed |= buttonsAt(x, y);
            }
        }
        held = pressed;
        changed.run();
        invalidate();
        return true;
    }

    private Stick stickOf(int finger) {
        return left.finger == finger ? left : right.finger == finger ? right : null;
    }

    private long buttonsAt(float x, float y) {
        for (Button button : buttons) {
            if (isNear(x, y, button.x, button.y, button.radius)) {
                return button.bit;
            }
        }
        if (!isNear(x, y, crossX, crossY, crossRadius)) {
            return 0;
        }
        float dx = x - crossX;
        float dy = y - crossY;
        if (Math.hypot(dx, dy) < crossRadius * 0.2f) {
            return 0;
        }
        long pressed = 0;
        if (Math.abs(dx) > Math.abs(dy) * STRAIGHT) {
            pressed |= dx < 0 ? Pad.LEFT : Pad.RIGHT;
        }
        if (Math.abs(dy) > Math.abs(dx) * STRAIGHT) {
            pressed |= dy < 0 ? Pad.UP : Pad.DOWN;
        }
        return pressed;
    }

    private static boolean isNear(float x, float y, float toX, float toY, float radius) {
        return Math.hypot(x - toX, y - toY) <= radius * SLACK;
    }

    @Override
    protected void onDraw(Canvas canvas) {
        for (Button button : buttons) {
            circle(canvas, button.x, button.y, button.radius, (held & button.bit) != 0);
            label(canvas, button.label, button.x, button.y, button.radius);
        }
        for (Stick stick : new Stick[] {left, right}) {
            circle(canvas, stick.x, stick.y, stick.radius, false);
            float reach = stick.radius * 0.55f;
            circle(canvas, stick.x + stick.atX * reach, stick.y + stick.atY * reach,
                stick.radius * 0.45f, stick.finger != MotionEvent.INVALID_POINTER_ID);
        }
        float step = crossRadius * 0.66f;
        arrow(canvas, Pad.LEFT, "◀", -step, 0);
        arrow(canvas, Pad.RIGHT, "▶", step, 0);
        arrow(canvas, Pad.UP, "▲", 0, -step);
        arrow(canvas, Pad.DOWN, "▼", 0, step);
    }

    private void arrow(Canvas canvas, long bit, String label, float dx, float dy) {
        float radius = crossRadius * 0.34f;
        circle(canvas, crossX + dx, crossY + dy, radius, (held & bit) != 0);
        label(canvas, label, crossX + dx, crossY + dy, radius);
    }

    private void circle(Canvas canvas, float x, float y, float radius, boolean isHeld) {
        paint.setStyle(Paint.Style.FILL);
        paint.setColor(isHeld ? FILL_HELD : FILL);
        canvas.drawCircle(x, y, radius, paint);
        paint.setStyle(Paint.Style.STROKE);
        paint.setStrokeWidth(1.5f * dp);
        paint.setColor(LINE);
        canvas.drawCircle(x, y, radius, paint);
    }

    private void label(Canvas canvas, String text, float x, float y, float radius) {
        paint.setStyle(Paint.Style.FILL);
        paint.setColor(LABEL);
        paint.setTextAlign(Paint.Align.CENTER);
        paint.setTextSize(radius * 0.8f);
        canvas.drawText(text, x, y - (paint.ascent() + paint.descent()) / 2, paint);
    }
}
