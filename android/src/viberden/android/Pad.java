package viberden.android;

import android.view.InputDevice;
import android.view.KeyEvent;
import android.view.MotionEvent;

/** Buttons and sticks as the console numbers them, and how a real gamepad maps to them. */
final class Pad {
    static final long A = 1;
    static final long B = 1 << 1;
    static final long X = 1 << 2;
    static final long Y = 1 << 3;
    static final long STICK_L = 1 << 4;
    static final long STICK_R = 1 << 5;
    static final long L = 1 << 6;
    static final long R = 1 << 7;
    static final long ZL = 1 << 8;
    static final long ZR = 1 << 9;
    static final long PLUS = 1 << 10;
    static final long MINUS = 1 << 11;
    static final long LEFT = 1 << 12;
    static final long UP = 1 << 13;
    static final long RIGHT = 1 << 14;
    static final long DOWN = 1 << 15;

    static final int STICK_MAX = 32767;
    private static final float DEAD_ZONE = 0.12f;
    private static final float PRESSED = 0.5f;

    /** Held keys, and buttons that arrive as axes. */
    private long keys;
    private long axes;

    int leftX;
    int leftY;
    int rightX;
    int rightY;

    long buttons() {
        return keys | axes;
    }

    /** False when the event is not of a gamepad. */
    boolean onKey(KeyEvent event) {
        long button = button(event.getKeyCode());
        boolean isPad = event.isFromSource(InputDevice.SOURCE_GAMEPAD)
            || event.isFromSource(InputDevice.SOURCE_JOYSTICK)
            || event.isFromSource(InputDevice.SOURCE_DPAD);
        if (button == 0 || !isPad) {
            return false;
        }
        if (event.getAction() == KeyEvent.ACTION_DOWN) {
            keys |= button;
        } else if (event.getAction() == KeyEvent.ACTION_UP) {
            keys &= ~button;
        }
        return true;
    }

    boolean onMotion(MotionEvent event) {
        if (!event.isFromSource(InputDevice.SOURCE_JOYSTICK)
                || event.getAction() != MotionEvent.ACTION_MOVE) {
            return false;
        }
        leftX = stick(event.getAxisValue(MotionEvent.AXIS_X));
        leftY = stick(-event.getAxisValue(MotionEvent.AXIS_Y));
        rightX = stick(event.getAxisValue(MotionEvent.AXIS_Z));
        rightY = stick(-event.getAxisValue(MotionEvent.AXIS_RZ));
        float hatX = event.getAxisValue(MotionEvent.AXIS_HAT_X);
        float hatY = event.getAxisValue(MotionEvent.AXIS_HAT_Y);
        float left = Math.max(event.getAxisValue(MotionEvent.AXIS_LTRIGGER),
            event.getAxisValue(MotionEvent.AXIS_BRAKE));
        float right = Math.max(event.getAxisValue(MotionEvent.AXIS_RTRIGGER),
            event.getAxisValue(MotionEvent.AXIS_GAS));
        axes = (hatX < -PRESSED ? LEFT : 0) | (hatX > PRESSED ? RIGHT : 0)
            | (hatY < -PRESSED ? UP : 0) | (hatY > PRESSED ? DOWN : 0)
            | (left > PRESSED ? ZL : 0) | (right > PRESSED ? ZR : 0);
        return true;
    }

    void release() {
        keys = 0;
        axes = 0;
        leftX = 0;
        leftY = 0;
        rightX = 0;
        rightY = 0;
    }

    private static int stick(float value) {
        return Math.abs(value) < DEAD_ZONE ? 0 : Math.round(value * STICK_MAX);
    }

    /**
     * By place and not by letter, as on the PC: Android calls the lower button A on every gamepad,
     * also on one of Nintendo, where the letter on it is B.
     */
    private static long button(int key) {
        return switch (key) {
            case KeyEvent.KEYCODE_BUTTON_A -> B;
            case KeyEvent.KEYCODE_BUTTON_B -> A;
            case KeyEvent.KEYCODE_BUTTON_X -> Y;
            case KeyEvent.KEYCODE_BUTTON_Y -> X;
            case KeyEvent.KEYCODE_BUTTON_L1 -> L;
            case KeyEvent.KEYCODE_BUTTON_R1 -> R;
            case KeyEvent.KEYCODE_BUTTON_L2 -> ZL;
            case KeyEvent.KEYCODE_BUTTON_R2 -> ZR;
            case KeyEvent.KEYCODE_BUTTON_THUMBL -> STICK_L;
            case KeyEvent.KEYCODE_BUTTON_THUMBR -> STICK_R;
            case KeyEvent.KEYCODE_BUTTON_START -> PLUS;
            case KeyEvent.KEYCODE_BUTTON_SELECT -> MINUS;
            case KeyEvent.KEYCODE_DPAD_LEFT -> LEFT;
            case KeyEvent.KEYCODE_DPAD_UP -> UP;
            case KeyEvent.KEYCODE_DPAD_RIGHT -> RIGHT;
            case KeyEvent.KEYCODE_DPAD_DOWN -> DOWN;
            default -> 0;
        };
    }
}
