package viberden.android;

import android.app.Activity;
import android.app.Instrumentation;
import android.app.Presentation;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.PixelFormat;
import android.hardware.display.DisplayManager;
import android.hardware.display.VirtualDisplay;
import android.media.Image;
import android.media.ImageReader;
import android.net.Uri;
import android.os.Bundle;
import android.os.SystemClock;
import android.view.InputDevice;
import android.view.KeyEvent;
import android.view.MotionEvent;
import android.view.View;
import android.view.ViewGroup;
import android.view.inspector.WindowInspector;
import android.widget.FrameLayout;
import android.widget.ListView;
import android.widget.TextView;

import java.io.File;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.util.ArrayDeque;
import java.util.Arrays;
import java.util.Deque;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;

/**
 * Tries the app with nobody at the phone, also while its screen is locked. Leaves pictures in
 * `check/` next to the log.
 *
 * `adb shell am instrument -w -e game <path> [-e seconds 60] [-e tap_from 30] [-e tap A] [-e docked
 * true] viberden.android/.SessionCheck` plays a game on a display that only the app sees: taps the
 * drawn buttons, several at once for `-e tap L+R`, or those of a gamepad for `-e tap
 * BUTTON_L1+BUTTON_R1`, pauses, resumes and closes it. `-e at 14:BUTTON_A,24:DPAD_UP` presses these
 * keys of a gamepad once, each at its second, and nothing else. `rate` in the answer says how many
 * frames came in every second. `-e save_at 40` keeps the state of the game at that second, and `-e
 * load true` goes on from there; the states of the player stay as they are. The phone must be awake, or that display is off too.
 * Without `game` it only draws the list of games; with `-e keys <file> -e driver <file> -e folder
 * <path>` it first adds the files and picks the folder through the buttons, as on a new phone.
 * `-e press <text>` presses whatever starts with this text before the list is drawn, and with
 * `<text>><text>` one after the other.
 */
public final class SessionCheck extends Instrumentation implements Session.Listener {
    private static final int SCREEN_WIDTH = 2340;
    private static final int SCREEN_HEIGHT = 1080;
    private static final long PICTURE_PERIOD_MS = 4000;
    /** Enough to read the titles of a few new packages. */
    private static final long LIST_MS = 8000;
    private static final long PAUSE_MS = 3000;
    /** Between the fingers of one tap. */
    private static final long FINGER_MS = 50;
    /** Frames that were on their way when the pause was asked for. */
    private static final long LATE_FRAMES = 30;

    private final CountDownLatch ended = new CountDownLatch(1);
    private final Bundle report = new Bundle();
    private Bundle arguments;
    private File pictures;
    private FrameView frames;
    private FpsView fps;
    private final Pad pad = new Pad();
    private TouchPad touchPad;
    private FrameLayout screen;
    private volatile long received;
    private volatile long guestFrame;

    @Override
    public void onCreate(Bundle arguments) {
        super.onCreate(arguments);
        this.arguments = arguments;
        start();
    }

    @Override
    public void onStart() {
        super.onStart();
        boolean isGood = false;
        try {
            isGood = check();
        } catch (IOException | InterruptedException e) {
            report.putString("problem", e.toString());
        }
        report.putString("result", isGood ? "good" : "BAD");
        finish(isGood ? Activity.RESULT_OK : Activity.RESULT_CANCELED, report);
    }

    private boolean check() throws IOException, InterruptedException {
        String game = arguments.getString("game");
        long seconds = Long.parseLong(arguments.getString("seconds", "60"));
        long tapFrom = Long.parseLong(arguments.getString("tap_from", "30"));
        String[] taps = arguments.getString("tap", "A").split("\\+");
        String timetable = arguments.getString("at", "");
        Deque<String> at = new ArrayDeque<>(Arrays.asList(timetable.split(",")));
        pictures = new File(getTargetContext().getExternalFilesDir(null), "check");
        pictures.mkdirs();
        for (File old : pictures.listFiles((folder, name) -> name.endsWith(".jpg"))) {
            Files.delete(old.toPath());
        }

        if (game == null) {
            return drawList(arguments.getString("keys"), arguments.getString("driver"),
                arguments.getString("folder"), arguments.getString("press"));
        }

        Emulator emulator = new Emulator(getTargetContext());
        Session session = new Session(emulator, this);
        ImageReader screen = ImageReader.newInstance(
            SCREEN_WIDTH, SCREEN_HEIGHT, PixelFormat.RGBA_8888, 3);
        VirtualDisplay display = getTargetContext().getSystemService(DisplayManager.class)
            .createVirtualDisplay("check", SCREEN_WIDTH, SCREEN_HEIGHT,
                getTargetContext().getResources().getDisplayMetrics().densityDpi,
                screen.getSurface(), 0);
        runOnMainSync(() -> show(session, display));
        long start = SystemClock.elapsedRealtime();
        long lastPicture = start;
        int pictureCount = 0;
        StringBuilder rate = new StringBuilder();
        long lastReceived = 0;
        long lastCount = start;
        File state = new States(getTargetContext(), game).ofCheck();
        boolean loads = Boolean.parseBoolean(arguments.getString("load", "false"));
        long saveAt = Long.parseLong(arguments.getString("save_at", "-1"));
        session.start(game, Boolean.parseBoolean(arguments.getString("docked", "false")),
            loads ? state : null);
        while (secondsSince(start) < seconds && ended.getCount() != 0) {
            Thread.sleep(1000);
            if (SystemClock.elapsedRealtime() - lastPicture >= PICTURE_PERIOD_MS) {
                lastPicture = SystemClock.elapsedRealtime();
                if (takePicture(screen, String.format("%03d.jpg", pictureCount))) {
                    pictureCount++;
                }
            }
            long now = SystemClock.elapsedRealtime();
            long count = received;
            rate.append(String.format(Locale.ROOT, "%d:%.1f ", secondsSince(start),
                (count - lastReceived) * 1000.0 / (now - lastCount)));
            lastReceived = count;
            lastCount = now;
            if (saveAt >= 0 && secondsSince(start) >= saveAt) {
                saveAt = -1;
                long asked = SystemClock.elapsedRealtime();
                emulator.saveState(state, null);
                report.putLong("state_ms", SystemClock.elapsedRealtime() - asked);
                report.putLong("state_bytes", state.length());
            }
            if (!timetable.isEmpty()) {
                String[] next = at.isEmpty() ? null : at.peek().split(":");
                if (next != null && secondsSince(start) >= Long.parseLong(next[0])) {
                    at.remove();
                    pressOnce(session, next[1].split("\\+"));
                }
            } else if (secondsSince(start) >= tapFrom) {
                if (taps[0].startsWith("BUTTON_")) {
                    pressOnce(session, taps);
                } else {
                    tap(taps);
                }
            }
        }
        report.putString("rate", rate.toString());
        report.putLong("frames_received", received);
        report.putLong("guest_frames", guestFrame);
        report.putInt("pictures", pictureCount);
        boolean playedOn = received > 0 && pictureCount > 0 && ended.getCount() != 0;

        session.setPaused(true);
        Thread.sleep(1000);
        long before = guestFrame;
        Thread.sleep(PAUSE_MS);
        long whilePaused = guestFrame - before;
        takePicture(screen, "paused.jpg");
        session.setPaused(false);
        Thread.sleep(PAUSE_MS);
        long afterResume = guestFrame - before - whilePaused;
        report.putLong("frames_while_paused", whilePaused);
        report.putLong("frames_after_resume", afterResume);

        session.quit();
        boolean hasEnded = ended.await(15, TimeUnit.SECONDS);
        report.putBoolean("closed", hasEnded);
        return playedOn && whilePaused <= LATE_FRAMES && afterResume > 0 && hasEnded
            && report.getInt("exit_code", -1) == 0 && isHealthy(emulator.log);
    }

    /** Whether the game never broke and the GPU never failed: frames go on after both. */
    private boolean isHealthy(File log) throws IOException {
        String health = "";
        for (String line : Files.readAllLines(log.toPath())) {
            if (line.startsWith("[Health]")) {
                health = line;
            }
        }
        report.putString("health", health);
        return health.contains(" svc_breaks=0 ") && health.contains(" gpu_device_errors=0 ");
    }

    private void show(Session session, VirtualDisplay display) {
        Context context = getTargetContext();
        frames = new FrameView(context);
        touchPad = new TouchPad(context, () -> session.setInput(pad, touchPad));
        screen = new FrameLayout(context);
        screen.addView(frames);
        screen.addView(touchPad);
        fps = new FpsView(context);
        screen.addView(fps);
        Presentation window = new Presentation(context, display.getDisplay(), R.style.Game);
        window.setContentView(screen);
        window.show();
    }

    /** False when nothing new reached the display. */
    private boolean takePicture(ImageReader screen, String name) {
        try (Image image = screen.acquireLatestImage()) {
            if (image == null) {
                return false;
            }
            Image.Plane plane = image.getPlanes()[0];
            Bitmap picture = Bitmap.createBitmap(plane.getRowStride() / plane.getPixelStride(),
                image.getHeight(), Bitmap.Config.ARGB_8888);
            picture.copyPixelsFromBuffer(plane.getBuffer());
            save(picture, name);
            return true;
        }
    }

    private boolean drawList(String keys, String driver, String folder, String press)
            throws IOException, InterruptedException {
        Activity list = startActivitySync(new Intent(getTargetContext(), MainActivity.class)
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
        Emulator emulator = new Emulator(getTargetContext());
        if (driver != null) {
            Instrumentation.ActivityMonitor picker = standInForPicker(driver);
            press(getTargetContext().getString(R.string.driver));
            press(getTargetContext().getString(R.string.driver_of_file));
            Thread.sleep(PAUSE_MS);
            removeMonitor(picker);
        }
        report.putBoolean("uses_imported_driver", emulator.usesImportedDriver());
        if (keys != null) {
            Instrumentation.ActivityMonitor picker = standInForPicker(keys);
            press(getTargetContext().getString(R.string.keys));
            Thread.sleep(PAUSE_MS);
            removeMonitor(picker);
            if (!Arrays.equals(Files.readAllBytes(new File(keys).toPath()),
                    Files.readAllBytes(emulator.keys.toPath()))) {
                report.putString("problem", "other keys than those of the file");
            }
        }
        if (folder != null) {
            // The button asks Android for access to all files first, which only the player can give.
            File at = new File(folder);
            runOnMainSync(() -> ((MainActivity) list).browse(at.getParentFile()));
            press(at.getName());
            press(getTargetContext().getString(R.string.use_folder));
            press(getTargetContext().getString(R.string.save_log));
        }
        if (press != null) {
            for (String text : press.split(">")) {
                press(text);
            }
        }
        Thread.sleep(LIST_MS);
        Bitmap screen = Bitmap.createBitmap(SCREEN_HEIGHT, SCREEN_WIDTH, Bitmap.Config.ARGB_8888);
        runOnMainSync(() -> {
            View all = list.getWindow().getDecorView();
            all.measure(
                View.MeasureSpec.makeMeasureSpec(SCREEN_HEIGHT, View.MeasureSpec.EXACTLY),
                View.MeasureSpec.makeMeasureSpec(SCREEN_WIDTH, View.MeasureSpec.EXACTLY));
            all.layout(0, 0, SCREEN_HEIGHT, SCREEN_WIDTH);
            all.draw(new Canvas(screen));
        });
        save(screen, "list.jpg");
        return !report.containsKey("problem");
    }

    /** Has the file picker, which belongs to Android, answer with `file` at once. */
    private Instrumentation.ActivityMonitor standInForPicker(String file) {
        IntentFilter picker = IntentFilter.create(Intent.ACTION_OPEN_DOCUMENT, "*/*");
        picker.addCategory(Intent.CATEGORY_OPENABLE);
        return addMonitor(picker, new Instrumentation.ActivityResult(Activity.RESULT_OK,
            new Intent().setData(Uri.fromFile(new File(file)))), true);
    }

    /** Presses the button or the line of a list in the front window whose text starts like this. */
    private void press(String text) throws InterruptedException {
        boolean[] isPressed = {false};
        runOnMainSync(() -> {
            List<View> windows = WindowInspector.getGlobalWindowViews();
            isPressed[0] = pressIn(windows.get(windows.size() - 1), text);
        });
        if (!isPressed[0]) {
            report.putString("problem", "nothing to press: " + text);
        }
        Thread.sleep(1000);
    }

    private static boolean pressIn(View view, String text) {
        if (view instanceof ListView list) {
            for (int at = 0; at < list.getCount(); at++) {
                if (list.getItemAtPosition(at).toString().equals(text)) {
                    return list.performItemClick(null, at, list.getItemIdAtPosition(at));
                }
            }
        }
        if (view instanceof TextView label && view.isClickable()
                && label.getText().toString().startsWith(text)) {
            // A box to tick says false, although it changed.
            view.performClick();
            return true;
        }
        if (view instanceof ViewGroup group) {
            for (int at = 0; at < group.getChildCount(); at++) {
                if (pressIn(group.getChildAt(at), text)) {
                    return true;
                }
            }
        }
        return false;
    }

    private void save(Bitmap picture, String name) {
        try (OutputStream out = Files.newOutputStream(new File(pictures, name).toPath())) {
            picture.compress(Bitmap.CompressFormat.JPEG, 85, out);
        } catch (IOException e) {
            report.putString("problem", e.toString());
        }
    }

    private static long secondsSince(long start) {
        return (SystemClock.elapsedRealtime() - start) / 1000;
    }

    private void pressOnce(Session session, String[] names) throws InterruptedException {
        press(session, KeyEvent.ACTION_DOWN, names);
        Thread.sleep(200);
        press(session, KeyEvent.ACTION_UP, names);
    }

    /** The named keys of a gamepad go down or up. */
    private void press(Session session, int action, String[] names) {
        for (String name : names) {
            KeyEvent event = new KeyEvent(0, 0, action, KeyEvent.keyCodeFromString(name), 0, 0,
                0, 0, 0, InputDevice.SOURCE_GAMEPAD);
            runOnMainSync(() -> {
                pad.onKey(event);
                session.setInput(pad, touchPad);
            });
        }
    }

    /** Holds the named buttons for a moment, each with a finger of its own. */
    private void tap(String[] names) throws InterruptedException {
        MotionEvent.PointerProperties[] fingers = new MotionEvent.PointerProperties[names.length];
        MotionEvent.PointerCoords[] places = new MotionEvent.PointerCoords[names.length];
        for (int i = 0; i < names.length; i++) {
            float[] at = touchPad.centerOf(names[i]);
            fingers[i] = new MotionEvent.PointerProperties();
            fingers[i].id = i;
            places[i] = new MotionEvent.PointerCoords();
            places[i].x = at[0];
            places[i].y = at[1];
        }
        long start = SystemClock.uptimeMillis();
        for (int count = 1; count <= names.length; count++) {
            int action = count == 1 ? MotionEvent.ACTION_DOWN : MotionEvent.ACTION_POINTER_DOWN;
            touch(start, action, count, fingers, places);
            Thread.sleep(FINGER_MS);
        }
        Thread.sleep(400);
        for (int count = names.length; count >= 1; count--) {
            int action = count == 1 ? MotionEvent.ACTION_UP : MotionEvent.ACTION_POINTER_UP;
            touch(start, action, count, fingers, places);
            Thread.sleep(FINGER_MS);
        }
    }

    /** The last of `count` fingers goes down or up. */
    private void touch(long start, int action, int count, MotionEvent.PointerProperties[] fingers,
            MotionEvent.PointerCoords[] places) {
        int whose = (count - 1) << MotionEvent.ACTION_POINTER_INDEX_SHIFT;
        MotionEvent event = MotionEvent.obtain(start, SystemClock.uptimeMillis(), action | whose,
            count, fingers, places, 0, 0, 1, 1, 0, 0, InputDevice.SOURCE_TOUCHSCREEN, 0);
        runOnMainSync(() -> screen.dispatchTouchEvent(event));
        event.recycle();
    }

    @Override
    public void onFrame(ByteBuffer pixels, int width, int height, long number) {
        received++;
        guestFrame = number;
        frames.show(pixels, width, height);
        fps.onFrame(number);
    }

    @Override
    public void onEnd(boolean wasAsked, int exitCode, String lastLines) {
        report.putBoolean("was_asked", wasAsked);
        report.putInt("exit_code", exitCode);
        report.putString("last_lines", lastLines);
        ended.countDown();
    }
}
