package viberden.android;

import android.app.Activity;
import android.app.Instrumentation;
import android.app.Presentation;
import android.content.Context;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.PixelFormat;
import android.hardware.display.DisplayManager;
import android.hardware.display.VirtualDisplay;
import android.media.Image;
import android.media.ImageReader;
import android.os.Bundle;
import android.os.SystemClock;
import android.view.MotionEvent;
import android.view.View;
import android.widget.FrameLayout;

import java.io.File;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;

/**
 * Tries the app with nobody at the phone, also while its screen is locked. Leaves pictures in
 * `check/` next to the log.
 *
 * `adb shell am instrument -w -e game <path> [-e seconds 60] [-e tap_from 30] [-e docked true]
 * viberden.android/.SessionCheck` plays a game on a display that only the app sees: taps A on the
 * drawn buttons, pauses, resumes and closes it. The phone must be awake, or that display is off too.
 * Without `game` it only draws the list of games.
 */
public final class SessionCheck extends Instrumentation implements Session.Listener {
    private static final int SCREEN_WIDTH = 2340;
    private static final int SCREEN_HEIGHT = 1080;
    private static final long PICTURE_PERIOD_MS = 4000;
    /** Enough to read the titles of a few new packages. */
    private static final long LIST_MS = 8000;
    private static final long PAUSE_MS = 3000;
    /** Frames that were on their way when the pause was asked for. */
    private static final long LATE_FRAMES = 30;

    private final CountDownLatch ended = new CountDownLatch(1);
    private final Bundle report = new Bundle();
    private Bundle arguments;
    private File pictures;
    private FrameView frames;
    private TouchPad touchPad;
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
        pictures = new File(getTargetContext().getExternalFilesDir(null), "check");
        pictures.mkdirs();
        for (File old : pictures.listFiles((folder, name) -> name.endsWith(".jpg"))) {
            Files.delete(old.toPath());
        }

        if (game == null) {
            return drawList();
        }

        Session session = new Session(new Emulator(getTargetContext()), this);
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
        session.start(game, Boolean.parseBoolean(arguments.getString("docked", "false")));
        while (secondsSince(start) < seconds && ended.getCount() != 0) {
            Thread.sleep(1000);
            if (SystemClock.elapsedRealtime() - lastPicture >= PICTURE_PERIOD_MS) {
                lastPicture = SystemClock.elapsedRealtime();
                if (takePicture(screen, String.format("%03d.jpg", pictureCount))) {
                    pictureCount++;
                }
            }
            if (secondsSince(start) >= tapFrom) {
                touch(MotionEvent.ACTION_DOWN);
                Thread.sleep(400);
                touch(MotionEvent.ACTION_UP);
            }
        }
        report.putLong("frames_received", received);
        report.putLong("guest_frames", guestFrame);
        report.putInt("pictures", pictureCount);
        boolean playedOn = received > 0 && pictureCount > 0 && ended.getCount() != 0;

        session.setPaused(true);
        Thread.sleep(1000);
        long before = guestFrame;
        Thread.sleep(PAUSE_MS);
        long whilePaused = guestFrame - before;
        session.setPaused(false);
        Thread.sleep(PAUSE_MS);
        long afterResume = guestFrame - before - whilePaused;
        report.putLong("frames_while_paused", whilePaused);
        report.putLong("frames_after_resume", afterResume);

        session.quit();
        boolean hasEnded = ended.await(15, TimeUnit.SECONDS);
        report.putBoolean("closed", hasEnded);
        return playedOn && whilePaused <= LATE_FRAMES && afterResume > 0 && hasEnded
            && report.getInt("exit_code", -1) == 0;
    }

    private void show(Session session, VirtualDisplay display) {
        Context context = getTargetContext();
        frames = new FrameView(context);
        touchPad = new TouchPad(context, () -> session.setInput(touchPad.buttons(),
            touchPad.leftX(), touchPad.leftY(), touchPad.rightX(), touchPad.rightY()));
        FrameLayout root = new FrameLayout(context);
        root.addView(frames);
        root.addView(touchPad);
        Presentation window = new Presentation(context, display.getDisplay(), R.style.Game);
        window.setContentView(root);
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

    private boolean drawList() throws IOException, InterruptedException {
        Activity list = startActivitySync(new Intent(getTargetContext(), MainActivity.class)
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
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

    private void touch(int action) {
        long now = SystemClock.uptimeMillis();
        float[] at = touchPad.centerOf(Pad.A);
        MotionEvent event = MotionEvent.obtain(now, now, action, at[0], at[1], 0);
        runOnMainSync(() -> touchPad.dispatchTouchEvent(event));
        event.recycle();
    }

    @Override
    public void onFrame(ByteBuffer pixels, int width, int height, long number) {
        received++;
        guestFrame = number;
        frames.show(pixels, width, height);
    }

    @Override
    public void onEnd(boolean wasAsked, int exitCode, String lastLines) {
        report.putBoolean("was_asked", wasAsked);
        report.putInt("exit_code", exitCode);
        report.putString("last_lines", lastLines);
        ended.countDown();
    }
}
