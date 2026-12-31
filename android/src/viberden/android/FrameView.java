package viberden.android;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Rect;
import android.view.Surface;
import android.view.SurfaceHolder;
import android.view.SurfaceView;

import java.nio.ByteBuffer;

/** Shows the frames of the game, as large as fits without changing their shape. */
final class FrameView extends SurfaceView implements SurfaceHolder.Callback {
    private final Object lock = new Object();
    private static final Paint PAINT = new Paint(Paint.FILTER_BITMAP_FLAG);
    /** Two, so that the one still on its way to the screen is not written to. */
    private final Bitmap[] bitmaps = new Bitmap[2];
    private int next;
    private boolean hasSurface;

    FrameView(Context context) {
        super(context);
        getHolder().addCallback(this);
    }

    /** Called from the thread that receives the frames. */
    void show(ByteBuffer pixels, int width, int height) {
        Bitmap bitmap = bitmaps[next];
        if (bitmap == null || bitmap.getWidth() != width || bitmap.getHeight() != height) {
            bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888);
            // What the game leaves in the alpha channel is not meant for the screen.
            bitmap.setHasAlpha(false);
            bitmaps[next] = bitmap;
        }
        next = 1 - next;
        bitmap.copyPixelsFromBuffer(pixels);
        synchronized (lock) {
            Surface surface = getHolder().getSurface();
            if (!hasSurface || !surface.isValid()) {
                return;
            }
            Canvas canvas = surface.lockHardwareCanvas();
            try {
                draw(canvas, bitmap);
            } finally {
                surface.unlockCanvasAndPost(canvas);
            }
        }
    }

    private static void draw(Canvas canvas, Bitmap frame) {
        int width = Math.min(canvas.getWidth(),
            canvas.getHeight() * frame.getWidth() / frame.getHeight());
        int height = width * frame.getHeight() / frame.getWidth();
        int left = (canvas.getWidth() - width) / 2;
        int top = (canvas.getHeight() - height) / 2;
        canvas.drawColor(Color.BLACK);
        canvas.drawBitmap(frame, null, new Rect(left, top, left + width, top + height), PAINT);
    }

    @Override
    public void surfaceCreated(SurfaceHolder holder) {
        synchronized (lock) {
            hasSurface = true;
        }
    }

    @Override
    public void surfaceChanged(SurfaceHolder holder, int format, int width, int height) {}

    @Override
    public void surfaceDestroyed(SurfaceHolder holder) {
        // Waits for a frame that is being drawn: the surface is gone when this returns.
        synchronized (lock) {
            hasSurface = false;
        }
    }
}
