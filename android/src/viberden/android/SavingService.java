package viberden.android;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.Service;
import android.content.Intent;
import android.os.IBinder;

/**
 * Runs while the state of a game is written. Android ends an app that the player has left as soon
 * as it wants its memory, and writing a state is what makes memory short; not while this runs.
 */
public final class SavingService extends Service {
    private static final String CHANNEL = "state";
    private static final int NOTIFICATION = 1;

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        String text = getString(R.string.state_saving);
        getSystemService(NotificationManager.class).createNotificationChannel(
            new NotificationChannel(CHANNEL, text, NotificationManager.IMPORTANCE_LOW));
        startForeground(NOTIFICATION, new Notification.Builder(this, CHANNEL)
            .setSmallIcon(R.drawable.menu_save)
            .setContentTitle(text)
            .build());
        return START_NOT_STICKY;
    }

    /** Android gives it three minutes. */
    @Override
    public void onTimeout(int startId) {
        stopSelf();
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }
}
