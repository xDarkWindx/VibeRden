package viberden.android;

import android.app.AlertDialog;
import android.content.Context;
import android.content.SharedPreferences;
import android.widget.Toast;

import java.io.File;
import java.text.DateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.function.Consumer;

/**
 * The states of one game: the numbered places that the player saves into, and the backup of what the
 * last save replaced, which can only be loaded.
 */
final class States {
    private static final String PLACES = "state_places";
    private static final int USUAL_PLACES = 3;
    private static final int MOST_PLACES = 9;

    private final Context context;
    private final File folder;

    States(Context context, String game) {
        this.context = context;
        folder = new File(new File(context.getFilesDir(), "states"), new File(game).getName());
    }

    private File place(int number) {
        return new File(folder, number + ".vrstate");
    }

    /** Where the state goes that a save replaces. */
    File backup() {
        return new File(folder, "backup.vrstate");
    }

    /** What `SessionCheck` saves and loads, apart from what the player has. */
    File ofCheck() {
        return new File(folder, "check.vrstate");
    }

    /** What the player reads about what there is to load. */
    String describe() {
        long newest = 0;
        for (File file : toLoad()) {
            newest = Math.max(newest, file.lastModified());
        }
        return newest == 0 ? context.getString(R.string.state_none)
            : context.getString(R.string.state_of, when(newest));
    }

    /** All that can be loaded, in the order that the player chooses from. */
    List<File> toLoad() {
        List<File> files = new ArrayList<>();
        for (int number = 1; number <= places(); number++) {
            files.add(place(number));
        }
        files.add(backup());
        files.removeIf(file -> !file.isFile());
        return files;
    }

    /** Asks the player where to save. `changed` is called when they delete one instead. */
    void chooseToSave(Consumer<File> chosen, Runnable changed) {
        List<File> files = new ArrayList<>();
        for (int number = 1; number <= places(); number++) {
            files.add(place(number));
        }
        show(choose(R.string.state_save, files, chosen)
            .setNeutralButton(context.getString(R.string.state_places, places()),
                (dialog, which) -> choosePlaces(() -> chooseToSave(chosen, changed))),
            files, changed);
    }

    /** Asks the player what to load. `changed` is called when they delete one instead. */
    void chooseToLoad(Consumer<File> chosen, Runnable changed) {
        List<File> files = toLoad();
        show(choose(R.string.state_load, files, chosen), files, changed);
    }

    /** A long press on one of the `files` offers to delete it. */
    private void show(AlertDialog.Builder question, List<File> files, Runnable changed) {
        AlertDialog dialog = question.show();
        dialog.getListView().setOnItemLongClickListener((list, line, at, id) -> {
            if (files.get(at).isFile()) {
                dialog.dismiss();
                askToDelete(files.get(at), changed);
            }
            return true;
        });
    }

    private void askToDelete(File file, Runnable changed) {
        new AlertDialog.Builder(context)
            .setTitle(R.string.state_delete)
            .setMessage(describe(file))
            .setNegativeButton(R.string.cancel, null)
            .setPositiveButton(R.string.delete, (dialog, which) -> {
                int said = file.delete() ? R.string.state_deleted : R.string.state_not_deleted;
                Toast.makeText(context, said, Toast.LENGTH_SHORT).show();
                changed.run();
            })
            .show();
    }

    private AlertDialog.Builder choose(int title, List<File> files, Consumer<File> chosen) {
        CharSequence[] names = new CharSequence[files.size()];
        for (int at = 0; at < names.length; at++) {
            names[at] = describe(files.get(at));
        }
        return new AlertDialog.Builder(context)
            .setTitle(title)
            .setItems(names, (dialog, which) -> chosen.accept(files.get(which)))
            .setNegativeButton(R.string.cancel, null);
    }

    private CharSequence describe(File file) {
        String when = file.isFile() ? when(file.lastModified())
            : context.getString(R.string.state_empty);
        if (file.equals(backup())) {
            return SideMenu.withNote(context, context.getString(R.string.state_backup),
                context.getString(R.string.state_backup_of, when), SideMenu.NOTE_SIZE);
        }
        String number = file.getName().substring(0, file.getName().indexOf('.'));
        return SideMenu.withNote(context, context.getString(R.string.state_place, number), when,
            SideMenu.NOTE_SIZE);
    }

    private static String when(long time) {
        return DateFormat.getDateTimeInstance(DateFormat.SHORT, DateFormat.SHORT)
            .format(new Date(time));
    }

    /** What is in the places past this number stays there until the player wants them again. */
    private void choosePlaces(Runnable chosen) {
        String[] numbers = new String[MOST_PLACES];
        for (int at = 0; at < numbers.length; at++) {
            numbers[at] = String.valueOf(at + 1);
        }
        new AlertDialog.Builder(context)
            .setTitle(R.string.state_how_many)
            .setSingleChoiceItems(numbers, places() - 1, (dialog, which) -> {
                settings().edit().putInt(PLACES, which + 1).apply();
                dialog.dismiss();
                chosen.run();
            })
            .show();
    }

    private int places() {
        return settings().getInt(PLACES, USUAL_PLACES);
    }

    private SharedPreferences settings() {
        return context.getSharedPreferences("settings", Context.MODE_PRIVATE);
    }
}
