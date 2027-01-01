package viberden.android;

import android.app.Activity;
import android.app.ActivityManager;
import android.app.AlertDialog;
import android.app.ApplicationExitInfo;
import android.content.ContentValues;
import android.content.Intent;
import android.content.SharedPreferences;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.os.storage.StorageManager;
import android.os.storage.StorageVolume;
import android.provider.MediaStore;
import android.provider.Settings;
import android.text.TextUtils;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.BaseAdapter;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.FrameLayout;
import android.widget.GridView;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** The list of games, and what the emulator needs before the first one runs. */
public final class MainActivity extends Activity {
    private static final int PICK_KEYS = 1;
    private static final int PICK_DRIVER = 2;
    private static final int ALLOW_FILES = 3;
    private static final String FOLDER = "games_folder";
    private static final String DOCKED = "docked";

    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final GameAdapter games = new GameAdapter();
    private Emulator emulator;
    private SharedPreferences settings;
    private Button keys;
    private Button driver;
    private CheckBox fps;
    private TextView message;

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        emulator = new Emulator(this);
        settings = getSharedPreferences("settings", MODE_PRIVATE);

        TextView name = new TextView(this);
        name.setText(R.string.app_name);
        name.setTextSize(24);
        name.setTextColor(getColor(R.color.text));
        CheckBox docked = new CheckBox(this);
        docked.setText(R.string.docked);
        docked.setChecked(settings.getBoolean(DOCKED, false));
        docked.setOnCheckedChangeListener((view, isChecked) ->
            settings.edit().putBoolean(DOCKED, isChecked).apply());
        fps = new CheckBox(this);
        fps.setText(R.string.show_fps);
        fps.setOnCheckedChangeListener((view, isChecked) -> FpsView.setWanted(this, isChecked));
        LinearLayout top = row(name, button(getString(R.string.save_log), this::saveLog));
        LinearLayout options = row(docked, fps);

        Button folder = button(getString(R.string.games_folder), this::pickFolder);
        keys = button("", () -> pickFile(PICK_KEYS));
        driver = button("", this::pickDriver);
        LinearLayout setup = row(folder, keys, driver);
        setup.setPadding(0, dp(8), 0, dp(12));

        GridView grid = new GridView(this);
        grid.setNumColumns(GridView.AUTO_FIT);
        grid.setColumnWidth(dp(150));
        grid.setStretchMode(GridView.STRETCH_COLUMN_WIDTH);
        grid.setHorizontalSpacing(dp(12));
        grid.setVerticalSpacing(dp(12));
        grid.setAdapter(games);
        grid.setOnItemClickListener((parent, view, at, id) -> play(games.getItem(at)));
        message = new TextView(this);
        message.setGravity(Gravity.CENTER);
        message.setTextColor(getColor(R.color.text_dim));
        FrameLayout list = new FrameLayout(this);
        list.addView(grid);
        list.addView(message, new FrameLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT,
            Gravity.CENTER));

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.addView(top);
        root.addView(options);
        root.addView(setup);
        root.addView(list, new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, 0, 1));
        int margin = dp(16);
        root.setOnApplyWindowInsetsListener((view, insets) -> {
            android.graphics.Insets bars = insets.getInsets(
                android.view.WindowInsets.Type.systemBars()
                    | android.view.WindowInsets.Type.displayCutout());
            view.setPadding(margin + bars.left, margin + bars.top,
                margin + bars.right, bars.bottom);
            return android.view.WindowInsets.CONSUMED;
        });
        getWindow().setDecorFitsSystemWindows(false);
        setContentView(root);
    }

    @Override
    protected void onResume() {
        super.onResume();
        // The player may have changed it in a game.
        fps.setChecked(FpsView.isWanted(this));
        refresh();
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        worker.shutdown();
    }

    private List<File> folders() {
        List<File> folders = new ArrayList<>(List.of(emulator.ownGames));
        String picked = settings.getString(FOLDER, null);
        if (picked != null) {
            folders.add(new File(picked));
        }
        return folders;
    }

    private void refresh() {
        showSetup(keys, R.string.keys, emulator.keys.isFile());
        showSetup(driver, R.string.driver, emulator.driver().isFile());
        message.setText(R.string.scanning);
        message.setVisibility(games.isEmpty() ? View.VISIBLE : View.GONE);
        List<File> folders = folders();
        Library library = new Library(emulator);
        worker.execute(() -> {
            String problem;
            List<Library.Game> found = List.of();
            try {
                show(library.games(folders), "");
                problem = library.scan(folders);
                found = library.games(folders);
            } catch (IOException e) {
                problem = e.toString();
            } catch (InterruptedException e) {
                return;
            }
            show(found, problem);
        });
    }

    private void show(List<Library.Game> found, String problem) {
        runOnUiThread(() -> {
            games.set(found);
            message.setText(getString(R.string.empty, emulator.ownGames.getPath()));
            message.setVisibility(found.isEmpty() ? View.VISIBLE : View.GONE);
            if (!problem.isEmpty()) {
                tell(getString(R.string.scan_failed, problem));
            }
        });
    }

    private void showSetup(Button button, int name, boolean isThere) {
        button.setText(isThere ? getString(name) : getString(R.string.missing, getString(name)));
    }

    private void play(Library.Game game) {
        if (Emulator.needsKeys(game.path()) && !emulator.keys.isFile()) {
            tell(getString(R.string.needs_keys));
        } else if (!emulator.driver().isFile()) {
            tell(getString(R.string.needs_driver));
        } else {
            startActivity(GameActivity.open(this, game.path(), settings.getBoolean(DOCKED, false)));
        }
    }

    private void pickFolder() {
        if (Environment.isExternalStorageManager()) {
            String picked = settings.getString(FOLDER, null);
            browse(picked != null && new File(picked).isDirectory()
                ? new File(picked)
                : Environment.getExternalStorageDirectory());
        } else {
            startActivityForResult(
                new Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION,
                    Uri.fromParts("package", getPackageName(), null)),
                ALLOW_FILES);
        }
    }

    /**
     * Shows the folders in `at`, or the phone's storage and its cards for null. The picker of Android
     * refuses the download folder, which is where games copied to a phone usually are.
     */
    void browse(File at) {
        List<File> volumes = new ArrayList<>();
        List<String> names = new ArrayList<>();
        for (StorageVolume volume : getSystemService(StorageManager.class).getStorageVolumes()) {
            if (volume.getDirectory() != null) {
                volumes.add(volume.getDirectory());
                names.add(volume.getDescription(this));
            }
        }
        List<File> folders = volumes;
        AlertDialog.Builder dialog = new AlertDialog.Builder(this)
            .setNegativeButton(android.R.string.cancel, null);
        if (at == null) {
            dialog.setTitle(R.string.games_folder);
        } else {
            folders = new ArrayList<>();
            folders.add(volumes.contains(at) ? null : at.getParentFile());
            File[] inside = at.listFiles(file -> file.isDirectory() && !file.isHidden());
            if (inside != null) {
                Arrays.sort(inside,
                    (a, b) -> a.getName().compareToIgnoreCase(b.getName()));
                folders.addAll(Arrays.asList(inside));
            }
            names.clear();
            names.add("..");
            for (File folder : folders.subList(1, folders.size())) {
                names.add(folder.getName());
            }
            dialog.setTitle(at.getPath())
                .setPositiveButton(R.string.use_folder, (view, which) -> {
                    settings.edit().putString(FOLDER, at.getPath()).apply();
                    refresh();
                });
        }
        List<File> shown = folders;
        dialog.setItems(names.toArray(new String[0]), (view, which) -> browse(shown.get(which)))
            .show();
    }

    private void pickDriver() {
        if (!emulator.hasBundledDriver()) {
            pickFile(PICK_DRIVER);
            return;
        }
        String[] choices = {getString(R.string.driver_of_app), getString(R.string.driver_of_file)};
        new AlertDialog.Builder(this)
            .setTitle(R.string.driver)
            .setSingleChoiceItems(choices, emulator.usesImportedDriver() ? 1 : 0,
                (dialog, which) -> {
                    dialog.dismiss();
                    if (which == 1) {
                        pickFile(PICK_DRIVER);
                        return;
                    }
                    try {
                        emulator.removeImportedDriver();
                    } catch (IOException e) {
                        tell(e.toString());
                    }
                })
            .setNegativeButton(android.R.string.cancel, null)
            .show();
    }

    private void pickFile(int request) {
        startActivityForResult(
            new Intent(Intent.ACTION_OPEN_DOCUMENT)
                .addCategory(Intent.CATEGORY_OPENABLE)
                .setType("*/*"),
            request);
    }

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        if (request == ALLOW_FILES) {
            if (Environment.isExternalStorageManager()) {
                pickFolder();
            }
            return;
        }
        Uri picked = result == RESULT_OK && data != null ? data.getData() : null;
        if (picked == null) {
            return;
        }
        switch (request) {
            case PICK_KEYS -> take(picked, R.string.keys, this::takeKeys);
            case PICK_DRIVER -> take(picked, R.string.driver, emulator::importDriver);
            default -> throw new IllegalStateException("request " + request);
        }
    }

    /** What to do with a file the player picked. False if it is not what was asked for. */
    private interface Taker {
        boolean take(InputStream file) throws IOException;
    }

    private boolean takeKeys(InputStream file) throws IOException {
        File part = new File(emulator.keys.getPath() + ".part");
        Files.copy(file, part.toPath(), StandardCopyOption.REPLACE_EXISTING);
        String text = new String(Files.readAllBytes(part.toPath()), StandardCharsets.ISO_8859_1);
        if (!text.contains("header_key")) {
            Files.delete(part.toPath());
            return false;
        }
        Files.move(part.toPath(), emulator.keys.toPath(), StandardCopyOption.REPLACE_EXISTING);
        return true;
    }

    private void take(Uri from, int name, Taker taker) {
        worker.execute(() -> {
            String said;
            try (InputStream in = getContentResolver().openInputStream(from)) {
                said = getString(taker.take(in) ? R.string.imported : R.string.wrong_file,
                    getString(name));
            } catch (IOException e) {
                said = getString(R.string.import_failed, e.toString());
            }
            String text = said;
            runOnUiThread(() -> {
                tell(text);
                refresh();
            });
        });
    }

    /**
     * Leaves what happened in the last game in the download folder: file managers do not reach the
     * folder of the app. The messages that Android kept say why a program crashed.
     */
    private void saveLog() {
        worker.execute(() -> {
            String said;
            ContentValues file = new ContentValues();
            file.put(MediaStore.Downloads.DISPLAY_NAME, "viberden-log.txt");
            file.put(MediaStore.Downloads.MIME_TYPE, "text/plain");
            try (OutputStream out = getContentResolver().openOutputStream(Objects.requireNonNull(
                    getContentResolver().insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, file)))) {
                String phone = String.format(Locale.ROOT, "%s %s (%s), Android %s, app %s\n",
                    Build.MANUFACTURER, Build.MODEL, Build.SOC_MODEL, Build.VERSION.RELEASE,
                    getPackageManager().getPackageInfo(getPackageName(), 0).versionName);
                out.write(phone.getBytes(StandardCharsets.UTF_8));
                for (File log : new File[] {emulator.previousLog, emulator.log}) {
                    if (log.isFile()) {
                        out.write(("== " + log.getName() + "\n").getBytes(StandardCharsets.UTF_8));
                        Files.copy(log.toPath(), out);
                    }
                }
                out.write(endsOfApp().getBytes(StandardCharsets.UTF_8));
                Process messages = new ProcessBuilder("logcat", "-d", "VibeRden:V", "*:E")
                    .redirectErrorStream(true)
                    .start();
                messages.getInputStream().transferTo(out);
                said = getString(R.string.log_saved);
            } catch (IOException | android.content.pm.PackageManager.NameNotFoundException
                    | RuntimeException e) {
                said = getString(R.string.import_failed, e.toString());
            }
            String text = said;
            runOnUiThread(() -> tell(text));
        });
    }

    /**
     * How the last runs of the app ended, by Android's account. A game that ends with the app leaves
     * a log that just stops.
     */
    private String endsOfApp() {
        StringBuilder lines = new StringBuilder("== app\n");
        for (ApplicationExitInfo end : getSystemService(ActivityManager.class)
                .getHistoricalProcessExitReasons(null, 0, 5)) {
            lines.append(String.format(Locale.ROOT,
                "ended %tFT%<tT reason=%d status=%d importance=%d pss_mib=%d %s\n",
                end.getTimestamp(), end.getReason(), end.getStatus(), end.getImportance(),
                end.getPss() / 1024, end.getDescription()));
        }
        return lines.toString();
    }

    private void tell(String text) {
        Toast.makeText(this, text, Toast.LENGTH_LONG).show();
    }

    private int dp(int value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }

    /** The first view takes the space that the others leave. */
    private LinearLayout row(View... views) {
        LinearLayout row = new LinearLayout(this);
        row.setGravity(Gravity.CENTER_VERTICAL);
        for (View view : views) {
            row.addView(view, new LinearLayout.LayoutParams(
                view == views[0] ? 0 : ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT, view == views[0] ? 1 : 0));
        }
        return row;
    }

    private Button button(String text, Runnable action) {
        Button button = new Button(this);
        button.setText(text);
        button.setAllCaps(false);
        button.setOnClickListener(view -> action.run());
        return button;
    }

    private final class GameAdapter extends BaseAdapter {
        private final Map<String, Bitmap> icons = new HashMap<>();
        private List<Library.Game> games = List.of();

        void set(List<Library.Game> games) {
            this.games = games;
            notifyDataSetChanged();
        }

        @Override
        public int getCount() {
            return games.size();
        }

        @Override
        public Library.Game getItem(int at) {
            return games.get(at);
        }

        @Override
        public long getItemId(int at) {
            return at;
        }

        @Override
        public View getView(int at, View old, ViewGroup parent) {
            LinearLayout card = old instanceof LinearLayout ? (LinearLayout) old : newCard();
            Library.Game game = getItem(at);
            ((ImageView) card.getChildAt(0)).setImageBitmap(icon(game.icon()));
            ((TextView) card.getChildAt(1)).setText(game.title());
            String about = game.isSwitch2() ? getString(R.string.switch2) + " " : "";
            ((TextView) card.getChildAt(2)).setText(about + game.version());
            return card;
        }

        private Bitmap icon(File file) {
            return icons.computeIfAbsent(file.getPath(), BitmapFactory::decodeFile);
        }

        private LinearLayout newCard() {
            LinearLayout card = new LinearLayout(MainActivity.this);
            card.setOrientation(LinearLayout.VERTICAL);
            GradientDrawable back = new GradientDrawable();
            back.setColor(getColor(R.color.card));
            back.setCornerRadius(dp(10));
            card.setBackground(back);
            card.setClipToOutline(true);
            ImageView icon = new ImageView(MainActivity.this);
            icon.setScaleType(ImageView.ScaleType.CENTER_CROP);
            card.addView(icon, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(150)));
            card.addView(line(15, R.color.text, dp(8)));
            card.addView(line(12, R.color.text_dim, dp(2)));
            card.setPadding(0, 0, 0, dp(8));
            return card;
        }

        private TextView line(int size, int color, int above) {
            TextView line = new TextView(MainActivity.this);
            line.setTextSize(size);
            line.setTextColor(getColor(color));
            line.setMaxLines(1);
            line.setEllipsize(TextUtils.TruncateAt.END);
            line.setPadding(dp(10), above, dp(10), 0);
            return line;
        }
    }
}
