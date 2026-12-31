package viberden.android;

import org.json.JSONException;
import org.json.JSONObject;

import java.io.File;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/** Finds the games in the player's folders; titles and icons come from `viberden-cli library-scan`. */
final class Library {
    /** `icon` may not exist. */
    record Game(String path, String title, String version, boolean isSwitch2, File icon) {}

    private record Known(long size, String titleId, String platform, String version) {}

    private static final int MAX_DEPTH = 3;
    /** Programs have these bits clear in their ID; updates and extra content do not. */
    private static final long NOT_A_PROGRAM = 0xFFF;

    private final Emulator emulator;

    Library(Emulator emulator) {
        this.emulator = emulator;
    }

    List<Game> games(List<File> folders) throws IOException {
        List<File> files = new ArrayList<>();
        for (File folder : folders) {
            collect(folder, 0, files);
        }
        Map<String, Known> known = readIndex();
        List<Game> games = new ArrayList<>();
        for (File file : files) {
            Game game = describe(file, known.get(file.getPath()));
            if (game != null) {
                games.add(game);
            }
        }
        games.sort(Comparator.comparing(game -> game.title().toLowerCase(Locale.ROOT)));
        return games;
    }

    /** Reads the packages that no earlier scan saw. Returns what went wrong, or an empty string. */
    String scan(List<File> folders) throws IOException, InterruptedException {
        List<File> files = new ArrayList<>();
        for (File folder : folders) {
            collect(folder, 0, files);
        }
        Map<String, Known> known = readIndex();
        StringBuilder unread = new StringBuilder();
        for (File file : files) {
            Known seen = known.get(file.getPath());
            if (Emulator.needsKeys(file.getPath())
                    && (seen == null || seen.size() != file.length())) {
                unread.append(file.getPath()).append('\n');
            }
        }
        if (unread.length() == 0 || !emulator.keys.isFile()) {
            return "";
        }
        Process scan = emulator.scan().start();
        try (OutputStream paths = scan.getOutputStream()) {
            paths.write(unread.toString().getBytes(StandardCharsets.UTF_8));
        }
        String said = new String(scan.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
        int exitCode = scan.waitFor();
        android.util.Log.i("VibeRden", "library-scan: exit " + exitCode + " " + said);
        return exitCode == 0 ? "" : said.trim() + " (" + exitCode + ")";
    }

    private static void collect(File folder, int depth, List<File> into) {
        File[] entries = folder.listFiles();
        if (entries == null) {
            return;
        }
        for (File entry : entries) {
            String name = entry.getName().toLowerCase(Locale.ROOT);
            if (entry.isDirectory()) {
                if (depth < MAX_DEPTH) {
                    collect(entry, depth + 1, into);
                }
            } else if (name.endsWith(".nsp") || name.endsWith(".xci") || name.endsWith(".nro")) {
                into.add(entry);
            }
        }
    }

    /** Null for an update or extra content, which does not start by itself. */
    private Game describe(File file, Known known) {
        String name = file.getName();
        String title = name.substring(0, name.lastIndexOf('.'));
        if (known == null || known.titleId().isEmpty()) {
            return new Game(file.getPath(), title, "", false, new File(""));
        }
        if ((Long.parseUnsignedLong(known.titleId(), 16) & NOT_A_PROGRAM) != 0) {
            return null;
        }
        File data = new File(emulator.library,
            "library-metadata/" + known.titleId() + "/metadata.json");
        try {
            String text = new String(Files.readAllBytes(data.toPath()), StandardCharsets.UTF_8);
            title = new JSONObject(text).optString("title", title);
        } catch (IOException | JSONException e) {
            android.util.Log.w("VibeRden", "no title for " + file, e);
        }
        return new Game(file.getPath(), title, known.version(),
            known.platform().equals("switch2"),
            new File(emulator.library, "media/" + known.titleId() + "/icon.jpg"));
    }

    /** By path. The format is that of `PackageIndexEntry` (`crates/viberden-theme`). */
    private Map<String, Known> readIndex() throws IOException {
        Map<String, Known> index = new HashMap<>();
        File file = new File(emulator.library, "index.tsv");
        if (!file.isFile()) {
            return index;
        }
        for (String line : Files.readAllLines(file.toPath())) {
            String[] fields = line.split("\t", 5);
            if (fields.length != 5) {
                continue;
            }
            try {
                index.put(fields[4],
                    new Known(Long.parseLong(fields[0]), fields[1], fields[2], fields[3]));
            } catch (NumberFormatException e) {
                android.util.Log.w("VibeRden", "unreadable line in " + file + ": " + line);
            }
        }
        return index;
    }
}
