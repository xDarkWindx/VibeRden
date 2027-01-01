package viberden.android;

import android.content.Context;
import android.net.LocalSocket;
import android.net.LocalSocketAddress;

import org.json.JSONException;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.DataInputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.zip.ZipEntry;
import java.util.zip.ZipException;
import java.util.zip.ZipFile;

/** Where the files of the emulator are and how its program is started. */
final class Emulator {
    /** Copied games end up here when the player has not picked a folder. */
    final File ownGames;
    final File keys;
    final File log;
    /** That of the game before, which says why somebody had to open it again. */
    final File previousLog;
    /** Icons and titles that `library-scan` leaves. */
    final File library;
    /** Socket that the running game listens on (`tools/debug-server/ctl.py` speaks the same). */
    final File control;

    private final File program;
    private final File bundledDriver;
    private final File importedDriver;
    private final File user;
    private final File sdCard;
    private final File states;
    private final File temporary;

    Emulator(Context context) {
        File files = context.getFilesDir();
        File shared = context.getExternalFilesDir(null);
        File outside = shared != null ? shared : files;
        File libraries = new File(context.getApplicationInfo().nativeLibraryDir);
        ownGames = new File(outside, "games");
        log = new File(outside, "log.txt");
        previousLog = new File(outside, "log-previous.txt");
        keys = new File(files, "keys/prod.keys");
        library = new File(files, "library");
        control = new File(files, "control.sock");
        program = new File(libraries, "libviberden.so");
        bundledDriver = new File(libraries, "libturnip.so");
        importedDriver = new File(files, "driver/vulkan.so");
        user = new File(files, "user");
        sdCard = new File(files, "sd");
        states = new File(files, "states");
        temporary = context.getCacheDir();
        for (File folder : new File[] {
            ownGames, library, user, sdCard, keys.getParentFile(), importedDriver.getParentFile(),
        }) {
            folder.mkdirs();
        }
    }

    /** The driver the player added, or the one that came with the app. */
    File driver() {
        return usesImportedDriver() || !bundledDriver.isFile() ? importedDriver : bundledDriver;
    }

    boolean usesImportedDriver() {
        return isLibrary(importedDriver);
    }

    boolean hasBundledDriver() {
        return bundledDriver.isFile();
    }

    void removeImportedDriver() throws IOException {
        Files.deleteIfExists(importedDriver.toPath());
    }

    /**
     * Takes the driver in `from`: the library itself, or the package that Turnip drivers come in,
     * where `meta.json` names it. False, and nothing changes, if there is none in it.
     */
    boolean importDriver(InputStream from) throws IOException {
        File given = new File(temporary, "driver.given");
        File library = new File(importedDriver.getPath() + ".part");
        try {
            Files.copy(from, given.toPath(), StandardCopyOption.REPLACE_EXISTING);
            if (isLibrary(given)) {
                Files.copy(given.toPath(), library.toPath(), StandardCopyOption.REPLACE_EXISTING);
            } else if (!unpackDriver(given, library)) {
                return false;
            }
            Files.move(library.toPath(), importedDriver.toPath(),
                StandardCopyOption.REPLACE_EXISTING);
            return true;
        } finally {
            Files.deleteIfExists(given.toPath());
            Files.deleteIfExists(library.toPath());
        }
    }

    private static boolean unpackDriver(File given, File library) throws IOException {
        try (ZipFile driver = new ZipFile(given)) {
            ZipEntry about = driver.getEntry("meta.json");
            if (about == null) {
                return false;
            }
            String name;
            try (InputStream in = driver.getInputStream(about)) {
                name = new JSONObject(new String(in.readAllBytes(), StandardCharsets.UTF_8))
                    .getString("libraryName");
            }
            ZipEntry entry = driver.getEntry(name);
            if (entry == null) {
                return false;
            }
            try (InputStream in = driver.getInputStream(entry)) {
                Files.copy(in, library.toPath(), StandardCopyOption.REPLACE_EXISTING);
            }
            return isLibrary(library);
        } catch (ZipException | JSONException e) {
            android.util.Log.w("VibeRden", "no driver in the file", e);
            return false;
        }
    }

    /** Whether the file is an ELF library for 64-bit ARM. */
    private static boolean isLibrary(File file) {
        byte[] start = new byte[20];
        try (DataInputStream in = new DataInputStream(new FileInputStream(file))) {
            in.readFully(start);
        } catch (IOException e) {
            return false;
        }
        return start[0] == 0x7F && start[1] == 'E' && start[2] == 'L' && start[3] == 'F'
            && start[4] == 2 && (start[18] & 0xFF) == 183 && start[19] == 0;
    }

    /** Keeps the log of the last game beside the one that starts now. */
    void keepLog() throws IOException {
        if (log.isFile()) {
            Files.move(log.toPath(), previousLog.toPath(), StandardCopyOption.REPLACE_EXISTING);
        }
    }

    static boolean needsKeys(String game) {
        String name = game.toLowerCase(java.util.Locale.ROOT);
        return name.endsWith(".nsp") || name.endsWith(".xci");
    }

    ProcessBuilder scan() {
        return start(List.of("library-scan", "--keys", keys.getPath(), "--out", library.getPath()));
    }

    /** Where the state of this game is kept. */
    File stateOf(String game) {
        return new File(states, new File(game).getName() + ".vrstate");
    }

    /** @param state what the game goes on from, or null to start it */
    ProcessBuilder run(String game, int framePort, boolean docked, File state) {
        List<String> arguments = new ArrayList<>(List.of("run", game));
        if (needsKeys(game)) {
            arguments.addAll(List.of("--keys", keys.getPath()));
        }
        arguments.addAll(List.of(
            "--cpu", "nce",
            "--policy", "cpu_threading=multicore",
            "--perf-preset", "fast",
            docked ? "--docked" : "--handheld",
            "--sd-dir", sdCard.getPath(),
            "--frame-tcp", "127.0.0.1:" + framePort,
            "--control-pipe", control.getPath(),
            "--log-file", log.getPath()));
        if (state != null) {
            arguments.addAll(List.of("--load-state", state.getPath()));
        }
        return start(arguments);
    }

    private ProcessBuilder start(List<String> arguments) {
        List<String> command = new ArrayList<>(List.of(program.getPath()));
        command.addAll(arguments);
        ProcessBuilder builder = new ProcessBuilder(command);
        Map<String, String> environment = builder.environment();
        environment.put("HOME", user.getPath());
        environment.put("VIBERDEN_USER_DIR", user.getPath());
        environment.put("TMPDIR", temporary.getPath());
        environment.put("VIBERDEN_VULKAN_DRIVER", driver().getPath());
        return builder.directory(user).redirectErrorStream(true);
    }

    private LocalSocket connect() throws IOException {
        LocalSocket socket = new LocalSocket();
        try {
            socket.connect(new LocalSocketAddress(
                control.getPath(), LocalSocketAddress.Namespace.FILESYSTEM));
            return socket;
        } catch (IOException e) {
            socket.close();
            throw e;
        }
    }

    /** Number of the process that listens. Throws while nobody does. */
    int processOfGame() throws IOException {
        try (LocalSocket socket = connect()) {
            return socket.getPeerCredentials().getPid();
        }
    }

    /**
     * Ends the game that an app closed by force left behind, frozen or running, and frees the name
     * of its socket: the program does not start while that file is there.
     */
    void clearLeftovers() throws IOException {
        try {
            int pid = processOfGame();
            android.util.Log.w("VibeRden", "ending the game left behind, process " + pid);
            android.os.Process.killProcess(pid);
        } catch (IOException e) {
            // Nobody listens: at most the file is left.
        }
        Files.deleteIfExists(control.toPath());
    }

    /** Sends one command to the running game. Throws while nobody listens or if it says no. */
    void command(String method) throws IOException {
        command(method, "", 2000);
    }

    /** Keeps the running game as it is now, in place of the state before. Ends when it is written. */
    void saveState(File state) throws IOException {
        Files.createDirectories(states.toPath());
        String path = JSONObject.quote(state.getPath());
        command("save_state", ",\"params\":{\"path\":" + path + "}", 60_000);
    }

    private void command(String method, String more, int patienceMs) throws IOException {
        try (LocalSocket socket = connect()) {
            socket.setSoTimeout(patienceMs);
            String line = "{\"id\":1,\"method\":\"" + method + "\"" + more + "}\n";
            socket.getOutputStream().write(line.getBytes(StandardCharsets.UTF_8));
            String answer = new BufferedReader(new InputStreamReader(
                socket.getInputStream(), StandardCharsets.UTF_8)).readLine();
            if (answer == null) {
                throw new IOException(method + ": no answer");
            }
            JSONObject said = new JSONObject(answer);
            if (!said.optBoolean("ok")) {
                JSONObject error = said.optJSONObject("error");
                throw new IOException(error == null ? answer : error.optString("message", answer));
            }
        } catch (JSONException e) {
            throw new IOException(method + ": " + e.getMessage());
        }
    }
}
