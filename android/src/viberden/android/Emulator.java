package viberden.android;

import android.content.Context;
import android.net.LocalSocket;
import android.net.LocalSocketAddress;

import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/** Where the files of the emulator are and how its program is started. */
final class Emulator {
    /** Copied games end up here when the player has not picked a folder. */
    final File ownGames;
    final File keys;
    final File log;
    /** Icons and titles that `library-scan` leaves. */
    final File library;
    /** Socket that the running game listens on (`tools/debug-server/ctl.py` speaks the same). */
    final File control;

    private final File program;
    private final File bundledDriver;
    private final File importedDriver;
    private final File user;
    private final File sdCard;
    private final File temporary;

    Emulator(Context context) {
        File files = context.getFilesDir();
        File shared = context.getExternalFilesDir(null);
        File outside = shared != null ? shared : files;
        File libraries = new File(context.getApplicationInfo().nativeLibraryDir);
        ownGames = new File(outside, "games");
        log = new File(outside, "log.txt");
        keys = new File(files, "keys/prod.keys");
        library = new File(files, "library");
        control = new File(files, "control.sock");
        program = new File(libraries, "libviberden.so");
        bundledDriver = new File(libraries, "libturnip.so");
        importedDriver = new File(files, "driver/vulkan.so");
        user = new File(files, "user");
        sdCard = new File(files, "sd");
        temporary = context.getCacheDir();
        for (File folder : new File[] {
            ownGames, library, user, sdCard, keys.getParentFile(), importedDriver.getParentFile(),
        }) {
            folder.mkdirs();
        }
    }

    File importedDriver() {
        return importedDriver;
    }

    /** The driver the player added, or the one that came with the app. */
    File driver() {
        return importedDriver.isFile() || !bundledDriver.isFile() ? importedDriver : bundledDriver;
    }

    static boolean needsKeys(String game) {
        String name = game.toLowerCase(java.util.Locale.ROOT);
        return name.endsWith(".nsp") || name.endsWith(".xci");
    }

    ProcessBuilder scan() {
        return start(List.of("library-scan", "--keys", keys.getPath(), "--out", library.getPath()));
    }

    ProcessBuilder run(String game, int framePort, boolean docked) {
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

    /** Sends one command to the running game. Throws while nobody listens or if it says no. */
    void command(String method) throws IOException {
        try (LocalSocket socket = connect()) {
            socket.setSoTimeout(2000);
            String line = "{\"id\":1,\"method\":\"" + method + "\"}\n";
            socket.getOutputStream().write(line.getBytes(StandardCharsets.UTF_8));
            String answer = new BufferedReader(new InputStreamReader(
                socket.getInputStream(), StandardCharsets.UTF_8)).readLine();
            if (answer == null || !answer.replace(" ", "").contains("\"ok\":true")) {
                throw new IOException(method + ": " + answer);
            }
        }
    }
}
