package viberden.android;

import android.os.SystemClock;

import java.io.BufferedReader;
import java.io.EOFException;
import java.io.File;
import java.io.IOException;
import java.io.InputStreamReader;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.StandardSocketOptions;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.ServerSocketChannel;
import java.nio.channels.SocketChannel;
import java.util.ArrayDeque;
import java.util.concurrent.TimeUnit;
import java.util.function.Consumer;

/**
 * One running game: the program of the emulator, its frames and the buttons that go to it.
 *
 * The format of the frame channel is at the top of `crates/viberden-cli/src/frame_stream.rs`.
 */
final class Session {
    interface Listener {
        /** `pixels` holds `width * height` RGBA pixels and is only valid during the call. */
        void onFrame(ByteBuffer pixels, int width, int height, long guestFrame);

        /** The program ended. `lastLines` is what it said at the end. */
        void onEnd(boolean wasAsked, int exitCode, String lastLines);
    }

    private static final int HEADER_BYTES = 36;
    private static final int FRAME_MAGIC = 0x52465256; // "VRFR", little-endian
    private static final int INPUT_MAGIC = 0x4E495256; // "VRIN"
    private static final int MAX_WIDTH = 3840;
    private static final int MAX_HEIGHT = 2160;
    private static final int KEPT_LINES = 12;
    private static final long QUIT_PATIENCE_MS = 5000;
    // Numbers of Linux on ARM; `android.os.Process` names only three signals.
    private static final int SIGCONT = 18;
    private static final int SIGSTOP = 19;

    private final Emulator emulator;
    private final Listener listener;
    private final ArrayDeque<String> lastLines = new ArrayDeque<>();

    private final Object lock = new Object();
    private Process process;
    private SocketChannel channel;
    private boolean quitAsked;
    private boolean wantsPause;
    private boolean isSaving;
    private long inputVersion;
    private long buttons;
    private int leftX;
    private int leftY;
    private int rightX;
    private int rightY;

    Session(Emulator emulator, Listener listener) {
        this.emulator = emulator;
        this.listener = listener;
    }

    /** @param state what the game goes on from, or null to start it */
    void start(String game, boolean docked, File state) {
        new Thread(() -> run(game, docked, state), "session").start();
    }

    /** Buttons of both count; a stick that the gamepad leaves alone is the drawn one. */
    void setInput(Pad pad, TouchPad touchPad) {
        synchronized (lock) {
            buttons = pad.buttons() | touchPad.buttons();
            leftX = pad.leftX != 0 ? pad.leftX : touchPad.leftX();
            leftY = pad.leftY != 0 ? pad.leftY : touchPad.leftY();
            rightX = pad.rightX != 0 ? pad.rightX : touchPad.rightX();
            rightY = pad.rightY != 0 ? pad.rightY : touchPad.rightY();
            inputVersion++;
            lock.notifyAll();
        }
    }

    void setPaused(boolean paused) {
        synchronized (lock) {
            wantsPause = paused;
            lock.notifyAll();
        }
    }

    /**
     * Keeps the running game as it is now in `state`, in place of the one before. A pause and the
     * end wait for it; a game that is paused already cannot be kept. `ended` is called from another
     * thread with what went wrong, or null.
     */
    void saveState(File state, File backup, Consumer<String> ended) {
        synchronized (lock) {
            isSaving = true;
        }
        new Thread(() -> {
            String problem = null;
            try {
                emulator.saveState(state, backup);
            } catch (IOException e) {
                problem = e.getMessage();
            }
            synchronized (lock) {
                isSaving = false;
                lock.notifyAll();
            }
            ended.accept(problem);
        }, "state").start();
    }

    /** Asks the game to close; it is ended by force if it does not. */
    void quit() {
        synchronized (lock) {
            quitAsked = true;
            lock.notifyAll();
        }
    }

    private void run(String game, boolean docked, File state) {
        int exitCode = -1;
        try (ServerSocketChannel server = ServerSocketChannel.open()) {
            server.bind(new InetSocketAddress(InetAddress.getByName("127.0.0.1"), 0));
            server.configureBlocking(false);
            emulator.clearLeftovers();
            emulator.keepLog();
            Process started = emulator
                .run(game, server.socket().getLocalPort(), docked, state)
                .start();
            started.getOutputStream().close();
            synchronized (lock) {
                process = started;
            }
            Thread output = new Thread(() -> readOutput(started), "output");
            output.start();
            new Thread(() -> control(started), "control").start();
            try {
                receive(server, started);
            } catch (EOFException e) {
                // The game closed its side: the program is on its way out.
            } catch (IOException e) {
                keepLine(e.toString());
            }
            if (!started.waitFor(QUIT_PATIENCE_MS, TimeUnit.MILLISECONDS)) {
                keepLine("the emulator stopped sending frames and did not end by itself");
                started.destroyForcibly();
            }
            exitCode = started.waitFor();
            output.join(1000);
        } catch (IOException e) {
            keepLine(e.toString());
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
        boolean wasAsked;
        synchronized (lock) {
            wasAsked = quitAsked;
            process = null;
            channel = null;
            lock.notifyAll();
        }
        String lines;
        synchronized (lastLines) {
            lines = String.join("\n", lastLines);
        }
        listener.onEnd(wasAsked, exitCode, lines);
    }

    private void receive(ServerSocketChannel server, Process started)
            throws IOException, InterruptedException {
        SocketChannel connected = server.accept();
        while (connected == null) {
            if (!started.isAlive()) {
                throw new EOFException();
            }
            Thread.sleep(20);
            connected = server.accept();
        }
        try (SocketChannel frames = connected) {
            frames.configureBlocking(true);
            frames.setOption(StandardSocketOptions.TCP_NODELAY, true);
            synchronized (lock) {
                channel = frames;
                lock.notifyAll();
            }
            new Thread(() -> sendInput(frames), "input").start();
            ByteBuffer header = ByteBuffer.allocateDirect(HEADER_BYTES)
                .order(ByteOrder.LITTLE_ENDIAN);
            ByteBuffer pixels = ByteBuffer.allocateDirect(0);
            while (true) {
                fill(frames, header);
                // Every other packet of the emulator is a header alone, about things not shown here.
                if (header.getInt(0) != FRAME_MAGIC) {
                    continue;
                }
                int width = header.getInt(4);
                int height = header.getInt(8);
                if (width <= 0 || height <= 0 || width > MAX_WIDTH || height > MAX_HEIGHT) {
                    throw new IOException("frame of " + width + "x" + height);
                }
                int bytes = width * height * 4;
                if (pixels.capacity() != bytes) {
                    pixels = ByteBuffer.allocateDirect(bytes);
                }
                fill(frames, pixels);
                listener.onFrame(pixels, width, height, header.getLong(12));
            }
        }
    }

    private static void fill(SocketChannel from, ByteBuffer buffer) throws IOException {
        buffer.clear();
        while (buffer.hasRemaining()) {
            if (from.read(buffer) < 0) {
                throw new EOFException();
            }
        }
        buffer.flip();
    }

    private void sendInput(SocketChannel to) {
        ByteBuffer packet = ByteBuffer.allocateDirect(28).order(ByteOrder.LITTLE_ENDIAN);
        long sent = 0;
        try {
            while (true) {
                synchronized (lock) {
                    while (inputVersion == sent && channel == to) {
                        lock.wait();
                    }
                    if (channel != to) {
                        return;
                    }
                    sent = inputVersion;
                    packet.clear();
                    packet.putInt(INPUT_MAGIC).putLong(buttons);
                    packet.putInt(leftX).putInt(leftY).putInt(rightX).putInt(rightY).flip();
                }
                while (packet.hasRemaining()) {
                    to.write(packet);
                }
            }
        } catch (IOException e) {
            // The game went away; the thread that reads the frames reports that.
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }

    /**
     * Freezes, wakes and closes the game as asked.
     *
     * The emulator has no pause of its own (its control server says so), and the whole program
     * stopping does more: it uses neither processor nor battery while another app is in front.
     */
    private void control(Process started) {
        int pid = 0;
        boolean isPaused = false;
        long quitSince = 0;
        try {
            while (started.isAlive()) {
                boolean quits;
                boolean pauses;
                synchronized (lock) {
                    while (process == started
                            && (isSaving || !quitAsked && wantsPause == isPaused)) {
                        lock.wait();
                    }
                    if (process != started) {
                        return;
                    }
                    quits = quitAsked;
                    pauses = wantsPause && !quitAsked;
                }
                String problem = "";
                try {
                    if (pid == 0) {
                        pid = emulator.processOfGame();
                    }
                    if (pauses != isPaused) {
                        android.os.Process.sendSignal(pid, pauses ? SIGSTOP : SIGCONT);
                        isPaused = pauses;
                    }
                    if (!quits) {
                        continue;
                    }
                    emulator.command("quit");
                    if (started.waitFor(QUIT_PATIENCE_MS, TimeUnit.MILLISECONDS)) {
                        return;
                    }
                } catch (IOException e) {
                    // It does not listen before the game is loaded: asked again below.
                    problem = e.toString();
                }
                if (quits) {
                    long now = SystemClock.elapsedRealtime();
                    quitSince = quitSince == 0 ? now : quitSince;
                    if (now - quitSince >= QUIT_PATIENCE_MS) {
                        keepLine("ended by force, it did not close by itself " + problem);
                        started.destroyForcibly();
                        return;
                    }
                }
                Thread.sleep(100);
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }

    private void readOutput(Process started) {
        try (BufferedReader reader = new BufferedReader(
                new InputStreamReader(started.getInputStream()))) {
            for (String line = reader.readLine(); line != null; line = reader.readLine()) {
                keepLine(line);
            }
        } catch (IOException e) {
            keepLine(e.toString());
        }
    }

    private void keepLine(String line) {
        android.util.Log.i("VibeRden", line);
        synchronized (lastLines) {
            if (lastLines.size() == KEPT_LINES) {
                lastLines.removeFirst();
            }
            lastLines.addLast(line);
        }
    }
}
