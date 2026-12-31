#!/usr/bin/env python3
"""Builds the Android app (`target/android/viberden.apk`) without Gradle.

Needs JAVA_HOME (17 or newer), ANDROID_HOME (with a platform and build-tools) and ANDROID_NDK_HOME.
How to use it: docs/tools.md, section 10.
"""

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "android"
OUT = ROOT / "target" / "android"
TARGET = "aarch64-linux-android"
PACKAGE = "viberden.android"
MIN_API = 31
TARGET_API = 35
EXE = ".exe" if os.name == "nt" else ""


def run(*command, **options):
    command = [str(part) for part in command]
    done = subprocess.run(command, check=False, **options)
    if done.returncode != 0:
        sys.exit(f"{Path(command[0]).name} failed ({done.returncode})")


def folder_of(variable):
    value = os.environ.get(variable)
    if not value or not Path(value).is_dir():
        sys.exit(f"set {variable} to its folder (docs/tools.md, section 10)")
    return Path(value)


def newest(folder):
    found = [path for path in folder.iterdir() if path.is_dir()] if folder.is_dir() else []
    if not found:
        sys.exit(f"nothing installed in {folder}")
    number = lambda path: [int(part) for part in path.name.split("-")[-1].split(".") if part.isdigit()]
    return max(found, key=number)


def build_emulator(keep, ffmpeg):
    stripped = OUT / "libviberden.so"
    if keep and stripped.is_file():
        return stripped
    host = {"nt": "windows-x86_64"}.get(os.name, "linux-x86_64")
    tools = folder_of("ANDROID_NDK_HOME") / "toolchains/llvm/prebuilt" / host / "bin"
    clang = tools / f"{TARGET}{MIN_API}-clang{'.cmd' if os.name == 'nt' else ''}"
    environment = dict(os.environ, CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=str(clang),
                       CC_aarch64_linux_android=str(clang),
                       AR_aarch64_linux_android=str(tools / f"llvm-ar{EXE}"))
    # The variable may name the build for this computer.
    environment.pop("VIBERDEN_FFMPEG_DIR", None)
    if ffmpeg:
        environment["VIBERDEN_FFMPEG_DIR"] = str(ffmpeg.resolve())
    else:
        print("no --ffmpeg: the app will have no movies and no Opus sound")
    run("cargo", "build", "--release", "--target", TARGET, "-p", "viberden-cli",
        "--no-default-features", cwd=ROOT, env=environment)
    metadata = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
    run(tools / f"llvm-strip{EXE}", "-o", stripped, metadata / TARGET / "release" / "viberden-cli")
    return stripped


def build_app(emulator, driver, package):
    java = folder_of("JAVA_HOME") / "bin"
    sdk = folder_of("ANDROID_HOME")
    tools = newest(sdk / "build-tools")
    android_jar = newest(sdk / "platforms") / "android.jar"
    work = OUT / "work"
    shutil.rmtree(work, ignore_errors=True)
    (work / "classes").mkdir(parents=True)

    resources, unsigned = work / "resources.zip", work / "unsigned.apk"
    run(tools / f"aapt2{EXE}", "compile", "--dir", APP / "res", "-o", resources)
    count = subprocess.run(["git", "rev-list", "--count", "HEAD"], cwd=ROOT, check=True,
                           capture_output=True, text=True).stdout.strip()
    commit = subprocess.run(["git", "describe", "--always", "--dirty", "--exclude=*"], cwd=ROOT,
                            check=True, capture_output=True, text=True).stdout.strip()
    # Debug mode lets `adb shell run-as viberden.android` into the app's own folder.
    run(tools / f"aapt2{EXE}", "link", "-I", android_jar, "--manifest", APP / "AndroidManifest.xml",
        "--java", work / "java", "-o", unsigned, "--min-sdk-version", MIN_API,
        "--target-sdk-version", TARGET_API, "--version-code", count, "--version-name", commit,
        "--rename-manifest-package", package, "--rename-instrumentation-target-package", package,
        "--debug-mode", resources)

    sources = [*sorted((APP / "src").rglob("*.java")), *sorted((work / "java").rglob("*.java"))]
    run(java / f"javac{EXE}", "-source", "17", "-target", "17", "-encoding", "UTF-8", "-Xlint:all",
        "-Xlint:-options,-serial,-deprecation", "-Werror", "-classpath", android_jar,
        "-d", work / "classes", *sources)
    run(java / f"java{EXE}", "-cp", tools / "lib" / "d8.jar", "com.android.tools.r8.D8",
        "--lib", android_jar, "--min-api", MIN_API, "--output", work,
        *sorted((work / "classes").rglob("*.class")))

    with zipfile.ZipFile(unsigned, "a", zipfile.ZIP_DEFLATED) as apk:
        apk.write(work / "classes.dex", "classes.dex")
        apk.write(emulator, "lib/arm64-v8a/libviberden.so")
        if driver:
            apk.write(driver, "lib/arm64-v8a/libturnip.so")

    # The key every Android tool uses for test builds. Another key could not update an installed app.
    key = Path.home() / ".android" / "debug.keystore"
    if not key.is_file():
        key.parent.mkdir(exist_ok=True)
        run(java / f"keytool{EXE}", "-genkeypair", "-keystore", key, "-storepass", "android",
            "-alias", "androiddebugkey", "-keypass", "android", "-keyalg", "RSA", "-keysize", "2048",
            "-validity", "10000", "-dname", "CN=Android Debug,O=Android,C=US")
    apk = OUT / ("viberden.apk" if package == PACKAGE else f"{package}.apk")
    aligned = work / "aligned.apk"
    run(tools / f"zipalign{EXE}", "-f", "4", unsigned, aligned)
    run(java / f"java{EXE}", "-jar", tools / "lib" / "apksigner.jar", "sign", "--ks", key,
        "--ks-pass", "pass:android", "--out", apk, aligned)
    return apk


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--driver", type=Path, help="Turnip driver (.so) to put into the app")
    parser.add_argument("--ffmpeg", type=Path,
                        help="FFmpeg built for Android (folders include and lib), for movies and Opus")
    parser.add_argument("--keep-emulator", action="store_true",
                        help="use the emulator of the last build, when only the app changed")
    parser.add_argument("--package", default=PACKAGE,
                        help="another name gives a second app, with none of the files of the first")
    parser.add_argument("--install", action="store_true", help="install on the phone (adb in PATH)")
    options = parser.parse_args()
    if options.driver and not options.driver.is_file():
        sys.exit(f"no such driver: {options.driver}")
    if options.ffmpeg and not (options.ffmpeg / "lib" / "libavcodec.a").is_file():
        sys.exit(f"no libavcodec.a in {options.ffmpeg / 'lib'}")
    OUT.mkdir(parents=True, exist_ok=True)
    apk = build_app(build_emulator(options.keep_emulator, options.ffmpeg), options.driver, options.package)
    print(f"{apk} ({apk.stat().st_size / 1e6:.1f} MB)")
    if options.install:
        run("adb", "install", "-r", apk)


if __name__ == "__main__":
    main()
