"""pack.py <folder> <out>: pack compiled time zone files (TZif) into crates/viberden-hos/data/tzdb.bin.

<folder> has the layout of the console's own archive: binaryList.txt (one name per line, in the order the
system lists them), version.txt and the files under zoneinfo/. The headers that Vibeden's build leaves in
externals/nx_tzdb/include/nx_tzdb are accepted too. The data is the public-domain IANA database.

Output, little endian: version (16 bytes, NUL padded), u32 count, then per name in list order
u32 offset, u32 size, name (0x24 bytes, NUL padded), then the files; equal files are stored once.
"""
import re
import struct
import sys
from pathlib import Path


def read_headers(folder):
    files = {}
    for header in sorted(folder.glob("*.h")):
        text = header.read_text("utf-8")
        for m in re.finditer(r'tzdb_data\[\] = \{(.*?)\};\s*fn\("([^"]+)"', text, re.S):
            files[header.stem, m.group(2)] = bytes(int(x, 16) for x in re.findall(r"0x([0-9a-fA-F]{2})", m.group(1)))
    group = {"": "zoneinfo", "America/Argentina": "america_argentina", "America/Indiana": "america_indiana",
             "America/Kentucky": "america_kentucky", "America/North_Dakota": "america_north_dakota"}

    def get(name):
        parent, _, leaf = name.rpartition("/")
        return files[group.get(parent, parent.lower()), leaf]

    return files["base", "binaryList.txt"], files["base", "version.txt"], get


def read_folder(folder):
    return ((folder / "binaryList.txt").read_bytes(), (folder / "version.txt").read_bytes(),
            lambda name: (folder / "zoneinfo" / name).read_bytes())


def main():
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    names, version, get = (read_folder if (folder / "binaryList.txt").exists() else read_headers)(folder)
    names, version = names.decode("ascii").split(), version.strip()
    assert 0 < len(version) < 16 and all(len(n) < 0x24 for n in names) and len(set(names)) == len(names)
    index, data, seen = b"", b"", {}
    start = 16 + 4 + len(names) * (8 + 0x24)
    for name in names:
        blob = get(name)
        assert blob.startswith(b"TZif"), name
        if blob not in seen:
            seen[blob] = start + len(data)
            data += blob
        index += struct.pack("<II36s", seen[blob], len(blob), name.encode("ascii"))
    out.write_bytes(version.ljust(16, b"\0") + struct.pack("<I", len(names)) + index + data)
    print(f"{len(names)} names, {len(seen)} files, {out.stat().st_size} bytes, version {version.decode()}")


main()
