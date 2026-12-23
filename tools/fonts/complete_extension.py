"""complete_extension.py <in.ttf> <out.ttf>

Makes a symbol font answer for every code of the console's symbol block (U+E000..U+E1FF).

Titles look symbols up without checking for failure, so a code without a glyph crashes them. Codes
the font does not draw get a hollow box, and U+E000..U+E005 get the A, B, X, Y, L and R it draws at
U+E0A0..U+E0A5.
"""
import struct
import sys

FIRST, LAST = 0xE000, 0xE1FF
SAME_BUTTON = {0xE000 + i: 0xE0A0 + i for i in range(6)}


def read_tables(font):
    count = struct.unpack(">H", font[4:6])[0]
    tables = {}
    for i in range(count):
        tag, _, offset, length = struct.unpack(">4sIII", font[12 + 16 * i : 28 + 16 * i])
        tables[tag.decode()] = bytearray(font[offset : offset + length])
    return tables


def read_cmap(cmap):
    """Code to glyph of the Windows BMP table (format 4)."""
    for i in range(struct.unpack(">H", cmap[2:4])[0]):
        platform, encoding, at = struct.unpack(">HHI", cmap[4 + 8 * i : 12 + 8 * i])
        if (platform, encoding) == (3, 1) and struct.unpack(">H", cmap[at : at + 2])[0] == 4:
            break
    else:
        raise SystemExit("no format 4 table for the BMP")
    segments = struct.unpack(">H", cmap[at + 6 : at + 8])[0] // 2
    column = lambda pos: struct.unpack(f">{segments}H", cmap[pos : pos + 2 * segments])
    ends, starts = column(at + 14), column(at + 16 + 2 * segments)
    deltas, ranges_at = column(at + 16 + 4 * segments), at + 16 + 6 * segments
    codes = {}
    for k, skip in enumerate(column(ranges_at)):
        for code in range(starts[k], ends[k] + 1):
            glyph = code + deltas[k] & 0xFFFF
            if skip:
                pos = ranges_at + 2 * k + skip + 2 * (code - starts[k])
                glyph = struct.unpack(">H", cmap[pos : pos + 2])[0]
                glyph = glyph + deltas[k] & 0xFFFF if glyph else 0
            if glyph and code != 0xFFFF:
                codes[code] = glyph
    return codes


def write_cmap(codes):
    runs = []
    for code in sorted(codes):
        if runs and runs[-1][1] == code - 1:
            runs[-1][1] = code
        else:
            runs.append([code, code])
    runs.append([0xFFFF, 0xFFFF])
    count = len(runs)
    ends, starts, deltas, offsets, glyphs = [], [], [], [], []
    for k, (start, end) in enumerate(runs):
        ends.append(end)
        starts.append(start)
        if start == 0xFFFF:
            deltas.append(1)
            offsets.append(0)
            continue
        deltas.append(0)
        offsets.append(2 * (count - k + len(glyphs)))
        glyphs += [codes[code] for code in range(start, end + 1)]
    power = 1
    while power * 2 <= count:
        power *= 2
    body = struct.pack(">HHHH", 2 * count, 2 * power, power.bit_length() - 1, 2 * (count - power))
    body += struct.pack(f">{count}HH{count}H", *ends, 0, *starts)
    body += struct.pack(f">{count}H{count}H{len(glyphs)}H", *deltas, *offsets, *glyphs)
    table = struct.pack(">HHH", 4, 6 + len(body), 0) + body
    head = struct.pack(">HH", 0, 2)
    head += struct.pack(">HHI", 0, 3, 20) + struct.pack(">HHI", 3, 1, 20)
    return bytearray(head + table)


def hollow_box(left, bottom, right, top, stroke):
    outer = [(left, bottom), (left, top), (right, top), (right, bottom)]
    left, bottom, right, top = left + stroke, bottom + stroke, right - stroke, top - stroke
    inner = [(left, bottom), (right, bottom), (right, top), (left, top)]
    points = outer + inner
    xs, ys = zip(*points)
    glyph = struct.pack(">hhhhh", 2, min(xs), min(ys), max(xs), max(ys))
    glyph += struct.pack(">HHH", 3, 7, 0) + bytes([1] * len(points))
    for axis in (xs, ys):
        glyph += struct.pack(">8h", *(b - a for a, b in zip((0,) + axis, axis)))
    return glyph + bytes(-len(glyph) % 4)


def add_glyph(tables, glyph, like):
    """Appends `glyph` with the width of the glyph `like` and returns its index."""
    maxp, hhea, head = tables["maxp"], tables["hhea"], tables["head"]
    count, points, contours = struct.unpack(">HHH", maxp[4:10])
    metrics = struct.unpack(">H", hhea[34:36])[0]
    widths = [struct.unpack(">Hh", tables["hmtx"][4 * i : 4 * i + 4]) for i in range(metrics)]
    # Glyphs past the last full entry repeat its width and only store where they start.
    lefts = tables["hmtx"][4 * metrics :]
    for i in range(count - metrics):
        widths.append((widths[metrics - 1][0], struct.unpack(">h", lefts[2 * i : 2 * i + 2])[0]))
    width = widths[like][0]
    em = struct.unpack(">H", head[18:20])[0]
    side = min(width * 8 // 10, em * 7 // 10)
    left = (width - side) // 2
    outline = glyph(left, 0, left + side, side, em // 16)
    widths.append((width, left))
    tables["hmtx"] = bytearray(b"".join(struct.pack(">Hh", *entry) for entry in widths))
    struct.pack_into(">H", hhea, 34, count + 1)
    struct.pack_into(">HHH", maxp, 4, count + 1, max(points, 8), max(contours, 2))
    tables["glyf"] += bytes(-len(tables["glyf"]) % 4)
    start = len(tables["glyf"])
    tables["glyf"] += outline
    long_offsets = struct.unpack(">h", head[50:52])[0]
    form, unit = (">I", 1) if long_offsets else (">H", 2)
    size = struct.calcsize(form)
    struct.pack_into(form, tables["loca"], count * size, start // unit)
    tables["loca"][(count + 1) * size :] = struct.pack(form, len(tables["glyf"]) // unit)
    # The names the old table gives do not cover the new glyph.
    tables["post"] = bytearray(struct.pack(">I", 0x30000) + tables["post"][4:32])
    return count


def checksum(data):
    data = bytes(data) + bytes(-len(data) % 4)
    return sum(struct.unpack(f">{len(data) // 4}I", data)) & 0xFFFFFFFF


def write_font(tables, version):
    struct.pack_into(">I", tables["head"], 8, 0)
    count = len(tables)
    power = 1
    while power * 2 <= count:
        power *= 2
    header = struct.pack(
        ">4sHHHH", version, count, 16 * power, power.bit_length() - 1, 16 * (count - power)
    )
    offset, data = 12 + 16 * count, b""
    for tag in sorted(tables):
        table = bytes(tables[tag])
        header += struct.pack(">4sIII", tag.encode(), checksum(table), offset + len(data), len(table))
        if tag == "head":
            adjust_at = offset + len(data) + 8
        data += table + bytes(-len(table) % 4)
    font = bytearray(header + data)
    struct.pack_into(">I", font, adjust_at, 0xB1B0AFBA - checksum(font) & 0xFFFFFFFF)
    return font


def main(source, target):
    font = open(source, "rb").read()
    tables = read_tables(font)
    codes = read_cmap(tables["cmap"])
    box = add_glyph(tables, hollow_box, codes[0xE0A0])
    drawn = len(codes)
    for code in range(FIRST, LAST + 1):
        codes.setdefault(code, codes.get(SAME_BUTTON.get(code), box))
    tables["cmap"] = write_cmap(codes)
    tables.pop("DSIG", None)
    open(target, "wb").write(write_font(tables, font[:4]))
    print(f"{target}: {drawn} codes drawn, {len(codes) - drawn} added")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
