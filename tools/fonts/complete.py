"""complete.py extension|text <in.ttf> <out.ttf>

Makes a free font answer for codes that titles look up in the console's fonts without checking for
failure: a code without a glyph crashes them.

extension: every code of the symbol block (U+E000..U+E1FF). Codes the font does not draw get a hollow
box, and U+E000..U+E005 get the A, B, X, Y, L and R it draws at U+E0A0..U+E0A5.

text: the shapes, arrows and stars every Japanese font has, among them the square U+25A1 that titles
choose to show in place of a missing glyph, and the full-width forms of the ASCII characters.
"""
import math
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


def box(left, bottom, right, top):
    return [(left, bottom), (left, top), (right, top), (right, bottom)]


def polygon(sides, radius, turn=0.0, inner=None):
    """Corners around the middle of a square of side 1, clockwise from the top; with `inner`, a star."""
    corners = sides if inner is None else 2 * sides
    points = []
    for i in range(corners):
        angle = math.tau * (i / corners + turn)
        reach = inner if inner is not None and i % 2 else radius
        points.append((0.5 + reach * math.sin(angle), 0.5 + reach * math.cos(angle)))
    return points


def outline(contour, stroke):
    """The contour and a smaller copy of it, the other way round, as its hole."""
    size = max(abs(x - 0.5) + abs(y - 0.5) for x, y in contour)
    scale = 1 - stroke / size
    return [contour, [(0.5 + (x - 0.5) * scale, 0.5 + (y - 0.5) * scale) for x, y in contour[::-1]]]


def shapes():
    """The contours of each code the text font gains, in a square of side 1."""
    square, triangle, diamond = box(0, 0, 1, 1), [(0, 0), (0.5, 1), (1, 0)], polygon(4, 0.5)
    circle, star = polygon(24, 0.5), polygon(5, 0.5, inner=0.2)
    turned = lambda contour, times: [
        [(x, y), (y, 1 - x), (1 - x, 1 - y), (1 - y, x)][times] for x, y in contour
    ]
    arrow = [(0.5, 1), (0.85, 0.6), (0.56, 0.6), (0.56, 0), (0.44, 0), (0.44, 0.6), (0.15, 0.6)]
    ring = outline(circle, 0.08)
    codes = {0x25A0: [square], 0x25A1: outline(square, 0.12)}
    codes |= {0x25C6: [diamond], 0x25C7: outline(diamond, 0.08)}
    codes |= {0x25CF: [circle], 0x25CB: ring, 0x25CE: ring + [polygon(24, 0.25)]}
    codes |= {0x2605: [star], 0x2606: outline(star, 0.1)}
    for times, code in enumerate((0x25B2, 0x25B6, 0x25BC, 0x25C0)):
        contour = turned(triangle, times)
        codes |= {code: [contour], code + 1: outline(contour, 0.16)}
    for times, code in enumerate((0x2191, 0x2192, 0x2193, 0x2190)):
        codes[code] = [turned(arrow, times)]
    return codes


def add_glyph(tables, contours, width, left):
    """Appends a glyph of straight lines, moved `left`, and returns its index."""
    maxp, hhea, head = tables["maxp"], tables["hhea"], tables["head"]
    count, most_points, most_contours = struct.unpack(">HHH", maxp[4:10])
    metrics = struct.unpack(">H", hhea[34:36])[0]
    widths = [struct.unpack(">Hh", tables["hmtx"][4 * i : 4 * i + 4]) for i in range(metrics)]
    # Glyphs past the last full entry repeat its width and only store where they start.
    lefts = tables["hmtx"][4 * metrics :]
    for i in range(count - metrics):
        widths.append((widths[metrics - 1][0], struct.unpack(">h", lefts[2 * i : 2 * i + 2])[0]))
    points = [(round(x) + left, round(y)) for contour in contours for x, y in contour]
    glyph = b""
    if points:
        xs, ys = zip(*points)
        ends = [sum(map(len, contours[: k + 1])) - 1 for k in range(len(contours))]
        glyph = struct.pack(">hhhhh", len(contours), min(xs), min(ys), max(xs), max(ys))
        glyph += struct.pack(f">{len(ends)}HH", *ends, 0) + bytes([1] * len(points))
        for axis in (xs, ys):
            glyph += struct.pack(f">{len(axis)}h", *(b - a for a, b in zip((0,) + axis, axis)))
    widths.append((width, min((x for x, _ in points), default=0)))
    tables["hmtx"] = bytearray(b"".join(struct.pack(">Hh", *entry) for entry in widths))
    struct.pack_into(">H", hhea, 34, count + 1)
    most_points = max(most_points, len(points))
    most_contours = max(most_contours, len(contours))
    struct.pack_into(">HHH", maxp, 4, count + 1, most_points, most_contours)
    tables["glyf"] += bytes(-len(tables["glyf"]) % 4)
    start = len(tables["glyf"])
    tables["glyf"] += glyph + bytes(-len(glyph) % 4)
    long_offsets = struct.unpack(">h", head[50:52])[0]
    form, unit = (">I", 1) if long_offsets else (">H", 2)
    size = struct.calcsize(form)
    struct.pack_into(form, tables["loca"], count * size, start // unit)
    tables["loca"][(count + 1) * size :] = struct.pack(form, len(tables["glyf"]) // unit)
    # The names the old table gives do not cover the new glyph.
    tables["post"] = bytearray(struct.pack(">I", 0x30000) + tables["post"][4:32])
    return count


def complete_extension(tables, codes, em):
    width = struct.unpack(">H", tables["hmtx"][4 * codes[0xE0A0] :][:2])[0]
    side, stroke = min(width * 8 // 10, em * 7 // 10), em // 16
    hole = box(stroke, stroke, side - stroke, side - stroke)
    missing = add_glyph(tables, [box(0, 0, side, side), hole[::-1]], width, (width - side) // 2)
    for code in range(FIRST, LAST + 1):
        codes.setdefault(code, codes.get(SAME_BUTTON.get(code), missing))


def complete_text(tables, codes, em):
    side = em * 7 // 10
    for code, contours in shapes().items():
        if code not in codes:
            scaled = [[(x * side, y * side) for x, y in contour] for contour in contours]
            codes[code] = add_glyph(tables, scaled, em, (em - side) // 2)
    codes[0x3000] = add_glyph(tables, [], em, 0)
    for code in range(0x21, 0x7F):
        codes.setdefault(0xFF00 + code - 0x20, codes[code])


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


def main(kind, source, target):
    font = open(source, "rb").read()
    tables = read_tables(font)
    codes = read_cmap(tables["cmap"])
    drawn = len(codes)
    em = struct.unpack(">H", tables["head"][18:20])[0]
    {"extension": complete_extension, "text": complete_text}[kind](tables, codes, em)
    tables["cmap"] = write_cmap(codes)
    tables.pop("DSIG", None)
    open(target, "wb").write(write_font(tables, font[:4]))
    print(f"{target}: {drawn} codes drawn, {len(codes) - drawn} added")


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("extension", "text"):
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
