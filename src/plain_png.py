"""Tiny standard-library PNG plotter for a toy illustration on synthetic data.

run_demo.py uses matplotlib when it can. If matplotlib (or numpy) is not
installed, it calls save_two_panel here instead, so the demo always writes
results/figure.png. Grayscale output, 5x7 bitmap font, uppercase text only.
"""
import struct
import zlib

W, H = 880, 560
BOXES = ((90, 80, 410, 440), (540, 80, 860, 440))  # left, top, right, bottom

# Each token is a character followed by 7 rows of 5 bits, as hex pairs.
_RAW = """
A0E11111F111111 B1E11111E11111E C0E11101010110E D1C12111111121C
E1F10101E10101F F1F10101E101010 G0E11101711110F H1111111F111111
I0E04040404040E J0702020202120C K11121418141211 L1010101010101F
M111B1515111111 N11111915131111 O0E11111111110E P1E11111E101010
Q0E11111115120D R1E11111E141211 S0F10100E01011E T1F040404040404
U1111111111110E V11111111110A04 W1111111515150A X11110A040A1111
Y1111110A040404 Z1F01020408101F 00E11131519110E 1040C040404040E
20E11010204081F 31F02040201110E 402060A121F0202 51F101E0101110E
60608101E11110E 71F010204080808 80E11110E11110E 90E11110F01020C
.00000000000C0C ,000000000C0408 -0000001F000000 (02040808080402
)08040202020408 =00001F001F0000 %18190204081303 /00010204081000
"""
_FONT = {" ": [0] * 7}
for _tok in _RAW.split():
    _FONT[_tok[0]] = [int(_tok[k:k + 2], 16) for k in range(1, 15, 2)]


class Canvas:
    """A white grayscale bitmap with simple drawing helpers."""

    def __init__(self, w=W, h=H):
        self.w, self.h = w, h
        self.px = bytearray([255]) * (w * h)

    def dot(self, x, y, v=0):
        x, y = int(round(x)), int(round(y))
        if 0 <= x < self.w and 0 <= y < self.h:
            self.px[y * self.w + x] = v

    def line(self, x0, y0, x1, y1, v=0, dash=0, width=2):
        steps = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        lo = -(width // 2)
        for k in range(steps + 1):
            if dash and (k // dash) % 2:
                continue
            t = k / steps
            x = x0 + (x1 - x0) * t
            y = y0 + (y1 - y0) * t
            for dx in range(lo, lo + width):
                for dy in range(lo, lo + width):
                    self.dot(x + dx, y + dy, v)

    def marker(self, x, y, kind, filled, r=4):
        """Square ('s') or circle ('o'), filled black or hollow."""
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                d2 = dx * dx + dy * dy
                if kind == "o":
                    if d2 > r * r:
                        continue
                    edge = d2 >= (r - 1.5) ** 2
                else:
                    edge = max(abs(dx), abs(dy)) >= r - 1
                self.dot(x + dx, y + dy, 0 if (filled or edge) else 255)

    def text(self, x, y, s, scale=2, vertical=False, v=0):
        """Draw text. Vertical text reads bottom to top, starting at (x, y)."""
        for ci, ch in enumerate(s.upper()):
            rows = _FONT.get(ch)
            if rows is None:
                continue
            for gy, bits in enumerate(rows):
                for gx in range(5):
                    if not ((bits >> (4 - gx)) & 1):
                        continue
                    u = (ci * 6 + gx) * scale
                    r = gy * scale
                    for a in range(scale):
                        for b in range(scale):
                            if vertical:
                                self.dot(x + r + b, y - u - a, v)
                            else:
                                self.dot(x + u + a, y + r + b, v)


def _panel(c, box, xs, p):
    """One line-chart panel with axes, ticks, labels and series."""
    x0, y0, x1, y1 = box
    lo, hi = p["ylim"]

    def X(xv):
        return x0 + (xv - xs[0]) / (xs[-1] - xs[0]) * (x1 - x0)

    def Y(yv):
        yv = min(max(yv, lo), hi)
        return y1 - (yv - lo) / (hi - lo) * (y1 - y0)

    c.line(x0, y1, x1, y1, width=1)
    c.line(x0, y0, x0, y1, width=1)
    for xv in xs:
        c.line(X(xv), y1, X(xv), y1 + 5, width=1)
        lab = "%g" % xv
        c.text(X(xv) - len(lab) * 3, y1 + 9, lab, scale=1)
    for k in range(5):
        yv = lo + (hi - lo) * k / 4
        c.line(x0 - 5, Y(yv), x0, Y(yv), width=1)
        lab = "%.2f" % yv
        c.text(x0 - 8 - len(lab) * 6, Y(yv) - 3, lab, scale=1)
    if p.get("ref") is not None:
        c.line(x0, Y(p["ref"]), x1, Y(p["ref"]), v=120, dash=3, width=1)
    for ys, dash, kind, filled in p["series"]:
        pts = [(X(a), Y(b)) for a, b in zip(xs, ys)]
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            c.line(ax, ay, bx, by, dash=dash)
        for ax, ay in pts:
            c.marker(ax, ay, kind, filled)
    mid = (x0 + x1) / 2
    c.text(mid - len(p["title"]) * 6, y0 - 22, p["title"])
    c.text(mid - len(p["xlabel"]) * 6, y1 + 24, p["xlabel"])
    c.text(x0 - 62, (y0 + y1) / 2 + len(p["ylabel"]) * 6, p["ylabel"], vertical=True)


def write_png(path, c):
    """Write an 8-bit grayscale PNG using only struct and zlib."""
    raw = b"".join(b"\x00" + bytes(c.px[y * c.w:(y + 1) * c.w]) for y in range(c.h))

    def chunk(tag, data):
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", c.w, c.h, 8, 0, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
                + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def save_two_panel(path, title, xs, panels, legend):
    """Draw two panels plus a legend and save as PNG (880x560 px).

    legend entries are (label, dash, marker kind or None, filled, gray level).
    """
    c = Canvas()
    c.text((W - len(title) * 12) / 2, 14, title)
    for box, p in zip(BOXES, panels):
        _panel(c, box, xs, p)
    for k, (label, dash, kind, filled, v) in enumerate(legend):
        lx = 40 + (k % 3) * 290
        ly = 500 + (k // 3) * 30
        c.line(lx, ly + 7, lx + 30, ly + 7, v=v, dash=dash, width=2 if kind else 1)
        if kind:
            c.marker(lx + 15, ly + 7, kind, filled)
        c.text(lx + 40, ly, label)
    write_png(path, c)
