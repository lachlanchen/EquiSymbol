"""Convert an entire line to *shaped*, unlabelled image cells in logical order.

An Arabic letter can change shape with its neighbours, and one printed unit
can cover several Unicode scalars. Keep source offsets as an optional,
integrity-checked convenience outside both the visual model and its packet.
Pango supplies shaping, bidirectional layout, fallback and contextual forms.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from functools import lru_cache
import threading
from hashlib import sha256
import struct

import numpy as np
from PIL import Image
import regex

from .stream_folio import Folio, Glyph, LIMIT

PX = 33
FONT = "Noto Serif,Noto Naskh Arabic,Noto Serif Devanagari,Noto Serif CJK SC"
UNIT = 1024


def _correspondence(text, offsets, fingerprint):
    """Separate source commitment. Equal drawings can describe different scalars."""
    h = sha256(b"shaped/source/1\0" + bytes.fromhex(fingerprint))
    h.update(struct.pack("<I", len(offsets)))
    for n in offsets:
        h.update(struct.pack("<I", n))
    h.update(text.encode("utf-8"))
    return h.hexdigest()


class UnavailableOutline(ValueError):
    """The layout would need a missing-glyph placeholder."""


@dataclass(frozen=True)
class Shaped:
    """Keep the editable pixels separate from an optional original reading."""

    cells: Folio
    offsets: tuple[int, ...]
    text: str
    fonts: tuple[str, ...]
    fingerprint: str
    rtl_cells: int
    graphemes: int
    glyphs: int
    correspondence: str

    def __post_init__(self):
        if (
            len(self.offsets) != len(self.cells) + 1
            or self.offsets[0] != 0
            or self.offsets[-1] != len(self.text)
            or any(a >= b for a, b in zip(self.offsets, self.offsets[1:]))
        ):
            raise ValueError("Invalid correspondence between ink and source")
        if self.cells.fingerprint != self.fingerprint or any(
            c != c.anonymous() for c in self.cells.cells
        ):
            raise ValueError("A shaped stream must contain only the measured cells")

        if self.correspondence != _correspondence(self.text, self.offsets, self.fingerprint):
            raise ValueError("Source text or offsets changed")

    def locate(self, left, right):
        """Convert a scalar interval iff both endpoints are visible boundaries."""
        if (
            not isinstance(left, int)
            or isinstance(left, bool)
            or not isinstance(right, int)
            or isinstance(right, bool)
            or left < 0
            or left >= right
            or right > len(self.text)
        ):
            return None
        a, b = bisect_left(self.offsets, left), bisect_left(self.offsets, right)
        return (a, b) if self.offsets[a] == left and self.offsets[b] == right else None

    def recover(self, left, ink):
        """Read back a *source* selection. Reject an edited or unrelated interval."""
        if (
            not isinstance(ink, Folio)
            or not isinstance(left, int)
            or isinstance(left, bool)
            or left < 0
            or not len(ink)
            or left + len(ink) > len(self.cells)
        ):
            raise ValueError("No matching interval")
        for i, g in enumerate(ink.cells, left):
            if g.anonymous() != self.cells.cells[i].anonymous():
                raise ValueError("Changed pixels have no guaranteed reading")
        return self.text[self.offsets[left] : self.offsets[left + len(ink)]]


# Public ABI for Pango 1.50+ and Cairo. The layout owns every borrowed font and
# glyph array. They stay inside one call, including when an exception is raised.
DECLARATIONS = """
typedef struct { int x,y,width,height; } Rect;
typedef struct { unsigned int glyph; int width, dx, dy; unsigned int attr; } GlyphInfo;
typedef struct { int count; GlyphInfo *glyphs; int *clusters; int space; } GlyphString;
typedef struct { void *shape,*lang,*font; unsigned char level,gravity,flags,script; void *language,*extra; } Analysis;
typedef struct { int offset,length,chars; Analysis analysis; } Item;
typedef struct { Item *item; GlyphString *string; int y_offset,start_x,end_x; } Run;
void *cairo_image_surface_create(int,int,int);
void *cairo_create(void *);
int cairo_status(void *);
void cairo_destroy(void *);
void cairo_surface_destroy(void *);
void cairo_surface_flush(void *);
unsigned char *cairo_image_surface_get_data(void *);
int cairo_image_surface_get_stride(void *);
void cairo_move_to(void *, double, double);
void cairo_set_operator(void *,int);
void cairo_set_source_rgba(void *,double,double,double,double);
void *pango_cairo_create_layout(void *);
void pango_cairo_show_glyph_string(void *,void *,GlyphString *);
void pango_cairo_show_layout(void *,void *);
int pango_version(void);
const char *pango_version_string(void);
const char *cairo_version_string(void);
void *pango_font_description_new(void);
void pango_font_description_set_family(void *,const char *);
void pango_font_description_set_absolute_size(void *,double);
void pango_font_description_free(void *);
void *pango_font_describe(void *);
char *pango_font_description_to_string(void *);
void pango_layout_set_font_description(void *,void *);
void pango_layout_set_single_paragraph_mode(void *,int);
void pango_layout_set_text(void *, const char *, int);
int pango_layout_get_unknown_glyphs_count(void *);
void *pango_layout_get_iter(void *);
void pango_layout_iter_free(void *);
Run *pango_layout_iter_get_run_readonly(void *);
void pango_layout_iter_get_run_extents(void *, Rect *, Rect *);
int pango_layout_iter_get_run_baseline(void *);
int pango_layout_iter_next_run(void *);
void pango_glyph_string_extents(GlyphString *, void *, Rect *, Rect *);
void pango_layout_get_pixel_extents(void *,Rect *,Rect *);
void g_object_unref(void *);
void g_free(void *);
"""


@lru_cache(1)
def libraries():
    try:
        from cffi import FFI

        f = FFI()
        f.cdef(DECLARATIONS)
        try:
            p = f.dlopen("libpangocairo-1.0.so.0")
        except OSError as problem:
            # A Python environment can bring an older GLib via its own RPATH.
            # Resolve the host's matching GLib locally, without environment edits.
            import ctypes
            from pathlib import Path
            import sysconfig

            multi = sysconfig.get_config_var("MULTIARCH")
            if "g_once_init_leave_pointer" not in str(problem) or not multi:
                raise
            system = Path("/usr/lib") / multi / "libglib-2.0.so.0"
            if not system.is_file():
                raise
            _host = ctypes.CDLL(str(system), mode=ctypes.RTLD_LOCAL)
            p = f.dlopen("libpangocairo-1.0.so.0")
    except (ImportError, OSError) as e:
        raise RuntimeError("Shaping requires CFFI, PangoCairo 1.50+ and the installed font files") from e
    if p.pango_version() < 15000:
        raise RuntimeError("Pango version must be at least 1.50")
    return f, p


def versions():
    f, p = libraries()
    return dict(
        pango=f.string(p.pango_version_string()).decode(),
        cairo=f.string(p.cairo_version_string()).decode(),
        regex=regex.__version__,
        family=FONT,
        cell_width=PX,
    )


def description(f, p, font):
    desc = p.pango_font_describe(font)
    raw = p.pango_font_description_to_string(desc)
    try:
        return f.string(raw).decode()
    finally:
        p.g_free(raw)
        p.pango_font_description_free(desc)


def surface(p, w, h):
    # CAIRO_FORMAT_A8 is an initially transparent, one-channel intensity buffer.
    if min(w, h) <= 0 or max(w, h) > 32000 or w * h > 4_000_000:
        raise UnavailableOutline("Requested drawing is too large")
    image = p.cairo_image_surface_create(2, w, h)
    cr = p.cairo_create(image)
    if p.cairo_status(cr):
        p.cairo_destroy(cr)
        p.cairo_surface_destroy(image)
        raise UnavailableOutline("Cannot draw this cell")
    p.cairo_set_source_rgba(cr, 0, 0, 0, 1)
    return image, cr


def pixels(f, p, image, w, h):
    p.cairo_surface_flush(image)
    stride = p.cairo_image_surface_get_stride(image)
    data = p.cairo_image_surface_get_data(image)
    return np.frombuffer(f.buffer(data, stride * h), np.uint8).reshape(h, stride)[:, :w].copy()


def pieces(f, p, layout, buffer):
    """Accumulate complete shaping clusters. Runs and glyphs arrive in visual order."""
    it = p.pango_layout_get_iter(layout)
    by_byte = {}
    fonts = {}
    glyphs = 0
    try:
        while True:
            run = p.pango_layout_iter_get_run_readonly(it)
            if run:
                item = run.item
                s = run.string
                font = item.analysis.font
                if not font or not 0 <= item.offset < item.offset + item.length <= len(buffer):
                    raise UnavailableOutline("Invalid layout run")
                if font not in fonts:
                    fonts[font] = description(f, p, font)
                rect = f.new("Rect *")
                p.pango_layout_iter_get_run_extents(it, f.NULL, rect)
                base = p.pango_layout_iter_get_run_baseline(it)
                x = rect.x + run.start_x
                i = 0
                glyphs += s.count
                while i < s.count:
                    at = item.offset + s.clusters[i]
                    if not item.offset <= at < item.offset + item.length:
                        raise UnavailableOutline("Invalid cluster offset")
                    j = i + 1
                    while j < s.count and s.clusters[j] == s.clusters[i]:
                        j += 1
                    string = f.new("GlyphString *")
                    string.count = string.space = j - i
                    string.glyphs = s.glyphs + i
                    string.clusters = s.clusters + i
                    by_byte.setdefault(at, []).append(
                        (x, base, font, fonts[font], string, bool(item.analysis.level % 2))
                    )
                    x += sum(s.glyphs[k].width for k in range(i, j))
                    i = j
            if not p.pango_layout_iter_next_run(it):
                break
    finally:
        p.pango_layout_iter_free(it)
    return by_byte, tuple(sorted(set(fonts.values()))), glyphs


def ordered(text, parts):
    # A legal cut must be a grapheme break AND a shaping cluster boundary.
    starts = {}
    byte = 0
    for i, c in enumerate(text):
        starts[byte] = i
        byte += len(c.encode())
    if 0 not in parts or not set(parts) <= starts.keys():
        raise UnavailableOutline("Layout did not preserve the UTF-8 field")
    graphemes = {m.start() for m in regex.finditer(r"\X", text)}
    offsets = []
    bundles = []
    for address, parts_here in sorted(parts.items()):
        if starts[address] in graphemes:
            offsets.append(starts[address])
            bundles.append([])
        bundles[-1].extend(parts_here)
    offsets.append(len(text))
    # Formatting controls can arrive as standalone, inkless runs. Attach
    # them to a neighbouring group, retaining their effect on layout and
    # their exact bytes in the separate source. Never invent a blank cell.
    cuts, groups, leading = [], [], []
    for i, group in enumerate(bundles):
        field = text[offsets[i] : offsets[i + 1]]
        if regex.fullmatch(r"\p{Default_Ignorable_Code_Point}+", field):
            (groups[-1] if groups else leading).extend(group)
        else:
            cuts.append(offsets[i] if groups else 0)
            groups.append(leading + group)
            leading = []
    if not groups:
        raise UnavailableOutline("No visible source cells")
    return tuple(cuts + [len(text)]), groups, len(graphemes)


def draw(f, p, cr, items, x0, y0):
    # A Cairo glyph run accumulates coverage in a shared mask. Using OVER
    # at each join turns touching letters into a lighter seam. CAIRO_OPERATOR_ADD
    # reproduces this coverage on the A8 plane for the individual pieces.
    p.cairo_set_operator(cr, 12)
    for x, y, font, _, string, _ in items:
        p.cairo_move_to(cr, x / UNIT - x0, y / UNIT - y0)
        p.pango_cairo_show_glyph_string(cr, font, string)
    if p.cairo_status(cr):
        raise UnavailableOutline("Failed to draw a shaping cluster")


def single(f, p, items):
    bounds = []
    for x, y, font, _, string, _ in items:
        ink = f.new("Rect *")
        p.pango_glyph_string_extents(string, font, ink, f.NULL)
        if ink.width > 0 and ink.height > 0:
            a = x + ink.x
            b = y + ink.y
            bounds.append(
                (
                    a // UNIT,
                    b // UNIT,
                    (a + ink.width + UNIT - 1) // UNIT,
                    (b + ink.height + UNIT - 1) // UNIT,
                )
            )
    if not bounds:
        return Glyph.from_image(Image.new("L", (PX, PX), 255))
    x0 = min(v[0] for v in bounds) - 3
    y0 = min(v[1] for v in bounds) - 3
    width = max(v[2] for v in bounds) + 3 - x0
    height = max(v[3] for v in bounds) + 3 - y0
    image, cr = surface(p, width, height)
    try:
        draw(f, p, cr, items, x0, y0)
        ink = pixels(f, p, image, width, height)
    finally:
        p.cairo_destroy(cr)
        p.cairo_surface_destroy(image)
    if ink[[0, -1]].any() or ink[:, [0, -1]].any():
        raise UnavailableOutline("Ink reached the measurement boundary")
    mask = Image.fromarray(ink)
    bbox = mask.getbbox()
    cell = Image.new("L", (PX, PX), 255)
    if bbox:
        raw = mask.crop(bbox)
        raw.thumbnail((PX - 2, PX - 2), Image.Resampling.LANCZOS)
        baseline = items[0][1] / UNIT - y0
        start = round(PX - 6 + bbox[1] - baseline)
        top = max(1, min(PX - raw.height - 1, start))
        cell.paste(0, ((PX - raw.width) // 2, top), raw)
    return Glyph.from_image(cell)


def proof(f, p, layout, units):
    """Inspect the raw line before the separate normalized cells are made."""
    ink = f.new("Rect *")
    p.pango_layout_get_pixel_extents(layout, ink, f.NULL)
    x0, y0 = ink.x - 3, ink.y - 3
    w, h = ink.width + 6, ink.height + 6

    def measure(direct):
        image, cr = surface(p, w, h)
        try:
            if direct:
                p.cairo_move_to(cr, -x0, -y0)
                p.pango_cairo_show_layout(cr, layout)
            else:
                for unit in units:
                    draw(f, p, cr, unit, x0, y0)
            return pixels(f, p, image, w, h)
        finally:
            p.cairo_destroy(cr)
            p.cairo_surface_destroy(image)

    return measure(True), measure(False)


class Shaper:
    """Use a full paragraph to shape its cells. No nearest-name conversion."""

    def __init__(self, size=28):
        if not isinstance(size, int) or isinstance(size, bool) or not 12 <= size <= 128:
            raise ValueError("Use integer pixel size 12 to 128")
        self.px = size
        self.cache = {}
        self.lock = threading.RLock()

    def _read(self, text, check):
        if not isinstance(text, str) or not 0 < len(text) <= LIMIT or "\x00" in text:
            raise ValueError("Use a nonempty bounded field without NUL characters")
        # Preserve byte offsets while treating ASCII layout breaks as spaces.
        raw = text.replace("\r", " ").replace("\n", " ").replace("\t", " ").encode("utf-8", "strict")
        f, p = libraries()
        image, cr = surface(p, 1, 1)
        layout = p.pango_cairo_create_layout(cr)
        desc = p.pango_font_description_new()
        try:
            p.pango_font_description_set_family(desc, FONT.encode())
            p.pango_font_description_set_absolute_size(desc, self.px * UNIT)
            p.pango_layout_set_single_paragraph_mode(layout, 1)
            p.pango_layout_set_font_description(layout, desc)
            p.pango_layout_set_text(layout, raw, len(raw))
            missing = p.pango_layout_get_unknown_glyphs_count(layout)
            if missing:
                raise UnavailableOutline(f"No installed outline for {missing} glyphs")
            mapping, fonts, count = pieces(f, p, layout, raw)
            offsets, units, graphemes = ordered(text, mapping)
            visual = []
            rtl = 0
            for i, unit in enumerate(units):
                anchor_x = unit[0][0] // UNIT * UNIT
                anchor_y = unit[0][1] // UNIT * UNIT
                signature = tuple(
                    (
                        name,
                        x - anchor_x,
                        y - anchor_y,
                        bytes(f.buffer(s.glyphs, s.count * f.sizeof("GlyphInfo"))),
                    )
                    for x, y, _, name, s, _ in unit
                )
                if signature not in self.cache:
                    if len(self.cache) >= 16384:
                        self.cache.clear()
                    self.cache[signature] = single(f, p, unit)
                cell = self.cache[signature]
                if (
                    cell.rgba == b"\xff" * (PX * PX * 4)
                    and not regex.sub(
                        r"\p{Default_Ignorable_Code_Point}", "", text[offsets[i] : offsets[i + 1]]
                    ).isspace()
                ):
                    raise UnavailableOutline("Invisible non-whitespace cluster")
                visual.append(cell)
                rtl += int(any(u[-1] for u in unit))
            elements = Folio(tuple(visual))
            fingerprint = elements.fingerprint
            value = Shaped(
                elements,
                offsets,
                text,
                fonts,
                fingerprint,
                rtl,
                graphemes,
                count,
                _correspondence(text, offsets, fingerprint),
            )
            if check:
                return value, proof(f, p, layout, units)
            return value
        finally:
            p.pango_font_description_free(desc)
            p.g_object_unref(layout)
            p.cairo_destroy(cr)
            p.cairo_surface_destroy(image)

    def __call__(self, text):
        with self.lock:
            return self._read(text, False)

    def compare(self, text):
        """Return a shaped stream and two greyscale ink arrays of the complete line."""
        with self.lock:
            return self._read(text, True)
