"""Deliver observed answers down to the original, opaque EquiSymbol cells."""

import base64
from io import BytesIO
import numpy as np
from PIL import Image
from . import study as o, origin
from .study import c
from equisymbol.reading_on.canvas import expand, pressure, units
from equisymbol.ink_span.answer import Glyph, Folio, Carrier, lexicon, printed
from equisymbol.visual_dialogue import print_run, reading

OUTPUTS = ("lead", "quotation", *o.FITS)
INTERNAL = (
    "equisymbol/visible_reply.py",
    "equisymbol/visual_dialogue/reading.py",
    "equisymbol/visual_dialogue/reading_edition.py",
    "equisymbol/visual_dialogue/print_run.py",
    "radial/stream_exchange.py",
    "radial/stream_tape.py",
    "radial/stream_actions.py",
    "radial/stream_codec.py",
    "models/glyph-stream/bytes.json",
    o.R / "release.py",
    o.R / "origin.py",
    origin.FONT,
)


def arms(mode):
    assert mode in o.MODES
    return OUTPUTS if mode == "normal" else o.FITS


def views(roster):
    rows = list(o.content(roster, "sources.gz"))
    assert len(rows) == sum(roster["panels"].values())
    for panel in o.PANELS:
        items = [r for r in rows if r["panel"] == panel]
        assert [u["i"] for u in items] == list(range(roster["panels"][panel]))
        for mode in o.MODES:
            for i, src in enumerate(items):
                pos = [
                    src["donor_" + k] if mode == "other_" + k else i for k in ("p", "q")
                ]
                imgs = []
                for field, index in zip(("p", "q"), pos, strict=True):
                    expect = next(
                        (i + j) % len(items)
                        for j in range(1, len(items))
                        if items[(i + j) % len(items)][field] != src[field]
                    )
                    assert src["donor_" + field] == expect
                    ref = items[index]
                    raw = base64.b64decode(ref[field], validate=True)
                    assert (
                        c.digest(raw) == ref[field + "h"]
                        and raw
                        and len(raw) % 128 == 0
                    )
                    imgs.append(raw)
                p, q = imgs
                key = dict(
                    panel=panel,
                    mode=mode,
                    i=i,
                    p=pos[0],
                    q=pos[1],
                    ph=c.digest(p),
                    qh=c.digest(q),
                )
                yield key, p, q


def lead(pixels):
    marks = units(pixels)
    ends = {origin.bitmap(ch) for ch in "。！？!?；;"}
    n = next((i + 1 for i, g in enumerate(marks) if g in ends), len(marks))
    return pixels[: 128 * n]


def simple(raw, span, how, **extra):
    return dict(
        stop=how,
        span=list(span),
        length=len(raw) // 128,
        display=c.digest(raw),
        **extra,
    )


def remap(record, raw, incoming, sites, origin_ids):
    # Keep a pointer to the first actual occurrence for each local, novel mark.
    # Other addresses name the shared training pictures. Zero means stop.
    trace = record["trace"]
    assert [int(x[0]) for x in trace[: record["length"]]] == record["marks"]
    return dict(
        stop=record["stop"],
        length=record["length"],
        display=c.digest(raw),
        trace=[
            [i if i < sites else -origin_ids[incoming[i - sites]], *rest]
            for i, *rest in trace
        ],
    )


def address(p, q):
    return [None, *units(q), None, *units(p), None]


def origin_map(tiles):
    found = {}
    for j, tile in enumerate(tiles):
        if tile is not None:
            found.setdefault(tile, j)
    return found


def verify_trace(arm, rec, tiles, table, known, *, duration=False):
    checks = rec["trace"]
    n = rec["length"]
    assert (
        n + 1 == len(checks)
        and 0 <= n <= 96
        and arm in (("length", "single") if duration else o.FITS)
    )
    assert rec["stop"] in ("eos", "cap") and (rec["stop"] == "eos") == (
        checks[-1][0] == 0
    )
    assert rec["stop"] != "cap" or n == 96
    out = []
    origins = origin_map(tiles)
    for j, (i, route, site, total, part, draw, norm, cont) in enumerate(checks):
        assert all(
            isinstance(t, int) and not isinstance(t, bool) for t in (i, route, site)
        )
        assert (
            abs(norm - 1) < 2e-5
            and 0 < part <= total + 2e-6
            and 0 <= draw <= part + 2e-6
            and total <= 1.00001
        )
        assert 0 <= cont and route in (0, 1, 2) and i <= len(table)
        if duration:
            assert cont <= total + 2e-6 and (i != 0 or cont == 0)
        else:
            assert cont < 1
        if arm in ("jump", "single"):
            assert cont == 0 and route != 2
        if i == 0:
            assert route == 0 and j == n
            tile = None
        elif i > 0:
            tile = bytes(table[i - 1])
        else:
            assert 0 < -i < len(tiles)
            tile = tiles[-i]
            assert (
                tile is not None
                and tile not in known
                and origins[tile] == -i
                and draw == 0
            )
        if route == 0:
            assert i >= 0 and site == -1 and part == draw
        else:
            assert tile is not None and 0 < site < len(tiles) and tile == tiles[site]
            if route == 2:
                assert j > 0 and tiles[site - 1] == out[-1] and cont > 0
        if j < n:
            out.append(tile)
    return b"".join(out)


def restore(row, key, p, q, table, known):
    assert row["input"] == key and set(row["arms"]) == set(arms(key["mode"]))
    tiles = address(p, q)
    for arm in arms(key["mode"]):
        rec = row["arms"][arm]
        if arm == "lead":
            out = lead(p)
            assert rec["stop"] == "boundary" and rec["span"] == [0, len(out) // 128]
        elif arm == "quotation":
            lo, hi = rec["span"]
            assert (
                rec["stop"] == "interval"
                and 0 <= lo < hi <= len(p) // 128
                and hi - lo <= 128
                and np.isfinite(rec["score"])
            )
            out = p[lo * 128 : hi * 128]
        else:
            out = verify_trace(arm, rec, tiles, table, known)
        assert len(out) == rec["length"] * 128 and c.digest(out) == rec["display"]
        yield arm, rec, out


def emit(raw):
    marks = Folio(tuple(Glyph.from_image(expand(x)) for x in units(raw)))
    packet = Carrier.make(lexicon(), marks)
    image, boxes = printed(packet)
    return packet.payload, image, boxes


def check_surface(eqg, png, boxes):
    sequence = reading.opaque(eqg)
    with Image.open(BytesIO(png)) as page:
        assert page.mode == "RGBA" and print_run.recover(page, boxes) == sequence
    bits = []
    for tile in sequence.cells:
        assert tile.width == tile.height == 32
        arr = tile.pixels()
        assert (arr[:, :, 3] == 255).all() and (arr[:, :, :3] == arr[:, :, :1]).all()
        assert np.isin(arr[:, :, 0], [0, 255]).all()
        bits.append(pressure(tile.original()))
    return b"".join(bits)


def archive(zipfile, packet):
    both = {}
    for kind in ("png", "eqg"):
        pin = packet[kind]
        encoded = zipfile.read(pin + "." + kind)
        assert c.digest(encoded) == pin
        both[kind] = encoded
    return check_surface(**both, boxes=packet["boxes"])
