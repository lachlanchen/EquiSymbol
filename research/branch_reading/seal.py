"""Authenticate every answer from the actual input, wire bytes and output bitmap."""

from collections import Counter
from io import BytesIO
from math import isfinite
import sys
from time import perf_counter
from zipfile import ZipFile
from PIL import Image
import numpy as np

from equisymbol.branches import forms
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import png
from . import study as b, release
from .study import c


def verify(out, page, bands, fetch, mode):
    """The crop envelope is supplied by model predictions, never by the score labels."""
    if out["stop"] != "complete":
        assert out["stop"] in {"empty", "layout", "overflow", "lost_line"}
        assert (
            out["scores"] == []
            and out["choice"] is out["packet"] is out["answer"] is None
        )
        return False
    seq = out["scores"]
    assert all(map(isfinite, seq)) and len(seq) == len(bands) - 2
    idx = out["choice"]
    assert idx == seq.index(max(seq)) and out["tie"] == (seq.count(seq[idx]) > 1)
    assert list(map(tuple, out["bands"])) == bands
    length = out["widths"]
    assert len(length) == len(bands)
    charge = sum(length) + 3 + len(seq) * 2
    if mode in ("full", "repeat"):
        charge = len(seq) * (sum(length[:2]) + 5 + max(length[2:]))
    assert charge == out["work"]
    raw = fetch(out["packet"], ".eqg")
    wire = Carrier.receive(lexicon(), raw)
    data = fetch(out["answer"], ".png")
    with Image.open(BytesIO(data)) as im:
        assert im.format == "PNG" and im.mode == "RGBA"
        pixels = np.asarray(im)
    top, end = bands[idx + 2]
    source = out["source_boxes"]
    dest = out["answer_boxes"]
    assert len(source) == len(dest) == len(wire.ink) == length[idx + 2]
    item = np.asarray(page.crop((0, top, page.width, end)))
    ink = np.full(item.shape, 255, np.uint8)
    prior = (-1, -1)
    for limits, crop, cell in zip(source, dest, wire.ink.cells, strict=True):
        x, y, right, bottom = limits
        assert (
            0 <= x < right <= page.width
            and top <= y < bottom <= end
            and bottom - y == 32
        )
        assert (y, x) >= prior and (y - top) % 32 == 0
        prior = y, right
        left, t, r, z = crop
        assert 0 <= left < r <= pixels.shape[1] and 0 <= t < z <= pixels.shape[0]
        part = pixels[t:z, left:r]
        assert np.array_equal(cell.pixels(), part)
        assert np.all(part[..., 3] == 255) and np.array_equal(
            part[..., :3], np.broadcast_to(part[..., :1], part[..., :3].shape)
        )
        gray = part[..., 0]
        assert np.array_equal(item[y - top : bottom - top, x:right], gray)
        ink[y - top : bottom - top, x:right] = gray
    # A lost centre can omit actual ink even when the chosen index is right.
    return bool(np.array_equal(item, ink))


def main(pin):
    t, bound = b.begin(
        "seal", b.path("write"), b.R / "seal.py", b.R / "write.py", *release.code()
    )
    meta = b.read("write", pin)
    release.same(meta["shared"], meta["full"])
    questions = release.questions(meta["roster"])
    turns = c.consume(b.W / "predictions.gz", meta["files"]["predictions.gz"])
    seen = set()
    verified = []
    start = perf_counter()
    tally = Counter()
    with ZipFile(c.check(b.W / "pictures.zip", meta["files"]["pictures.zip"])) as z:

        def fetch(key, suffix):
            filename = key + suffix
            raw = z.read(filename)
            assert c.digest(raw) == key
            seen.add(filename)
            return raw

        for i, row in enumerate(questions):
            for face in range(2):
                item = next(turns)
                assert item["face"] == face and all(
                    item[k] == row[k] for k in ("id", "doc", "genre")
                )
                assert set(item["arms"]) == set(release.ARMS)
                views = {}
                for method in ("page", "reverse"):
                    view, bands = forms.print_page(
                        release.cuts(method, row["fields"]), face
                    )
                    assert fetch(item[method], ".png") == png(view)
                    views[method] = view, bands
                ink = {}
                for arm, r in item["arms"].items():
                    ink[arm] = verify(
                        r,
                        *views["reverse" if arm == "reverse" else "page"],
                        fetch,
                        arm,
                    )
                    tally[arm + ("/valid" if ink[arm] else "/lost")] += 1
                verified.append(dict(id=row["id"], face=face, ink=ink))
            if i % 200 == 199:
                print("verified", i + 1, round(perf_counter() - start, 2), flush=True)
        assert next(turns, None) is None
        assert len(seen) == len(z.infolist()) and seen == set(z.namelist())
    assert len(verified) == meta["views"] and sum(tally.values()) == meta["replies"]
    proof = c.rows(b.W / "visual.gz", verified)
    b.emit(
        "seal",
        t,
        bound,
        write=pin,
        visual=proof,
        views=len(verified),
        files=len(seen),
        checked=dict(tally),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
