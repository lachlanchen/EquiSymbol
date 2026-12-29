"""Check all source and answer bytes. Do not read the answer key here."""

import io
import sys
from collections import Counter
from math import isfinite
from zipfile import ZipFile

import numpy as np
from PIL import Image

from equisymbol.optics import press
from radial.ilm.paper import BookInput
from radial.stream_folio import Glyph
from research.reading_windows import seal as first, emit as e
from research.visual_dialogue.responses import replay

from . import study as s, pictures as p, write as w
from .study import c, old

PRIOR = "a338683b41fd8f7e7deadf1ef26221475c07e0a0faa679c9f060c87e3f7aa0fd"


def chain(images, point, region, states):
    plan = w.inputs(images, point, region)
    runs = {arm: s.read(w.label(arm), h) for arm, h in states.items()}
    assert set(states) == set(w.METHODS)
    cuts = c.read(old.W / "release.json", s.PIN)["arms"]["joint"]["cuts"]
    boards = set()
    for arm, run in runs.items():
        assert run["method"] == arm and (
            run["pictures"],
            run["point"],
            run["region"],
        ) == (images, point, region)
        assert set(run["files"]) == set(w.files(arm))
        for f in run["files"]:
            s.file(run, f)
        boards.add(run["board"]["boundary"][0]["boards"][0]["uuid"])
        if arm == "general":
            assert run["system"]["components"]["backbone"] == 8767123696
        else:
            meta = run["system"]
            assert meta["pin"] == s.PIN and meta["cuts"] == cuts and meta["graphs"] > 0
            if arm in ("point", "region", "separate"):
                assert (
                    meta["camera"]
                    == plan["point" if arm == "point" else "region"]["final"]
                )
            if arm in ("point", "region", "separate", "flow"):
                assert meta["spaces"] == (arm != "separate")
    assert len(boards) == 1
    return plan["pictures"], runs


def basis():
    return BookInput("trained").stream(" ").blind().cells + press().cells


def optical(row, z, seen, raw, bank, count):
    h = row["optical"]
    data = z.read(h)
    assert c.digest(data) == h
    seen.add(h)
    a = np.frombuffer(data, "<i4").reshape(-1, 6)
    assert len(a) == row["n"] and np.all((a[:, 4] >= -1) & (a[:, 4] < len(bank)))
    with Image.open(io.BytesIO(raw)) as f:
        pic = f.convert("RGBA")
        gray = np.asarray(f.convert("L"))
    x, y, r, b = a[:, :4].T
    assert np.all(
        (x >= 0) & (x < r) & (r <= pic.width) & (y >= 0) & (y < b) & (b <= pic.height)
    )
    inserted = a[:, 5]
    assert (
        np.all((inserted == 0) | (inserted == 1))
        and int(inserted.sum()) == row["inserted"]
    )
    for j in inserted.nonzero()[0]:
        area = gray[y[j] : b[j], x[j] : r[j]]
        assert area.min() >= 224 and area.sum() >= area.size * 245 and a[j, 4] == 0
    chosen = a[row["left"] : row["right"]]
    assert chosen[:, :4].tolist() == row["boxes"]
    visual = first.older.picture(z.read(row["working"]))
    expect = tuple(
        bank[k] if k >= 0 else Glyph.from_image(pic.crop(tuple(map(int, box))))
        for box, k in zip(chosen[:, :4], chosen[:, 4])
    )
    assert visual.cells == expect
    count["inserted"] += int(inserted.sum())
    count["positions"] += len(a)
    return h


def reference(arm):
    seal = old.read("seal", PRIOR)
    assert seal["verified"]
    run = old.read(e.name(arm), seal["runs"][arm])
    return {(v["id"], v["view"]): v for v in old.rows(run, e.files(arm, "new")[0])}


def verify(book, arm, run, bank):
    stream, archive = w.files(arm)
    seen = set()
    counter = Counter()
    matched = {}
    painter = BookInput("trained")
    base = reference("joint") if arm == "original" else {}
    with ZipFile(s.file(run, archive)) as z:
        for (meta, raw, question), r in zip(
            p.requests(book, arm), s.rows(run, stream), strict=True
        ):
            assert all(v == r[k] for k, v in meta.items())
            assert isfinite(r["elapsed"]) and r["elapsed"] > 0
            counter["requests"] += 1
            if r["failure"]:
                assert not any(
                    k in r for k in ("record", "original", "optical", "released")
                )
                counter["failed"] += 1
            elif arm == "general":
                assert r["limit"] == e.prior.LIMIT
                out = replay(z, dict(r, marks=r["raw_marks"]), seen)
                counter["caps"] += int(out.stop == "cap")
                counter["valid"] += int(r["record"]["valid"])
            else:
                counter["answers"] += 1
                counter["glyphs"] += first.verify_native(
                    r, z, seen, "joint", run["system"]["cuts"], raw, question, painter
                )
                counter["windows"] += len(r["rows"])
                if r["picture"]:
                    token = optical(r, z, seen, raw, bank, counter)
                    assert matched.setdefault(r["image"], token) == token
                    assert arm not in ("original", "separate") or r["inserted"] == 0
                if (
                    arm == "original"
                    and r["kind"] == "previous"
                    and r["view"] != "serif"
                ):
                    earlier = base[r["id"], r["view"]]
                    assert (
                        r["image"] == earlier["image"]
                        and r["question"] == earlier["question"]
                    )
                    for k in (
                        "original",
                        "working",
                        "n",
                        "q",
                        "boxes",
                        "released",
                        "left",
                        "right",
                    ):
                        counter["earlier_" + k] += int(earlier.get(k) == r[k])
                    counter["earlier"] += 1
            if counter["requests"] % 512 == 0:
                print(arm, counter["requests"], flush=True)
        suffix = ".eqg" if arm == "general" else ""
        assert set(z.namelist()) == {h + suffix for h in seen}
        assert (
            len(seen) == len(z.namelist()) == run["packets"]
            and counter["requests"] == run["calls"]
        )
    assert len(matched) == run["traced"]
    return dict(counter)


def main(images, point, region, *pins):
    t, b = s.begin(
        "seal",
        *w.bindings(),
        s.R / "seal.py",
        old.path("seal"),
        *first.pins(),
        *(s.path(w.label(k)) for k in w.METHODS),
    )
    states = dict(zip(w.METHODS, pins, strict=True))
    book, runs = chain(images, point, region, states)
    bank = basis()
    audit = {a: verify(book, a, runs[a], bank) for a in w.METHODS}
    s.finish(
        "seal",
        t,
        b,
        pictures=images,
        point=point,
        region=region,
        states=states,
        verified=True,
        audit=audit,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
