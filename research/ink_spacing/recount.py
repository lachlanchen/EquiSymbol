"""Repeat the cut and patch proofs from the serialized sheets and the scores from return pixels."""

from collections import Counter
from io import BytesIO
from itertools import chain
from zipfile import ZipFile
import sys

import numpy as np
from PIL import Image
from radial.ilm.tokens import lexicon
from radial.stream_folio import Glyph
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import ink
from research.visual_dialogue import common as c
from . import study as s, grade, project, seal


def audit_widths(forms, widths, cols, potential, ends, gap):
    """Test all local dual inequalities, tight incoming edges, and the physical witness."""
    n = len(forms)
    assert len(potential) == n + 1 and potential[0] == 0
    capacity = 32 * (cols - 1)
    run = high = lines = 0
    at = 0
    eqs = 0
    for i, g in enumerate(forms):
        rows = (g.height + 31) // 32
        run += widths[i] + (gap if at < i else 0)
        high = max(high, rows)
        assert run <= capacity
        if i + 1 in ends:
            assert potential[i + 1] == potential[at] + high
            lines += high
            run = high = 0
            at = i + 1
        if g == ink.LINE:
            assert at == i + 1
        val = potential[i + 1]
        assert val > 0
        tight = False
        x = -gap
        y = 0
        for k in range(i, -1, -1):
            if k < i and forms[k] == ink.LINE:
                break
            x += widths[k] + gap
            if x > capacity:
                break
            y = max(y, (forms[k].height + 31) // 32)
            assert val <= potential[k] + y
            tight |= val == potential[k] + y
            eqs += 1
        assert tight
    assert at == n and lines == potential[-1]
    return eqs


def audit(cells, pic, geometry, close):
    widths = []
    paper = np.full(4, 255, dtype=np.uint8)
    assert geometry["close"] == close and geometry.get("paragraph") is None
    expected = np.full((pic.height, pic.width, 4), 255, dtype=np.uint8)
    value = np.asarray(pic)
    for (x, y, u, v, left, right), glyph in zip(geometry["cells"], cells, strict=True):
        src = np.frombuffer(glyph.rgba, np.uint8).reshape(glyph.height, glyph.width, 4)
        nonwhite = np.nonzero((src != paper).any((0, 2)))[0]
        a = 0
        z = glyph.width
        if close:
            if nonwhite.size:
                a = int(nonwhite[0])
                z = int(nonwhite[-1]) + 1
            else:
                z = min(6, z)
        w = z - a
        assert (a, glyph.width - z, w, glyph.height) == (left, right, u - x, v - y)
        assert x >= 16 and y >= 16 and u <= pic.width - 16 and v <= pic.height - 16
        expected[y:v, x:u] = src[:, a:z]
        whole = np.pad(
            value[y:v, x:u], ((0, 0), (a, right), (0, 0)), constant_values=255
        )
        assert Glyph.from_image(Image.fromarray(whole)) == glyph
        widths.append(w)
    assert np.array_equal(expected, value)
    opts = geometry["alternatives"]
    assert [row["columns"] for row in opts] == list(range(8, 31))
    p = []
    gap = 2 * int(close)
    eqs = 0
    for r in opts:
        k = r["columns"]
        eqs += audit_widths(cells, widths, k, r["potential"], set(r["ends"]), gap)
        h = max(3, -(-64 // k), r["potential"][-1] + 1)
        assert r["positions"] == h * k and r["rows"] == h
        p.append(h * k)
    best = min(p)
    assert best == geometry["positions"] == pic.width * pic.height // 1024
    return eqs


def geometry(cache):
    count = 0
    positions = {k: 0 for k in s.VIEWS}
    with ZipFile(cache.sheets) as z:
        for t in cache.turns:
            cells = Carrier.receive(lexicon(), z.read(t["source"] + ".eqg")).ink.cells
            for key in s.VIEWS:
                picture = t["images"][key]
                (plane,) = t["variants"][key]["planes"]
                frames, h, w = plane["grid"]
                assert (
                    frames == 1
                    and h % 2 == w % 2 == 0
                    and h * w // 4 == picture["n"] == plane["n"]
                )
                positions[key] += h * w // 4
                if key in ("grid", "close"):
                    g = c.orjson.loads(z.read(picture["cuts"] + ".json"))
                    with Image.open(BytesIO(z.read(picture["png"] + ".png"))) as pic:
                        assert pic.width == w * 16 and pic.height == h * 16
                        count += audit(cells, pic, g, key == "close")
    return count, positions


def similarity(a, b):
    aa = "".join(a.split())
    bb = "".join(b.split())
    m = min(6, len(aa), len(bb))
    if m == 0:
        return 0.0
    p = r = 0.0
    for w in range(1, m + 1):

        def blocks(z):
            return Counter(zip(*(z[k:] for k in range(w))))

        common = (blocks(aa) & blocks(bb)).total()
        p += common / (len(aa) + 1 - w)
        r += common / (len(bb) + 1 - w)
    return 5 * p * r / (m * (4 * p + r)) if p * r > 0 else 0.0


def matrix(frozen, cache, saved):
    table = {k: [] for k in s.DIRECTIONS}
    items = seal.walk(s.read("write", frozen["write"]), cache)
    named = c.read(c.E / "panel.json", s.PANEL)
    ref = "references.jsonl.gz"
    targets = {
        r["id"]: r["answers"] for r in c.consume(c.W / ref, named["private"][ref])
    }
    for source, receipt in zip(cache.turns, saved, strict=True):
        assert source["id"] == receipt["id"]
        (target,) = targets[source["id"]]
        by = {}
        for key in s.VIEWS:
            original = next(items)
            rec = original["record"]
            assert (original["id"], original["view"]) == (receipt["id"], key)
            text = rec["text"]
            ok = rec["stop"] in ("close", "stop") and text is not None
            score = similarity(text, target) if ok else 0.0
            eq = (
                ok
                and bool(text.strip())
                and "".join(text.split()) == "".join(target.split())
            )
            got = receipt["answers"][key]
            assert abs(got["score"] - score) < 1e-12
            assert (
                got["exact"],
                got["clean"],
                got["stop"],
                got["positions"],
                got["prompt"],
                got["feedback"],
            ) == (
                eq,
                ok,
                rec["stop"],
                source["images"][key]["n"],
                len(source["variants"][key]["ids"]),
                len(rec["boundaries"]),
            )
            by[key] = (score, got["positions"], got["prompt"], got["feedback"])
        table[source["subset"]].append(by)
    assert next(items, None) is None
    return table


def confirm(lang, rows, observed):
    n = len(rows)
    assert n == observed["documents"] == {"en-zh": 178, "zh-en": 251}[lang]
    g = np.random.default_rng(1200481)
    arm = {key: np.array([r[key] for r in rows], float) for key in s.VIEWS}
    drift = []
    passes = {}
    samples = g.choice(n, size=(10000, n), replace=True)
    for key, x in arm.items():
        row = observed["views"][key]
        assert abs(row["mean"] - np.mean(x[:, 0])) < 1e-12
        assert list(x[:, 1:].sum(axis=0)) == [
            row[k] for k in ("positions", "prompt", "feedback")
        ]
        if key == "close":
            continue
        d = observed["paired"][key]
        diff = arm["close"][:, 0] - x[:, 0]
        lo, hi = np.percentile(np.mean(diff[samples], axis=1), [2.5, 97.5])
        drift.extend(
            [
                abs(lo - d["limits"][0]),
                abs(hi - d["limits"][1]),
                abs(np.mean(diff) - d["mean"]),
            ]
        )
        saved = np.sum(x[:, 1] - arm["close"][:, 1])
        passes[key] = bool(lo > 0 if key == "exchange" else (saved > 0 and lo > -0.02))
        assert saved == d["saved"] and d["pass_both"] == passes[key]
    assert observed["compositor"] == all(
        passes[k] for k in ("grid", "default", "exchange")
    )
    assert observed["plus_desk"] == all(passes.values())
    return drift


def main(pin):
    t = s.begin("recount")
    result = s.read("result", pin)
    frozen = s.read("sealed", result["sealed"])
    with project.Cache(s.read("data", frozen["data"])) as cache:
        cuts, totals = geometry(cache)
        saved = list(c.consume(grade.SCORES, result["ledger"]))
        blocks = matrix(frozen, cache, saved)
    report = result["estimates"]
    drift = list(
        chain.from_iterable(confirm(k, blocks[k], report[k]) for k in s.DIRECTIONS)
    )
    assert max(drift) < 1e-12
    assert all(
        result[name] == all(v[name] for v in report.values())
        for name in ("compositor", "plus_desk")
    )
    s.publish(
        "recount",
        t,
        result["bindings"] | s.bind(s.R / "recount.py", s.path("result")),
        result=pin,
        outputs=s.TOTAL,
        positions=totals,
        grids=2 * 429,
        candidates=2 * 429 * 23,
        checked_edges=cuts,
        intervals=len(drift) // 3,
        max_error=float(max(drift)),
        passed=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
