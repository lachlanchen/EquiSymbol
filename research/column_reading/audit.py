"""Reopen every actual file with the released reader. Recompute complete and located fields."""

from collections import Counter
from itertools import product
from math import isclose
import sys
from unicodedata import normalize
from zipfile import ZipFile
import numpy as np

from equisymbol.coherent_reading.reader import Reader
from equisymbol.paired_stream import PairedStrip
from . import capture, project, observe, emit, grade, study as s
from .study import c


def value(t, address=False):
    w = "".join(ch for ch in normalize("NFKC", t).casefold() if not ch.isspace())
    return w[:-1] if address and w.endswith(".") else w


def locate(answer, cuts, box):
    if not cuts or not box:
        return False
    x, y, r, b = box
    total, hits = 0, 0
    for ch, bounds in zip(answer, cuts, strict=True):
        if ch.isspace():
            continue
        total += 1
        if bounds is None:
            continue
        a, d, u, v = bounds
        hits += 2 * x <= a + u < 2 * r and 2 * y <= d + v < 2 * b
    return bool(total and 5 * hits >= 4 * total)


def unpack(reader, path):
    answers = {}
    with ZipFile(path) as z:
        for f in z.infolist():
            buf = z.read(f)
            key = c.digest(buf)
            assert f.filename == key + ".eqr" and key not in answers
            packet = PairedStrip.loads(buf)
            item = reader.read(buf)
            assert PairedStrip.loads(item.eqr) == packet and len(item.text) == len(
                packet
            )
            answers[key] = (item.text, packet)
    return answers


def reconstruct(obs, out, credits, catalog):
    with Reader() as reader:
        assert reader.patch == obs["patch"]
        before = unpack(reader, s.file(obs, observe.PHOTOS))
        after = unpack(reader, s.file(out, emit.PIXELS))
    assert len(before) == obs["unique"] and len(after) == out["packets"]
    directories = c.read(s.file(catalog, capture.DATA))
    idx = {p["id"]: p for p in directories}
    shots = {p["id"]: p for p in s.rows(obs, observe.RECORDS)}
    assert len(idx) == len(directories) == len(shots) == 2 * catalog["districts"]
    records = {}
    missing = Counter()
    for r in s.rows(out, emit.OUTPUTS):
        name, which, i = r["id"], r["mode"], r["index"]
        card = idx[name]
        view = which.split("_")[0]
        page = shots[name]["views"][which]
        q = before[r["q"]]
        a = r["reply"]
        if r["page"]:
            candidate, src = before[r["page"]]
            assert candidate == page["text"] and page["sha"] == r["page"]
            assert len(src) == page["cells"]
        else:
            assert page["error"] and a["status"] == "missing"
        if a.get("packet"):
            text, obj = after[a["packet"]]
            caption, original = after[a["citation"]]
            first, last = a["bounds"]
            assert caption == text == a["text"] == candidate[first:last]
            assert (
                src.select(first, last) == original and obj.reading == original.reading
            )
            if r["reader"] == "page":
                assert obj.original == obj.reading
                w = a["trace"]["writing"]
                spans = w["intervals"]
                assert len(spans) == w["matches"] and list(spans[0]) == [first, last]
                assert all(src.select(u, v).reading == obj.reading for u, v in spans)
        else:
            text = ""
        if i < 4:
            field = card["fields"][i]
            box = list(field["box"])
            if view == "exchanged":
                left, right = card["columns"]
                # Complete left column moves to the rightmost edge.
                delta = (
                    round(right[2]) - round(left[2])
                    if i < 2
                    else round(left[0]) - round(right[0])
                )
                box[0] += delta
                box[2] += delta
            target = value(field["value"], i == 0)
        for selector in ("small", "support") if r["reader"] == "small" else ("page",):
            key = (name, which, i, selector)
            assert key not in records
            ok = a["status"] not in ("error", "missing")
            abstain = ok and (
                a["status"] == "declined"
                or (selector == "support" and not a["accepted"])
            )
            show = bool(ok and not abstain and a["status"] == "answer")
            hit = (
                bool(show and text and value(text, i == 0) == target)
                if i < 4
                else abstain
            )
            addressed = bool(
                i < 4
                and hit
                and view != "typed"
                and locate(text, page["cuts"][first:last], box)
            )
            records[key] = (card["family"], card["lang"], (hit, addressed, abstain))
            if not ok:
                missing[selector] += 1
            assert len(q[1])
    used = set()
    for e in s.rows(credits, grade.DETAIL):
        key = e["id"], e["mode"], e["index"], e["reader"]
        assert key not in used
        used.add(key)
        x, y, flags = records[key]
        assert x == e["family"] and y == e["lang"]
        assert flags == (e["exact"], e["located"], e["refused"])
    assert len(used) == len(records) == len(directories) * 75
    return records, dict(
        pages=len(directories),
        rows=len(records),
        streams=[len(before), len(after)],
        missing=dict(missing),
    )


def replicate(sample, doc):
    errors = []
    districts = sorted({f for f, _, _ in sample.values()})
    count = len(districts)
    rng = np.random.default_rng(30270429)
    draws = rng.integers(0, count, (10000, count))
    cache = np.zeros((len(draws), count), np.int64)
    np.add.at(cache, (np.arange(len(cache))[:, None], draws), 1)
    for reader, view in product(grade.ALL, project.VIEWS):
        for k, name in enumerate(("exact", "located", "refused")):
            n = 2 if k == 2 else 8
            diff = np.zeros(count, np.int64)
            for (_, mode, i, m), (fam, _, flags) in sample.items():
                if m == reader and (i == 4) == (k == 2) and mode.startswith(view):
                    diff[districts.index(fam)] += int(flags[k]) * (
                        1 if mode.endswith("columns") else -1
                    )
            z = doc["effects"][reader][view][name]
            assert z["items"] == count * n and z["districts"] == count
            eps = abs(z["mean"] - sum(diff) / (n * count))
            lo, hi = np.percentile(cache @ diff / (n * count), [2.5, 97.5])
            errors.extend([eps, abs(lo - z["ci"][0]), abs(hi - z["ci"][1])])
            assert isclose(max(errors), 0, abs_tol=1e-12)
    return dict(districts=count, intervals=len(errors) // 3, drift=float(max(errors)))


def main(pin):
    t, b = s.begin(
        "audit",
        *observe.CODE,
        s.R / "emit.py",
        s.R / "grade.py",
        s.R / "audit.py",
        c.check(s.path("score"), pin),
    )
    score = s.read("score", pin)
    obs = s.read("observations", score["observations"])
    results = s.read("outputs", score["outputs"])
    projection = s.read("projection", score["projection"])
    catalog = s.read("screens", projection["screens"])
    assert (
        obs["projection"] == score["projection"]
        and results["observations"] == score["observations"]
    )
    samples, detail = reconstruct(obs, results, score, catalog)
    ci = replicate(samples, score)
    print(detail, ci, flush=True)
    s.finish(
        "audit",
        t,
        b,
        score=pin,
        details=detail,
        comparisons=ci,
        decision=score["decision"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
