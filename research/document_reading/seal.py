"""Close both comparisons and verify the actual pixels before opening an answer field."""

from __future__ import annotations
from collections import Counter
import os
import sys
from time import perf_counter
from equisymbol import scan_plane as p
from research.glyph_law.inputs import bounds
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows
from . import enroll as e, inference as core, retain, larger, witness
from .archives import PUBLIC

OUT = PUBLIC / "freeze.json"


def origins(native, timed, large, retained):
    main = core.verified(native)
    clock = core.verified(timed, core.CLOCK)
    retain.check(retained)
    if (
        main["binding"] != clock["binding"]
        or clock["original"] != native
        or not large
        or sha(larger.OUT) != large
        or main["binding"]["bundle"] != read(retain.OUT)["binding"]["bundle"]
    ):
        raise ValueError("Unmatched eligibility")
    q = read(larger.OUT)
    b = main["binding"]
    if (
        not q["complete"]
        or q["answers"] != sha(larger.OUTPUT)
        or b["requests"] != q["requests"]
        or q["binding"] != larger.identity(b["roster"])
    ):
        raise ValueError("Comparator not sealed")
    return dict(
        pins=[native, timed, large, retained],
        roster=b["roster"],
        bundle=b["bundle"],
        requests=b["requests"],
        protocol=e.RULE,
        verifier=sha(__file__),
    )


def check(pin):
    if not __debug__ or not pin or sha(OUT) != pin:
        raise ValueError("Require verified external freeze")
    r = read(OUT)
    if (
        not r["complete"]
        or r["binding"] != origins(*r["binding"]["pins"])
        or r["n"] != e.N
        or r["calls"] != len(core.METHODS) * e.N
        or r["timed"] != e.PANELS
        or r["large"] != 2 * e.PANELS
    ):
        raise ValueError("Partial score panel")
    return r


def products(binding):
    baseline = read(core.ALL)
    timer = read(core.CLOCK)
    source, encoded = e.originals(binding["roster"])

    def at(rec, target):
        return list(load_rows(target, rec["files"][target.name]))

    all_pages = at(baseline, core.PAGES)
    pages = {c["page"]: c for c in all_pages}
    rows = at(baseline, core.ANSWERS)
    fresh = at(timer, core.QUICK)
    if (
        len(all_pages) != len(pages)
        or list(pages) != list(core.index(source))
        or pages.keys() != encoded.keys()
        or len(rows) != e.N
        or len(fresh) != e.PANELS
        or baseline["counts"] != core.count(rows)
        or timer["counts"] != core.compare(rows, fresh)
        or timer["fresh"] != larger.durations(fresh)
    ):
        raise ValueError("List or timing record changed")
    return source, encoded, pages, rows, fresh


def verify_native(records):
    source, encoded, pages, rows, fresh = records
    calls = 0
    effects = Counter()
    with witness.Store(core.GLYPHS) as w:
        for j, (key, cases) in enumerate(core.index(source).items()):
            alternate = cases[0]["donor"]
            specimens = [core.reconstruct(encoded[k], pages[k]) for k in (key, alternate)]
            for x in cases:
                r = rows[x["index"]]
                if (
                    r["source"] != key
                    or r["donor"] != alternate
                    or alternate != x["donor"]
                    or (r["id"], r["index"]) != (x["id"], x["index"])
                    or set(r["outputs"]) != set(core.METHODS)
                ):
                    raise ValueError("Changed request")
                marks = p.picture_query(x["question"])
                if x["query"] != p.signature(marks) or x["length"] != len(marks):
                    raise ValueError("Changed query pixels")
                for name, out in r["outputs"].items():
                    w.replay(out, specimens[int(name == "exchange")], x["length"])
                    calls += 1
                genuine = r["outputs"]["spatial"]
                for arm, item in r["outputs"].items():
                    if item.get("original") != genuine.get("original"):
                        effects[arm] += 1
            if (j + 1) % 128 == 0:
                print("verified", j + 1, calls, flush=True)
    with witness.Store(core.PIXELS) as w:
        compared = 0
        for r, x in zip(fresh, e.selected(source), strict=True):
            if (r["timing"], r["index"], r["id"]) != (x["timing"], x["index"], x["id"]):
                raise ValueError("Reordered observations")
            pid = x["page"]
            if r["optical"]["page"] != pid:
                raise ValueError("Wrong scan")
            view = core.reconstruct(encoded[pid], r["optical"])
            compared += r["optical"] == pages[pid]
            w.replay(r["reply"], view, x["length"])
    return calls, compared, dict(effects)


def main(*pins):
    os.umask(0o077)
    t = perf_counter()
    cg = bounds(10, False)
    if OUT.exists():
        raise FileExistsError("Keep first seal")
    b = origins(*pins)
    responses = larger.verify(pins[2], b["requests"])
    products0 = products(b)
    calls, identical, differences = verify_native(products0)
    if calls != 5 * e.N or len(responses) != 2 * e.PANELS:
        raise ValueError("Short comparison")
    info = dict(
        binding=b,
        calls=calls,
        n=e.N,
        large=len(responses),
        timed=e.PANELS,
        exact_camera_replay=identical,
        changed_original=differences,
        complete=True,
        cost=e.cost(cg, t),
    )
    write(OUT, info)
    print("terminal", sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
