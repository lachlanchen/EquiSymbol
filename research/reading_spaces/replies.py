"""Ask once per view. The new writer only sees the two layers of visual marks."""

from collections import Counter, defaultdict
import sys
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
import torch
from research.letter_parts import replies as lp, print_pages as photos
from research.letter_parts.replies import (
    release,
    emit,
    learn,
    original,
    previous,
    PACKETS,
    DECISIONS,
    SHIFT,
    TYPED,
    FACE,
)
from . import study as s, capture as pre
from .study import c

WRITTEN = (*pre.BOTH, SHIFT)


def schedule(rows):
    """Cyclic donor per typeface, in the actual source order."""
    lookup = {}
    pools = defaultdict(list)
    typed = []
    for v in rows:
        key = (v["rank"], v["face"], v["mode"])
        if key in lookup or v["mode"] not in (TYPED, *pre.BOTH):
            raise ValueError("Duplicated or unknown source condition")
        if v["mode"] == TYPED:
            assert v["face"] == ""
            typed.append(v)
            pools[v["lang"]].append(v["rank"])
        lookup[key] = v
    donors = {}
    for order in pools.values():
        if len(set(order)) != len(order) or len(order) < 2:
            raise ValueError("Insufficient separate source pages")
        donors.update(zip(order, order[1:] + order[:1], strict=True))
    if len(lookup) != len(typed) * (1 + len(FACE) * len(pre.BOTH)):
        raise ValueError("Missing print view")
    for r in typed:
        i = r["rank"]
        assert donors[i] != i
        yield dict(r, source=i)
        for face in FACE:
            for mode in WRITTEN:
                donor = donors[i] if mode == SHIFT else i
                reader = "gaps" if mode == SHIFT else mode
                page = lookup[donor, face, reader]
                question = lookup[i, face, reader]
                assert question["lang"] == page["lang"] == r["lang"]
                yield dict(
                    rank=i,
                    lang=r["lang"],
                    face=face,
                    mode=mode,
                    source=donor,
                    p=page["p"],
                    q=question["q"],
                )


def examples(doc, wide):
    remembered = {}
    with ZipFile(s.file(doc, pre.PACKETS)) as z:

        def get(key):
            if key not in remembered:
                raw = photos.contents(z, key, "eqr")
                remembered[key] = (raw, wide.observed(raw))
            return remembered[key]

        for r in schedule(s.rows(doc, pre.READINGS)):
            if not r["p"] or not r["q"]:
                yield r, None, None
            else:
                page, marks = get(r["p"])
                x = wide.example(marks, get(r["q"])[1])
                yield r, x, page


@torch.no_grad()
def main(pin):
    t, b = s.begin(
        "replies",
        *previous.FILES,
        s.path("capture"),
        *lp.pre.bindings(),
        lp.s.R / "replies.py",
        s.R / "capture.py",
        c.check(original.path("fit"), release.FIT),
        s.R / "replies.py",
        gpu=True,
    )
    doc = s.read("capture", pin)
    population = s.read("population", doc["population"])
    fit = original.read("fit", release.FIT)
    assert fit["files"][learn.WEIGHTS] == release.READING
    old, wide, meta = lp.alphabet_pair()
    cases = list(examples(doc, wide))
    tally = Counter()
    log = [dict(**r, **emit.fields(x, tally), reply=None) for r, x, raw in cases]
    groups = list(emit.groups(cases))
    assert len(cases) == 9 * population["passages"]
    seen = set()
    print("requests", len(cases), "batches", len(groups), tally, flush=True)
    board = original.earlier.energy.energy()
    start = perf_counter()
    pen = lp.load(old, wide, fit)
    torch.cuda.synchronize()
    go = perf_counter()

    def run(f):
        with ZipFile(f, "w", compression=ZIP_DEFLATED, compresslevel=1) as z:

            def save(payload):
                return photos.push(z, seen, payload, "eqr")

            for j, group in enumerate(groups):
                batch = emit.interval(wide, [cases[i] for i in group])
                out = pen.batch(batch, "page")
                for i, item in zip(group, emit.collect(out, save, tally), strict=True):
                    assert not log[i]["missing"] and log[i]["reply"] is None
                    log[i]["reply"] = item
                if j == 0 or (j + 1) % 24 == 0:
                    print(
                        "replied",
                        j + 1,
                        len(groups),
                        tally["issued"],
                        round(perf_counter() - go, 3),
                        flush=True,
                    )

    files = {PACKETS: c.install(s.W / PACKETS, run)}
    torch.cuda.synchronize()
    elapsed = perf_counter() - go
    assert learn.signature(pen.net.body) == fit["terminal"]
    assert all(bool(v["missing"]) != (v["reply"] is not None) for v in log)
    assert tally["issued"] == sum(len(z) for z in groups)
    files[DECISIONS] = c.rows(s.W / DECISIONS, log)
    print(tally, elapsed, flush=True)
    s.finish(
        "replies",
        t,
        b,
        board=board,
        files=files,
        alphabet=meta,
        fit=release.FIT,
        weights=release.READING,
        capture=pin,
        batches=len(groups),
        total=len(cases),
        stats=tally,
        unique=len(seen),
        seconds=elapsed,
        load=go - start,
        rows=int(pen.net.rows.numel()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
