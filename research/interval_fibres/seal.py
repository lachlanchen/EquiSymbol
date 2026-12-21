"""Authenticate the exact prints and every output first, without access to answer keys."""

from __future__ import annotations
from collections import Counter, defaultdict
from contextlib import ExitStack
from zipfile import ZipFile
import sys

from research.stream_exam_kit import load_rows
from research.visual_reading import replay
from . import emit as e, study as s
from .study import c


def validate(pin):
    if not __debug__:
        raise RuntimeError("Require checks")
    v, b = s.read("emit", pin)
    book, docs, photos, pages = e.sources()
    assert e.binding(book).items() <= b.items() and pages == v["pages"]
    assert (
        set(v["arms"]) == set(s.ARMS) and v["complete"] and v["articles"] == len(docs)
    )
    assert set(v["files"]) == set(e.ASSETS)
    for k, digest in v["files"].items():
        c.check(e.FOLDER / k, digest)
    b.update(s.bind(s.R / "seal.py", "research/visual_reading/replay.py"))

    def rows(kind):
        return iter(load_rows(e.FOLDER / kind, v["files"][kind]))

    calls, clocks = rows("calls.gz"), rows("clock.gz")
    outcomes = defaultdict(list)
    media = dict(crops=set(), answers=set(), pages=set())

    def require(r):
        assert r["length"] > 0 and r["question"]
        if r.get("scan"):
            media["crops"].add(r["scan"])
        if r["error"] is not None:
            assert r["error"] in ("width", "camera") and "evidence" not in r
        else:
            assert (
                r.get("scan")
                and 0 < r["right"] - r["left"] <= 96
                and 0 < r["score"] <= 1.00001
            )
            media["answers"].update((r["evidence"], r["visual"]))

    clock = 0
    fingerprint = replay.hash_cells(replay.stamps())
    for name in s.ARMS:
        meta = v["arms"][name]
        assert meta["register"] == fingerprint
        block = []
        for address in e.old.work(docs, photos, name):
            row = next(calls)
            assert row == address | replay.price(row) | dict(reply=row["reply"])
            media["pages"].add(row["raster"])
            require(row["reply"])
            row["timing"] = []
            block.append(row)
            outcomes[address["id"]].append(row)
        assert meta["calls"] == len(block) == 8 * len(docs)
        assert meta["counts"] == Counter(
            row["reply"]["error"] or "returned" for row in block
        )
        for sweep, i in e.q.sweeps(block):
            cost = next(clocks)
            replay.price(cost)
            assert (cost["sweep"], cost["index"], cost["camera"]) == (sweep, i, name)
            assert cost["verified"] == (cost["difference"] is None)
            if not cost["verified"]:
                require(cost["difference"])
            block[i]["timing"].append(cost)
        paid = [cost for row in block for cost in row["timing"]]
        assert len(paid) == meta["timed"] == e.q.expected(docs)
        assert sum(not r["verified"] for r in paid) == meta["changed"]
        clock += len(paid)
    assert next(calls, None) is next(clocks, None) is None
    assert clock == v["clock"] and v["calls"] == sum(map(len, outcomes.values()))
    assert set(outcomes) == {d["id"] for d in docs}
    return v, b, docs, photos, outcomes, media


def archives(stack):
    return {
        k: stack.enter_context(ZipFile(file))
        for k, file in (
            ("answers", e.FOLDER / "answers.zip"),
            ("pages", e.PAGES),
            ("crops", e.FOLDER / "crops.zip"),
        )
    }


def catalog(z, names):
    assert len(names) == len(z.namelist()) and set(z.namelist()) == names
    total = 0
    for k in z.namelist():
        payload = z.read(k)
        assert c.digest(payload) == k
        total += len(payload)
    return dict(entries=len(names), decompressed_bytes=total)


def main(pin):
    t = s.start("seal", cpu=True)
    v, b, docs, photos, outcomes, media = validate(pin)
    with ExitStack() as stack:
        parts = {k: catalog(z, media[k]) for k, z in archives(stack).items()}
    s.save(
        "seal",
        t,
        b,
        checked=True,
        parts=parts,
        arms=list(s.ARMS),
        articles=len(docs),
        calls=v["calls"],
        timings=v["clock"],
        frequency=dict(Counter(d["key"] for d in docs)),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
