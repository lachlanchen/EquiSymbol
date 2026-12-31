"""Reconstruct decisions, positions and the question splice before consulting any labels."""

from collections import Counter
from functools import lru_cache
import sys
from zipfile import ZipFile
from radial.stream_folio import Folio
from equisymbol import linked_question as join
from research.answer_address import seal as physical
from . import emit, study as s
from .study import c


class Ink:
    def __init__(self, archive):
        self.z = archive
        self.known = physical.old.Pictures(archive)
        self.count = Counter()
        self.ink = lru_cache(36)(lambda k: join.marks(self.blob(k), limit=4096))

    def blob(self, k):
        return physical.old.verify_blob(self.z, k)

    def same(self, key, cells):
        assert self.ink(key) == cells
        self.count["same"] += 1

    def reading(self, r, rec, action, view, cuts):
        if "error" in rec:
            assert rec["error"] in ("camera", "insertion", "no_bridge")
            assert "event" not in rec
            self.count[rec["error"]] += 1
            return
        typed = view == "typed"
        page = (
            r[{"first": "first", "direct": "together"}.get(action, "second")]
            if typed
            else None
        )
        event = rec["event"]
        status = physical.check(event, rec, self.known, cuts, page)
        src, read, q = [self.ink(rec[k]) for k in ("page", "proposed", "prompt")]
        assert len(src) == len(read) == rec["length"]
        assert len(q) == rec["prompt_length"]
        if typed:
            assert src == read == join.marks(page, 4096)
            if action in ("first", "direct"):
                assert q == join.marks(r["prompt" if action == "first" else "whole"])
        if event["response"] is not None:
            for operand in event["response"]["operands"]:
                a, b = operand["start"], operand["stop"]
                for observed, tag in ((src, "source"), (read, "read")):
                    self.same(operand[tag]["packet"], Folio(observed.cells[a:b]))
        self.count["ok"] += 1
        self.count["result_" + status] += 1


def bridge(rec, event):
    if event is None or event["response"] is None:
        assert rec == dict(error="no_bridge")
        return None
    expected = event["response"]["output"]["packet"]
    assert rec["bridge"] == expected and rec.get("error") != "no_bridge"
    return expected


def insert(ink, r, result, k):
    left = join.marks(r["prefix"])
    right = join.marks(r["suffix"])
    received = ink.ink(k)
    got = Folio(left.cells + received.cells + right.cells)
    if result.get("error") == "insertion":
        assert len(got) > 256 or not len(received)
        return
    start = len(left)
    assert 0 < len(received) and len(got) == result["size"] <= 256
    assert result["interval"] == [start, start + len(received)]
    ink.same(result["submitted"], got)
    if "prompt" in result:
        ink.same(result["prompt"], got)
    ink.count["splices"] += 1
    ink.count["transferred"] += len(received)


def verify(pop, ledger, archive, cuts, oracle=None):
    requests = emit.requests(pop)
    n = len(requests)
    assert len(ledger) == n * len(emit.VIEWS)
    probes = emit.PROBES if oracle is None else ("oracle",)
    ink = Ink(archive)
    with ZipFile(s.file(pop, emit.data.MEDIA)) as pages:
        assert pages.testzip() is None
        assert set(pages.namelist()) == {
            v for row in requests for v in row["images"].values()
        }
        for k in pages.namelist():
            assert c.digest(pages.read(k)) == k
    for j, row in enumerate(ledger):
        r = requests[j % n]
        v = emit.VIEWS[j // n]
        assert (row["i"], row["id"], row["view"]) == (r["i"], r["id"], v)
        assert set(row["rows"]) == set(probes)
        for probe, part in row["rows"].items():
            assert set(part) == set(s.ARMS)
            if probe in ("first", "direct"):
                assert (
                    len({(z.get("page"), z.get("prompt")) for z in part.values()}) == 1
                )
            for arm, rec in part.items():
                if probe == "oracle":
                    k = rec["bridge"]
                    ink.same(k, join.marks(oracle[r["i"]]))
                    insert(ink, r, rec, k)
                if probe in ("via", "exchanged"):
                    source = ledger[j if probe == "via" else j ^ 1]["rows"]["first"][
                        arm
                    ]
                    k = bridge(rec, source.get("event"))
                    if k is not None:
                        insert(ink, r, rec, k)
                ink.reading(r, rec, probe, v, cuts)
        if j % 32 == 0:
            print("physical", j, dict(ink.count), flush=True)
    total = len(ledger) * len(s.ARMS) * len(probes)
    assert total == sum(
        ink.count[k] for k in ("ok", "camera", "no_bridge", "insertion")
    )
    ink.ink.cache_clear()
    return dict(total=total, counts=dict(ink.count), unique=len(ink.known.known))


def verify_old(doc, z):
    bank = physical.old.Pictures(z)
    stats = Counter()
    for row, (item, _, _) in zip(s.rows(doc, emit.OLD), emit.panel(), strict=True):
        assert all(row[k] == v for k, v in item.items())
        stats["rows"] += 1
        if "error" in row:
            assert row["error"] in ("camera", "typeface") and "parts" not in row
            stats["misses"] += 1
            continue
        assert set(row["parts"]) == set(s.ARMS)
        for event in row["parts"].values():
            mode = physical.check(event, row, bank, doc["cuts"], None)
            stats[mode] += 1
    assert stats["rows"] == doc["retention_requests"] == 1656
    return dict(stats)


def confirm(pin):
    d = s.read("read", pin)
    assert d["verified"]
    for k in d["files"]:
        s.file(d, k)
    pop = s.read("population", d["population"])
    return d, pop


def main(pin):
    tick, b = s.begin(
        "freeze",
        s.path("read"),
        s.R / "freeze.py",
        "research/answer_address/seal.py",
        "research/paragraph_arithmetic/seal.py",
        s.R / "emit.py",
    )
    d, pop = confirm(pin)
    ledger = list(s.rows(d, emit.LOG))
    with ZipFile(s.file(d, emit.INK)) as z:
        assert z.testzip() is None
        assert len(set(z.namelist())) == len(z.namelist()) == d["stored"]
        audit = verify(pop, ledger, z, d["cuts"])
        retention = verify_old(d, z)
    s.finish(
        "freeze",
        tick,
        b,
        read=pin,
        files=d["files"],
        weights=d["weights"],
        population=d["population"],
        audit=audit,
        retention=retention,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
