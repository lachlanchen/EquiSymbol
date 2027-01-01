"""Cover every method and position. Reopen every output packet and its original crop."""

from collections import Counter
import sys
from zipfile import ZipFile

from research.stream_camera import seal as replay
from . import emit as p, study as s
from .study import c


def fields(validator, req, row, base):
    own = row["fields"]
    assert len(own) == 3
    for j, (b, picture) in enumerate(zip(own, [req[3], *req[4]], strict=True)):
        if b is None:
            assert base is None or base[j] is None
            continue
        restored = validator.check(b, "tape", False)
        replay.bounds(validator(b["boxes"]), len(restored), replay.photo(picture))
        assert b["changed"] == b["costs"].get("edits", 0)
        if base is not None:
            assert base[j] is not None and base[j]["boxes"] == b["boxes"]
        assert b["costs"].get("edits", 0) <= b["costs"].get("positions", 0)
    for j, event in enumerate(row["events"], 1):
        if event["stop"] == "complete":
            assert own[0]["tape"] == event["page"]
            assert own[0]["boxes"] == event["cuts"]
            assert own[j]["tape"] == event["question"]
            assert own[j]["boxes"] == event["query_cuts"]


def verify(doc, pop):
    counts = Counter()
    appearances = Counter()
    bank = replay.bank()
    led = s.rows(doc, p.LOG)
    calls = 0
    with ZipFile(s.file(doc, p.ZIP)) as z:
        validator = replay.Packets(z)
        for i, (group, swap, index, req) in enumerate(p.schedule(pop, True)):
            triple = [next(led) for _ in range(3)]
            assert [r["method"] for r in triple] == [
                s.SESSIONS[(i + j) % 3] for j in range(3)
            ]
            plain = next(r for r in triple if r["method"] == "local")["fields"]
            for row in triple:
                assert (row["group"], row["displaced"], row["read"]) == (
                    group,
                    swap,
                    index,
                )
                fields(validator, req, row, plain)
                validator.run(req, row, bank)
                appearances[row["method"], group] += 1
                calls += sum(
                    f["costs"].get("groups", 0) for f in row["fields"] if f is not None
                )
        assert next(led, None) is None
        assert len(z.namelist()) == doc["blobs"] and set(z.namelist()) == validator.keys
        counts.update(validator.n)
    assert appearances == Counter(
        {(k, g): pop["selected"] * 2 for k in s.SESSIONS for g in p.TRIALS}
    )
    assert calls == doc["traffic"]["dense_groups"] > 0
    assert all(
        counts[k] == doc["traffic"].get(k, 0)
        for k in ("sessions", "complete", "unavailable")
    )
    assert (
        counts["learned"] + counts["quoted"]
        == counts["complete"]
        == counts["answered_pixels"] // 2
    )
    assert 2 * counts["sessions"] == counts["complete"] + counts["unavailable"]
    return counts


def main(pin):
    t, b = s.begin(
        "freeze",
        *p.bindings(),
        s.R / "freeze.py",
        "research/stream_camera/seal.py",
        c.check(s.path("read"), pin),
    )
    doc = s.read("read", pin)
    name, model = p.selection(doc["selection"])
    assert (doc["name"], doc["model"]) == (name, model)
    earlier = p.parent
    fit = earlier.hand.read(name, model) if name == "hands" else s.ph.read(name, model)
    expected = earlier.ref.read("read", s.ph.ARCHIVE)
    assert doc["network"] == fit["files"][name + ".safetensors"]
    assert doc["reader"] == expected["model"] and doc["strength"] == expected["step"]
    pop = s.read("population", doc["population"])
    totals = verify(doc, pop)
    s.finish(
        "freeze",
        t,
        b,
        population=doc["population"],
        selection=doc["selection"],
        name=name,
        model=model,
        read=pin,
        totals=totals,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
