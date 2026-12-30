"""One receipt authenticates six complete collections before any reference join."""

import sys
from . import emit as e, study as s
from .study import c


def inspect(practice, audits):
    front = s.read("practice", practice)
    assert front["verified"] and front["reader_calls"] == 24
    roster, eye = front["roster"], front["camera"]
    rendering = s.read("render", roster)
    fixture = s.read("source", rendering["source"])
    for doc in (fixture, rendering):
        for k in doc["files"]:
            s.file(doc, k)
    original = {}
    counts = {}
    figures = {}
    assert tuple(audits) == e.RUNS
    for name, signature in audits.items():
        verified = s.read("audit-" + name, signature)
        assert verified["verified"] is True
        actual = s.read(name, verified["source"])
        assert actual["stage"] == actual["arm"] + "-" + actual["language"] == name
        assert actual["camera"] == eye == verified["camera"]
        assert actual["roster"] == roster == verified["roster"]
        assert actual["model"] == verified["model"] == e.engine.old.ROOT
        assert set(actual["files"]) == {name + ".jsonl.gz", name + ".zip"}
        for k in actual["files"]:
            s.file(actual, k)
        n = verified["counts"]
        assert (
            n.get("complete", 0) + n.get("unavailable", 0)
            == 7 * e.reserve.COUNTS[actual["language"]][1]
        )
        assert verified["checks"].get("answered_pixels", 0) == 2 * n.get("complete", 0)
        original[name] = verified["source"]
        counts[name] = n
        figures[name] = actual["files"]
    size = sum(x.stat().st_size for x in s.W.glob("*"))
    assert size < 22 << 30
    return dict(
        practice=practice,
        audits=audits,
        releases=original,
        roster=roster,
        camera=eye,
        source=rendering["source"],
        counts=counts,
        addresses=figures,
        model=e.engine.old.ROOT,
        verified=True,
    )


def joined(pin):
    doc = s.read("closure", pin)
    sealed = inspect(doc["practice"], {k: doc["audits"][k] for k in e.RUNS})
    assert all(doc[k] == v for k, v in sealed.items())
    return doc


def main(practice, *signatures):
    refs = dict(zip(e.RUNS, signatures, strict=True))
    t, b = s.begin(
        "closure",
        s.R / "join.py",
        s.R / "seal.py",
        c.check(s.path("practice"), practice),
        *(c.check(s.path("audit-" + k), h) for k, h in refs.items()),
    )
    merged = inspect(practice, refs)
    s.finish(
        "closure", t, b, bytes=sum(x.stat().st_size for x in s.W.glob("*")), **merged
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
