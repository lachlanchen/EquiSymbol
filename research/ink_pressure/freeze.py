"""Open the score gate after complete closure and reproduction of earlier control replies."""

from collections import Counter
from itertools import zip_longest
import sys
from zipfile import ZipFile
from research.stream_camera import seal as replay
from research.local_glance import seal as original
from . import emit as p, study as s
from .study import c


def historical():
    source = p.ref.read("read", s.ARCHIVE)
    return (
        r
        for r in p.ref.rows(source, p.old.LOG)
        if r["method"] == "look" and r["group"] in p.EARLIER
    )


def compare(a, b):
    for k in (
        "id",
        "position",
        "view",
        "arm",
        "source",
        "questions",
        "group",
        "read",
        "displaced",
    ):
        assert a[k] == b[k], k
    assert original.hits(a) == original.hits(b)
    return max(
        abs(u.get("probability", 0) - v.get("probability", 0))
        for u, v in zip(a["events"], b["events"], strict=True)
    )


def verify(name, doc, pop, previous):
    counts = Counter()
    groups = Counter()
    worst = 0.0
    bank = replay.bank()
    stream = p.schedule(pop, name, True)
    with ZipFile(s.file(doc, doc["archive"])) as z:
        validator = replay.Packets(z)
        for planned, record in zip_longest(stream, s.rows(doc, doc["log"])):
            assert planned is not None and record is not None
            group, swapped, j, req = planned
            assert record["method"] == ("typed" if group == "typed" else name)
            assert (group, swapped, j) == (
                record["group"],
                record["displaced"],
                record["read"],
            )
            validator.run(req, record, bank)
            groups[group] += 1
            if name == "hands" and group in p.EARLIER:
                worst = max(worst, compare(next(previous), record))
                counts["historical_questions"] += 2
        if name == "hands":
            assert next(previous, None) is None
        counts.update(validator.n)
        assert (
            set(z.namelist()) == validator.keys
            and len(z.namelist()) == len(validator.keys) == doc["blobs"]
        )
    assert all(
        doc["traffic"].get(k, 0) == counts[k]
        for k in ("complete", "unavailable", "sessions")
    )
    assert counts["sessions"] == p.full(pop, name)
    assert (
        counts["learned"] + counts["quoted"]
        == counts["complete"]
        == counts["answered_pixels"] // 2
    )
    assert (
        counts["answered_pixels"] == 2 * counts["complete"]
        and counts["complete"] + counts["unavailable"] == 2 * counts["sessions"]
    )
    expected = {k: v * 2 for k, v in p.EARLIER.items()} | {
        k: pop["selected"] * 2 for k in p.TRIALS
    }
    if name == "hands":
        expected["typed"] = pop["selected"]
    assert groups == expected
    return dict(totals=counts, groups=groups, probability_drift=worst)


def main(*pins):
    readings = dict(zip(s.SESSIONS, pins, strict=True))
    files = [c.check(s.path(p.READS[name]), pin) for name, pin in readings.items()]
    t, b = s.begin(
        "freeze",
        *p.bindings(),
        *files,
        s.R / "freeze.py",
        p.ref.R / "seal.py",
        "research/stream_camera/seal.py",
    )
    plans = {name: s.read(p.READS[name], pin) for name, pin in readings.items()}
    prediction = plans["hands"]["prediction"]
    panel, models = p.selection(prediction)
    pop = s.read("population", panel)
    archived = p.ref.read("read", s.ARCHIVE)
    assert p.ref.read("check", s.RECOUNT)["verified"]
    results = {}
    for name, record in plans.items():
        assert (
            record["prediction"],
            record["population"],
            record["model"],
            record["name"],
        ) == (prediction, panel, models[name], name)
        assert (
            record["reader"] == archived["model"]
            and record["strength"] == archived["step"]
        )
        fit = (
            p.hand.read("hands", s.STOCK)
            if name == "hands"
            else s.read(name, models[name])
        )
        assert record["network"] == fit["files"][name + ".safetensors"]
        results[name] = verify(name, record, pop, historical())
        print(name, results[name]["totals"]["sessions"], flush=True)
    s.finish(
        "freeze",
        t,
        b,
        checks=results,
        readings=readings,
        models=models,
        population=panel,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
