"""Archive the two passes of visible answers before span and pilot comparisons."""

from collections import Counter
import sys
from research.visual_dialogue import common as c
from . import first, write, study as s, learning, reenter, project

RECORDS = s.W / "answers.jsonl.gz"


def all_results(spec):
    fit = s.read("fit", spec["fit"])
    data, meta = learning.existing(fit["reentry"])
    inputs = reenter.visits(meta)
    baseline = reenter.held(meta)
    assert len(baseline) == len(inputs) == s.N
    for i, ((_, saved, folio), x) in enumerate(
        zip(
            reenter.first_records(s.read("first", meta["first"]), data),
            baseline,
            strict=True,
        )
    ):
        assert saved == x
        r = inputs[i]
        assert r["own"]["planes"][1]["rgb"] == project.ink.visual_hash(
            project.a.visible(folio)
        )
        assert saved["images"] == [r["shown"]]
        other = inputs[r["donor"]]
        assert project.key(r, True) == project.key(other)
        assert r["exchanged"]["planes"][1] == other["own"]["planes"][1]
        if i >= s.FITTING:
            yield x
    for name in write.WHO:
        run = spec["outputs"][name]
        assert run["stamp"] == first.stamp(name, spec["bindings"])
        with write.supply(data, meta, name) as cache:
            for t, (row, out) in zip(
                cache.turns, first.walk(cache, name, run), strict=True
            ):
                mode = t["mode"]
                r = reenter.response(t, row, out, mode, run)
                assert r["images"][0] == r["shown"]
                assert len(r["images"]) == 1 + int(write.PIC[mode] != "bare")
                assert inputs[t["index"]][write.PIC[mode]] == t["variants"]["intact"]
                yield r


def read(pin, replay=False):
    rec = s.read("sealed", pin)
    rows = list(c.consume(RECORDS, rec["records"]))
    assert (
        rec["closed"]
        and len(rows) == len({(r["mode"], project.key(r)) for r in rows}) == 6 * s.PANEL
    )
    if replay:
        assert rows == list(all_results(s.read("write", rec["write"])))
    return rec, rows


def main(pin):
    tick = s.begin("sealed")
    spec = s.read("write", pin)
    bound = spec["bindings"] | s.bind(s.path("write"), s.R / "seal.py")
    rows = list(all_results(spec))
    counts = Counter(r["mode"] for r in rows)
    assert counts == dict.fromkeys(("initial",) + s.MODES, s.PANEL)
    assert len(rows) == len({(r["mode"], project.key(r)) for r in rows}) == 6 * s.PANEL
    assert all(
        1 <= r["steps"] <= 128 and (r["steps"] == 128 or r["stop"] in c.STOP)
        for r in rows
    )
    files = c.rows(RECORDS, rows)
    fit = s.read("fit", spec["fit"])
    data, meta = learning.existing(fit["reentry"])
    s.publish(
        "sealed",
        tick,
        bound,
        records=files,
        write=pin,
        visits=fit["reentry"],
        closed=True,
        counts=counts,
        historical=meta["earlier_exact"],
        course=data["course"],
        history=data["history"],
        earlier=data["earlier"],
        pilot_inputs=192,
        extra=spec["counts"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
