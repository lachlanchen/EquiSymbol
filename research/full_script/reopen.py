"""Reopen all source intervals and every nominal camera shape before scoring."""

from collections import Counter
from hashlib import sha256
import sys
from zipfile import ZipFile

from equisymbol.full_script import alphabet as a
from equisymbol.coherent_reading.reader import Reader
from equisymbol.paired_stream import PairedStrip
from research.answer_runs import course, emit, verify
from . import study as s, responses as r
from .study import previous as p, c

CODE = [*r.CODE, s.R / "reopen.py", p.R / "verify.py"]


def spectrum(table):
    count = len(table.ink.names)
    digest = sha256()
    batches = 0
    with Reader() as eye:
        for i in range(2, count, 120):
            ids = tuple(range(i, min(i + 120, count)))
            raw = table.ink.packet(ids)
            v = eye.read(raw)
            assert PairedStrip.loads(v.eqr) == PairedStrip.loads(raw)
            assert table.observed(v.eqr) == ids
            assert v.text == "".join(table.ink.names[j] for j in ids)
            for k in ids:
                action = table.abc.indices[(k,)]
                value, cells = table.abc.feedback(table.ink, action)
                assert tuple(cells) == (k,) and action == value
            digest.update(sha256(v.eqr).digest())
            batches += 1
    return dict(batches=batches, marks=count - 2, packets=digest.hexdigest())


def main(pin):
    t, b = s.begin("verification", *CODE, c.check(s.path("responses"), pin))
    doc = s.read("responses", pin)
    old = p.read("outputs", doc["outputs"])
    source = p.read("camera", doc["camera"])
    small = course.tapes()
    wide = a.expand(small)
    assert doc["alphabet"] == a.manifest(small, wide)
    physical = spectrum(wide)
    stats = Counter()
    extra = Counter()
    totals = Counter()
    novelty = Counter()
    seen = set()
    reached = set()
    roster = list(r.inputs(source, small, wide))
    assert r.stats(roster) == doc["fields"]
    groups = list(emit.groups([v[0] for v in roster]))
    impacted = {i for g in groups if any(roster[h][-1] for h in g) for i in g}
    with ZipFile(p.file(old, emit.FILES)) as base, ZipFile(
        s.file(doc, r.ART)
    ) as current:

        def load(z, key):
            item = z.read(key + ".eqr")
            assert c.digest(item) == key
            return item

        def recover(key):
            seen.add(key + ".eqr")
            return load(current, key)

        units = zip(roster, p.rows(old, emit.BOOK), s.rows(doc, r.RECORDS), strict=True)
        for i, ((before, after, new), prior, row) in enumerate(units):
            key, e, _ = after
            assert (
                key["case"] == prior["case"]
                and i == prior["index"] == row["index"] == key["index"]
            )
            assert (
                row["changed"] == new
                and row["unknown"] == e.blocked()
                and row["positions"] == len(e.line)
            )
            assert row["missing"] == (not e.within)
            ans = row["reply"]
            control = row["control"]
            earlier = prior["arms"]["trained_page"]
            assert bool(control) == (not new and i in impacted and e.within)
            if control:
                verify.check(after, recover, control, "page", wide, extra, None)
                totals["checked_controls"] += 1
                totals["same_controls"] += int(
                    all(
                        control[k] == earlier[k]
                        for k in ("packet", "quote", "stop", "interval")
                    )
                )
            if not new:
                assert ans == earlier and not row["missing"]
                verify.check(
                    before, lambda h: load(base, h), ans, "page", small, stats, None
                )
                totals["inherited"] += 1
            else:
                totals["new_input"] += 1
                if row["missing"]:
                    assert not ans
                    continue
                verify.check(after, recover, ans, "page", wide, stats, None)
                totals["same_reply"] += int(
                    ans["packet"] == earlier["packet"]
                    and ans["stop"] == earlier["stop"]
                )
                if ans["packet"]:
                    keys = wide.ink.reopen(recover(ans["packet"]))
                    beyond = [v for v in keys if v >= len(small.ink.names)]
                    reached.update(beyond)
                    novelty["contains"] += int(bool(beyond))
                    novelty["cells"] += len(beyond)
                    novelty["replies"] += 1
        assert seen == set(current.namelist()) and len(seen) == doc["unique"]
    assert totals["inherited"] + totals["new_input"] == doc["fields"]["pairs"]
    print(physical, totals, novelty, flush=True)
    s.finish(
        "verification",
        t,
        b,
        responses=pin,
        camera=doc["camera"],
        outputs=doc["outputs"],
        physical=physical,
        checks=dict(stats),
        parity=dict(totals),
        controls=dict(extra),
        extension=dict(novelty, unique=len(reached)),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
