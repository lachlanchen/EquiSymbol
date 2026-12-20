"""Reassemble every input and emitted glyph packet before joining target answers."""

from collections import Counter
from zipfile import ZipFile
import sys
from . import generate as g
from .generate import c, C, E, p, device, prompt, responses


def authorized(rows, pin):
    rec = c.read(E / "freeze.json", pin)
    c.verify(rec["bindings"])
    replies = {}
    assert set(rows) == set(g.ARMS)
    for arm, digest in rows.items():
        path, base = g.paths(arm)
        assert digest == rec["records"][arm]
        h = c.read(path, digest)
        for name in g.FILES:
            c.check(base / name, h["files"][name])
        raw = list(c.consume(base / g.FILES[0], h["files"][g.FILES[0]]))
        order = {x["uid"]: x for x in raw}
        if len(order) != len(raw) or len(raw) != rec["questions"]:
            raise ValueError("Lost a reply")
        replies[arm] = order
    return replies


def verify(arm, digest, source, refs, weights, inputs):
    path, base = g.paths(arm)
    r = c.read(path, digest)
    if not (
        r["bindings"] == refs
        and r["arm"] == arm
        and r["inputs"] == inputs
        and r["terminal"] == weights[arm]["terminal"]
    ):
        raise ValueError("Different inputs or weights")
    files = r["files"]
    rows = list(c.consume(base / g.FILES[0], files[g.FILES[0]]))
    times = list(c.consume(base / g.FILES[1], files[g.FILES[1]]))
    assert len(rows) == len(source) == r["n"] and len(times) == r["batches"]
    assert g.summarize(times) == r["summary"] and r["counts"] == Counter(
        x["group"] for x in source
    )
    known = set()
    idx = 0
    with ZipFile(c.check(base / g.FILES[2], files[g.FILES[2]])) as z:
        for j, (values, b) in enumerate(zip(g.plan(source), times, strict=True)):
            n = len(values)
            assert (
                b["batch"] == j
                and b["n"] == n
                and b["positions"] == sum(x["positions"] for x in values)
            )
            assert b["padded"] == n * max(x["positions"] for x in values)
            group_count = 0
            for x in values:
                row = rows[idx]
                idx += 1
                assert (
                    row["arm"] == arm
                    and row["batch"] == j
                    and x == {k: row[k] for k in x}
                )
                emitted = responses.replay(z, row, known)
                group_count += len(emitted.feedback)
            assert group_count == b["actions"]
        assert len(known) == r["distinct"] == len(z.infolist())
    assert idx == len(rows)
    print("verified", arm, len(rows), len(known), flush=True)
    return r["summary"]


def sources(inputs):
    panel, photos = p.panel(inputs)
    proc = device.pp.processor()
    with ZipFile(photos) as src:
        seen = set()
        for i, x in enumerate(panel):
            assert i == x["i"]
            photo = src.read(x["png"] + ".png")
            assert c.digest(photo) == x["png"]
            seen.add(x["png"])
            ask = prompt.request(proc, photo)
            assert (
                p.s.earlier.prior.info(ask) == x["prompt"]
                and len(ask.ids) == x["positions"]
            )
        assert len(seen) == len(src.infolist())
    return panel


def close(answer, anticipate, *pins):
    t = c.start()
    path = E / "freeze.json"
    if path.exists():
        raise FileExistsError(path)
    refs, weights, inputs = g.methods(answer, anticipate)
    panel = sources(inputs)
    records = dict(zip(g.ARMS, pins, strict=True))
    summaries = {
        arm: verify(arm, key, panel, refs, weights, inputs)
        for arm, key in records.items()
    }
    files = {
        **refs,
        **{str(g.paths(arm)[0]): pin for arm, pin in records.items()},
        **c.pins([C / "close.py"]),
    }
    c.verify(files)
    print(
        "freeze",
        c.save(
            path,
            dict(
                bindings=files,
                records=records,
                inputs=inputs,
                selection=p.meta(inputs)["selection"],
                summaries=summaries,
                questions=len(panel),
                total=len(panel) * len(g.ARMS),
                cost=c.cost(t),
            ),
        ),
    )


if __name__ == "__main__":
    close(*sys.argv[1:])
