"""Commit a policy path using only the original visual questions and episode boundaries."""

from time import perf_counter
from zipfile import ZipFile
import sys
import torch
import numpy as np

from equisymbol.conditional_reader import score
from equisymbol.context_weights import Choice
from research.conditional_reading import seal, emit as e
from . import study as s, fit
from .study import c

OUTPUT = "routes.gz"


def clean():
    doc = s.old.read("read-full", s.RUN)
    receipt = s.old.read("seal", s.SEAL)
    assert receipt["verified"] and s.RUN == receipt["runs"]["full"]
    with ZipFile(s.old.file(doc, "read-full/packets.zip")) as archive:
        for view in e.ORIGINAL:
            for value in seal.scan(doc, "input", view):
                fields = dict(
                    i=value["i"],
                    turn=value["turn"],
                    panel=e.panel(view, value["scope"]),
                    source=value["media"],
                    query=value["query"],
                    index=value.get("ordinal"),
                    missing=bool(value["failure"]),
                )
                data = None
                if not fields["missing"]:
                    raw = archive.read(value["input"])
                    assert c.digest(raw) == value["input"]
                    n = value["question"]
                    assert 1 <= n <= 256 and len(raw) == 2 * (value["n"] + n)
                    fields["register"] = c.digest(raw[: 2 * n])
                    fields["marks"] = n
                    data = np.frombuffer(raw, "<u2")
                yield fields, data


def endpoint(r):
    return r["panel"], r["i"]


def follow(rows, values, displacement):
    mem = Choice()
    previous = False
    out = []
    for doc in rows:
        index = doc["index"]
        if index is None or index == 1:
            mem = Choice()
            previous = False
        if doc["missing"]:
            assert index is None
            out.append(None)
            continue
        here = endpoint(doc)
        entries = values[displacement[here] if displacement else here]
        signal = entries[min(doc["turn"], len(entries) - 1)]
        mem = mem.next(signal)
        assert int(index) == mem.seen
        out.append(
            dict(
                motion=mem.motion, total=mem.total, entered=mem.motion and not previous
            )
        )
        previous = mem.motion
    return out


def collect(model):
    values = {}
    rows = []
    elapsed = 0.0
    for entry, array in clean():
        t = perf_counter()
        v = score(model, array, entry["marks"]) if array is not None else 0.0
        elapsed += perf_counter() - t
        group = values.setdefault(endpoint(entry), [])
        assert len(group) == entry["turn"]
        group.append(v)
        rows.append(dict(**entry, score=v))
    assert len(rows) == 10379
    assert sum(e["missing"] for e in rows) == 76
    direct = follow(rows, values, None)
    displaced = follow(rows, values, e.cycle(values))
    results = [
        dict(**row, own=a, displaced=b)
        for row, a, b in zip(rows, direct, displaced, strict=True)
    ]
    return results, elapsed


@torch.inference_mode()
def main(pin):
    t, b = s.begin(
        "routes",
        s.R / "routes.py",
        s.R / "fit.py",
        s.old.R / "seal.py",
        s.old.R / "emit.py",
        s.old.path("seal"),
        s.old.path("read-full"),
        c.check(s.path("fit"), pin),
        s.E / "conditional_reader.py",
    )
    torch.set_num_threads(1)
    model = fit.restore(s.read("fit", pin))
    cases, elapsed = collect(model)
    size = c.rows(s.W / OUTPUT, cases)
    assert list(c.consume(s.W / OUTPUT, size)) == cases
    s.finish(
        "routes",
        t,
        b,
        files={OUTPUT: size},
        fit=pin,
        source=s.RUN,
        n=len(cases),
        calls=sum(not r["missing"] for r in cases),
        entered=sum(bool(r["own"] and r["own"]["entered"]) for r in cases),
        seconds=elapsed,
    )


if __name__ == "__main__":
    main(sys.argv[1])
