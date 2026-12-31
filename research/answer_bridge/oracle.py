"""After the full free-response closure, replace only the intermediate answer."""

import sys
from time import perf_counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import torch
from . import emit, freeze, study as s
from .study import c

INK = "oracle.zip"
LOG = "oracle.gz"


def references(pin):
    closed = s.read("freeze", pin)
    d, pop = freeze.confirm(closed["read"])
    assert closed["verified"] and all(
        closed[k] == d[k] for k in ("files", "weights", "population")
    )
    rows = emit.requests(pop)
    labels = list(s.rows(pop, emit.data.PRIVATE))
    for r, target in zip(rows, labels, strict=True):
        assert (target["id"], target["i"]) == (r["id"], r["i"])
        assert s.key("public", target["original"]) == r["id"]
        assert target["entity"] in r["first"] and target["final"] in r["second"]
    return d, pop, labels


@torch.inference_mode()
def main(pin):
    tick, b = s.begin(
        "oracle",
        s.path("freeze"),
        s.R / "oracle.py",
        s.R / "freeze.py",
        s.R / "emit.py",
    )
    d, pop, labels = references(pin)
    readers = emit.load(d["population"], d["weights"], {})
    assert list(readers["incoming"].cuts) == d["cuts"]
    intermediate = [row["entity"] for row in labels]
    with TemporaryDirectory(dir=s.W) as tmp:
        root = Path(tmp)
        with ZipFile(root / INK, "x") as z:
            start = perf_counter()
            bank = emit.Recorder(z)
            ledger = list(emit.generate(pop, readers, bank, intermediate))
            elapsed = perf_counter() - start
        with ZipFile(root / INK) as z:
            assert z.testzip() is None
            audit = freeze.verify(pop, ledger, z, d["cuts"], intermediate)
        files = {INK: c.sha(root / INK), LOG: c.rows(root / LOG, ledger)}
        emit.retain(root, files)
    s.finish(
        "oracle",
        tick,
        b,
        freeze=pin,
        files=files,
        audit=audit,
        seconds=elapsed,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
