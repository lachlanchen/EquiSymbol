"""Shared input, independently calculated answers with every physical operand."""

from pathlib import Path
import os
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import torch
from equisymbol import responsive_page as live
from research.reading_quantities import emit, study as parent
from . import study as s
from .study import c


def sources(panel):
    rows = list(s.rows(panel, "inputs.gz"))
    with ZipFile(s.file(panel, "pages.zip")) as archive:

        def read(k):
            if k is None:
                return None
            v = archive.read(k)
            assert c.digest(v) == k
            return v

        for row in rows:
            modes = ["typed", "pictured"]
            if row["corpus"] == "math" and row["mate"] is not None:
                modes.append("moved")
            elif row["corpus"] == "switch":
                other = rows[row["mate"]]
                assert other["mate"] == row["i"] and other["passage"] == row["passage"]
                assert (
                    row["group"] == other["group"]
                    and other["question"] != row["question"]
                )
            for v in modes:
                page = rows[row["mate"]] if v == "moved" else row
                if v == "moved":
                    assert page["group"] != row["group"]
                p = page["passage"] if v == "typed" else read(page["page"])
                q = row["question"] if v == "typed" else read(row["prompt"])
                yield (
                    dict(
                        i=row["i"],
                        id=row["id"],
                        group=row["group"],
                        corpus=row["corpus"],
                        mate=row["mate"],
                        view=v,
                        page=c.digest(p) if p else None,
                        prompt=c.digest(q) if q else None,
                    ),
                    p,
                    q,
                )


def evidence(pin):
    proof = parent.read("check", pin)
    assert proof["verified"]
    result = parent.read("result", proof["result"])
    freeze = parent.read("freeze", result["freeze"])
    assert freeze["verified"]
    fit = parent.read("read", freeze["read"])
    assert fit["files"] == freeze["files"]
    return fit


@torch.inference_mode()
def main(pin, previous):
    tick, b = s.begin(
        "read",
        s.path("panel"),
        *emit.prev.dependencies(),
        parent.path("check"),
        parent.path("result"),
        parent.path("freeze"),
        parent.path("read"),
    )
    panel = s.read("panel", pin)
    fit = evidence(previous)
    readers = {"retained": live.Reader.load(s.PARENT, pin=s.PIN)}
    for arm in s.ARMS:
        k = arm + ".json"
        readers[arm] = live.Reader.load(parent.file(fit, k), pin=fit["files"][k])
    assert len({r.cuts for r in readers.values()}) == 1
    with TemporaryDirectory(dir=s.W) as tmp:
        folder = Path(tmp)
        start = perf_counter()
        with ZipFile(folder / emit.INK, "x") as bank:
            reporter = emit.prev.Recorder(bank)
            values = list(emit.infer(readers, sources(panel), reporter))
        elapsed = perf_counter() - start
        files = {
            emit.INK: c.sha(folder / emit.INK),
            emit.LOG: c.rows(folder / emit.LOG, values),
        }
        assert not any((s.W / k).exists() for k in files)
        for k in files:
            os.rename(folder / k, s.W / k)
    s.finish(
        "read",
        tick,
        b,
        panel=pin,
        previous=previous,
        verified=True,
        views=len(values),
        outputs=len(s.ALL) * len(values),
        seconds=elapsed,
        files=files,
        cuts=fit["cuts"],
        images=len(reporter.images.stored),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
