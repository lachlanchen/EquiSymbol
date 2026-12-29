"""Keep all first-run Transfer responses. Resume only the unloaded reader."""

from collections import Counter
from time import perf_counter
from zipfile import ZipFile
import json
import sys

import torch
from equisymbol import leaf
from equisymbol.reading_on import quote
from research.reading_navigation import study as n

from . import native as runner, cmrc
from .study import c

OLD = {
    "transfer.gz": "9eb36c15122acd12647d9d9c0ce678c1c7f140c94a078d795ca9eed4eb9ba979",
    "transfer.zip": "7cbb421f945d31ee3a62e2bf9df7d7ac9d570079026e832b2e48864245a3d0c8",
}
PREVIOUS = dict(
    invocation="d32f27aeb8c7463ab6f7a0aae3d43eb2",
    phase="navigate restore before first navigation answer",
    status=1,
    elapsed_us=9893427200877 - 9892842011139,
    cpu_ns=584763917000,
    memory_peak=1282437120,
    quote="cccb3e04c66f0e8e48ff1b9c2e4635b851acedfc5a427daab0647b5395b3c558",
)


def transfer(s, items):
    tick = perf_counter()
    original = leaf.restore("cpu", study=True)
    load = perf_counter() - tick
    orders = [
        (row["id"], q["id"], form, "transfer")
        for row in items
        for q in row["questions"]
        for form in runner.FORMS["transfer"]
    ]
    cases = s.records({"files": OLD}, "transfer.gz")
    assert len(cases) == 768
    used = set()
    counts = Counter()
    with ZipFile(c.check(s.W / "transfer.zip", OLD["transfer.zip"])) as z:
        for row, key in zip(cases, orders, strict=True):
            assert tuple(row[k] for k in ("id", "question", "form", "route")) == key
            assert row["complete"] and row["status"] == "complete"
            counts[row["form"]] += 1
            assert row["files"] == row["hashes"] | {
                "reading.json": row["files"]["reading.json"]
            }
            record = json.loads(s.take(z, row["files"]["reading.json"]))
            assert (
                record["hashes"] == row["hashes"] and record["model"] == original.stamp
            )
            used.update(row["files"].values())
        assert len(used) == len(z.namelist()) and used == set(z.namelist())
        for name in z.namelist():
            s.take(z, name)
    return dict(
        forms=runner.FORMS["transfer"],
        calls=len(cases),
        entries=len(used),
        statuses={k: dict(complete=v) for k, v in counts.items()},
        framing=sum(x["frame"] for x in cases),
        seconds=sum(x["seconds"] for x in cases),
        load=None,
        verification_reload=load,
        model=original.stamp,
    )


@torch.inference_mode()
def main(task, pin, recount):
    assert task == "native"
    with cmrc.edition() as s:
        t, b = s.begin(
            task,
            s.path("reservation"),
            s.R / "native.py",
            s.R / "cmrc_resume.py",
            n.path("recount"),
            *runner.CODE,
        )
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        checked = n.read("recount", recount)
        assert (
            checked["verified"]
            and checked["decision"]["eligible"]
            and recount == quote.AUDIT
        )
        data, items = s.inputs(pin)
        logs = {"transfer": transfer(s, items)}
        print("Reopened Transfer", logs["transfer"]["calls"], flush=True)
        tick = perf_counter()
        writer = quote.load()
        load = perf_counter() - tick
        forms = runner.FORMS["navigate"]
        tests, run = runner.predict("navigate", data, items, writer, forms)
        logs["navigate"] = dict(run, load=load, model=writer.stamp, forms=forms)
        assert not torch.cuda.is_initialized()
        s.done(
            task,
            t,
            b,
            reservation=pin,
            comparison=recount,
            models=list(logs),
            runs=logs,
            calls=sum(z["calls"] for z in logs.values()),
            files=OLD | tests,
            previous=PREVIOUS,
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
