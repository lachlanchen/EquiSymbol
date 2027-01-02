"""Restore every compact request from the application. Keep both drawings of each answer."""

import sys
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
import json
from collections import Counter
from equisymbol.coherent_reading import reader, restore
from research.number_binding import study as ny
from . import study as s
from .study import c

LOG = "numbers.jsonl.gz"
INK = "numbers.zip"
ARMS = ("two", "twin", "four")


def open_arm(arm, model):
    if arm == "two":
        return reader.Reader()
    assert arm in ("four", "twin")
    patch = s.file(model, model["patch"]).read_bytes()
    change = restore.ordered(
        (patch, model["update"], model["tilt"], model["engine"], None)
    )
    return reader.Reader(
        change, release=s.file(model, model["filespec"]), model_dir=s.W
    )


def data(pin):
    source = c.read(ny.A / "emit.json", pin)
    assert source["verified"] and source["panel"] and source["count"] == 500
    c.verify(source["bindings"])
    return source, c.check(ny.W / ny.STREAMS, source["files"][ny.STREAMS])


def inputs(source, z):
    jobs = [json.loads(r) for r in z.read("jobs.jsonl").splitlines()]
    rows = c.consume(ny.W / ny.RECORDS, source["files"][ny.RECORDS])
    for i, (job, saved) in enumerate(zip(jobs, rows, strict=True)):
        if job["mode"] != "quick":
            continue
        a = saved["streams"]
        assert saved["output"]["line"] == i + 1
        yield i + 1, a.get("input"), a.get("question")


def get(z, key):
    raw = z.read(key + ".eqr")
    assert c.digest(raw) == key
    return raw


def main(pin, twin, paired):
    t, b = s.begin(
        "transfer",
        s.R / "pack.py",
        s.R / "transfer.py",
        s.path("pack"),
        s.path("repack"),
        "tools/read_glyphs.py",
        "equisymbol/coherent_reading/reader.py",
        "equisymbol/coherent_reading/restore.py",
        c.check(ny.A / "emit.json", paired),
        "research/number_binding/study.py",
    )
    model = s.follow("pack", pin)
    other = s.follow("repack", twin)
    assert (
        model["start"] == other["start"]
        and model["lens"] == other["lens"] == s.LENS
        and model["source"] == "fit"
        and other["source"] == "control"
    )
    source, records = data(paired)
    ledger = []
    present = set()
    cost = {}
    finished = Counter()
    with ZipFile(records) as z, ZipFile(
        s.W / INK, "x", compression=ZIP_DEFLATED
    ) as out:
        cases = list(inputs(source, z))
        assert len(cases) == 250
        for arm in ARMS:
            start = perf_counter()
            with open_arm(arm, other if arm == "twin" else model) as active:
                loaded = perf_counter() - start
                for k, (line, p, q) in enumerate(cases):
                    rec = dict(line=line, p=p, q=q, arm=arm)
                    ledger.append(rec)
                    if not p or not q:
                        rec["error"] = "missing_input"
                        continue
                    tick = perf_counter()
                    try:
                        result = active.read(get(z, p), get(z, q))
                    except ValueError as exc:
                        rec["error"] = str(exc)
                    else:
                        key = c.digest(result.eqr)
                        assert result.record["eqr_sha256"] == key
                        if arm != "two":
                            assert result.record["accepted"] is None
                        if key not in present:
                            present.add(key)
                            out.writestr(key + ".eqr", result.eqr)
                        rec.update(packet=key, answer=result.text, detail=result.record)
                        finished[arm] += 1
                    rec["seconds"] = perf_counter() - tick
                    if (k + 1) % 25 == 0:
                        print(arm, k + 1, round(perf_counter() - start, 2), flush=True)
            cost[arm] = dict(open_s=loaded, total_s=perf_counter() - start)
    assert len(ledger) == 250 * len(ARMS)
    files = {LOG: c.rows(s.W / LOG, ledger), INK: c.sha(s.W / INK)}
    s.finish(
        "transfer",
        t,
        b,
        pack=pin,
        repack=twin,
        quantities=paired,
        files=files,
        requests=len(ledger),
        complete=finished,
        streams=len(present),
        timing=cost,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
