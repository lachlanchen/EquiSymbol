"""Verify the source marks and bind every estimate before joining the old grades."""

from __future__ import annotations

from collections import Counter, defaultdict
import sys
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np

from equisymbol import ink_confidence as ic
from research.document_reading import enroll as e, inference as old, witness
from research.page_memory import documents as d
from . import study as s, fit

DATA = s.LOCAL / "scores.gz"


def time_report(ns):
    assert ns and min(ns) > 0
    return dict(
        n=len(ns),
        total_s=sum(ns) / 1e9,
        median_ms=float(np.median(ns) / 1e6),
        p90_ms=float(np.quantile(ns, 0.9) / 1e6),
    )


def check_source(sheet, result, stored):
    """Match the page address, all raw pixels, proposed ink, signed code and spelling."""
    if result["status"] != "ok":
        assert result["stop"] == "missing" and not result["text"]
        return
    assert result["stop"] == "interval"
    for key in ("original", "visual"):
        blob = stored.read(result[key])
        assert s.c.digest(blob) == result[key]
        assert len(witness.restore(blob)) == result["end"] - result["start"]
    if result["camera"] != "scan":
        assert result["camera"] == "lines"
        return
    a, b = result["start"], result["end"]
    portion = sheet.slice(a, b)
    for k in ("locations", "word", "text", "unknown", "changed"):
        assert result[k] == portion[k]
    assert result["codes"] == witness.codes(portion["codes"])
    for k in ("original", "visual"):
        assert witness.pack(portion[k]) == stored.read(result[k])


def estimate(model, saved, signals):
    start = perf_counter_ns()
    score = ic.assess(model, saved, signals)
    return dict(values=score, ns=perf_counter_ns() - start)


def main(pin):
    tick, b = s.begin(
        "score",
        s.path("fit"),
        s.CODE,
        d.OUT,
        old.ALL,
        e.PUBLIC,
        *d.SOURCES,
        "research/document_reading/enroll.py",
        "research/document_reading/align.py",
        "equisymbol/scan_plane.py",
        "equisymbol/scan.py",
        "equisymbol/scan_vision.py",
    )
    f = s.read("fit", pin)
    fitted = ic.restore(fit.STATE, f["files"][fit.STATE.name], s.PAGE)
    native, replies, clocks = d.saved(s.READ)
    assert (
        native["bindings"]["model"] == s.RELEASE
        and native["bindings"]["pages"] == s.VAL
    )
    rows, images = e.originals(s.VAL)
    camera = s.c.read(old.ALL, s.CAMERAS)
    assert camera["complete"] and camera["binding"]["roster"] == s.VAL
    grouped = old.index(rows)
    sweeps = defaultdict(list)
    for item in clocks:
        sweeps[item["index"]].append(item)
    assert len(sweeps) == e.PANELS and len(clocks) == 3 * e.PANELS
    results = [None] * e.N
    timing = []
    per_page = []
    source = list(old.load_rows(old.PAGES, camera["files"][old.PAGES.name]))
    assert list(grouped) == [z["page"] for z in source]
    with ZipFile(d.IMAGES) as stored:
        for k, m in enumerate(source):
            address = m["page"]
            sheet = old.reconstruct(images[address], m)
            assert m["pixels"] == grouped[address][0]["pixels"]
            start = perf_counter_ns()
            signals = (
                ic.Signals.open(sheet.page, sheet.words) if not sheet.failure else None
            )
            per_page.append(perf_counter_ns() - start)
            for r in grouped[address]:
                i = r["index"]
                record = replies[i]
                assert results[i] is None and all(
                    record[f] == r[f] for f in ("index", "page", "id")
                )
                z = record["outputs"]["page"]["auto"]
                check_source(sheet, z, stored)
                est = estimate(fitted, z, signals)
                trial = []
                for j, row in enumerate(sweeps.get(i, ())):
                    assert row["sweep"] == j and r["timing"] == row["timing"]
                    assert old.outcome(row["reply"]) == old.outcome(z)
                    reading = estimate(fitted, row["reply"], signals)
                    trial.append(dict(sweep=j, original_ns=row["ns"], **reading))
                    timing.append(reading["ns"] + per_page[-1])
                keys = ("id", "page", "index", "clean", "document", "timing")
                results[i] = dict(
                    **{f: r[f] for f in keys},
                    camera=z["camera"],
                    status=z["status"],
                    original=z.get("original"),
                    visual=z.get("visual"),
                    site=z.get("start"),
                    stop=z["stop"],
                    observations_ns=per_page[-1],
                    **est,
                    repeats=trial,
                )
            if (k + 1) % 300 == 0:
                print("sources", k + 1, flush=True)
    assert None not in results and len(timing) == 768
    assert sum(x["clean"] for x in results) == 1897
    assert all(0 <= p <= 1 for x in results for p in x["values"].values())
    s.c.rows(DATA, results)
    s.end(
        "score",
        tick,
        b,
        [DATA],
        fit=pin,
        reader=s.PAGE,
        old=s.READ,
        pages=len(source),
        panel=e.PANELS,
        requests=len(results),
        camera=dict(Counter(i["camera"] for i in results)),
        eligible=sum(i["camera"] == "scan" and i["status"] == "ok" for i in results),
        overhead=dict(
            page=time_report(per_page),
            request=time_report([x["ns"] for x in results]),
            timed_including_page=time_report(timing),
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
