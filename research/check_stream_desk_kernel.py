"""The photo, question and actual complete reply through both field backends."""

import os
import statistics
import sys
from time import perf_counter

from research import check_stream_drawing_desk as browser
from radial.stream_fast_field import compiled
from radial.stream_portable_ink import load
from radial.stream_exchange import loads
from radial.stream_sign_readings import native

OUT = browser.questions.OUT / "projection.json"


def main(cpu_number, path, pin, receipt):
    start = perf_counter()
    limits = browser.cpu()
    os.sched_setaffinity(0, {int(cpu_number)})
    assert __debug__ and not OUT.exists() and browser.sha(browser.PUBLIC) == receipt
    source = browser.read(browser.PUBLIC)
    joint = native()
    pages = []
    for key, lang, x, _, _ in browser.records(source["score"], source["recount"], source["readings"]):
        f = browser.PRIVATE / f"{key}-{lang}-png.eqg"
        assert browser.sha(f) == source["receipts"][f.name]
        pages += [
            browser.Folio((browser.questions.decoded(x),)),
            joint.alphabet.spelling.render(x["questions"][lang].encode()),
            joint.read(loads(f.read_bytes(), joint)).cells,
        ]
    t = perf_counter()
    base = load(path, pin)
    base_load = perf_counter() - t
    t = perf_counter()
    fast = load(path, pin, fast=True)
    lib, code = compiled()
    fast_load = perf_counter() - t
    group = [base, fast]
    times = [[], []]
    sample = None
    for i in (0, 1, 1, 0, 0, 1, 1, 0):
        t = perf_counter()
        values = [group[i].convey(page) for page in pages]
        times[i].append(perf_counter() - t)
        print(i, times[i][-1], flush=True)
        assert all(v.restored == page for v, page in zip(values, pages, strict=True))
        if sample is None:
            sample = values
        for a, b in zip(sample, values, strict=True):
            assert a.packets == b.packets and a.positions == b.positions
    mid = [statistics.median(x) for x in times]
    print(mid, flush=True)
    browser.write(
        OUT,
        dict(
            source=receipt,
            camera=pin,
            pages=len(pages),
            cells=sum(map(len, pages)),
            core=int(cpu_number),
            packets=sum(len(x.packets) for x in sample),
            hashes=[x.receipt()["sha256"] for x in sample],
            files={
                p: browser.sha(p)
                for p in [
                    "research/check_stream_desk_kernel.py",
                    "radial/stream_desk.py",
                    "radial/stream_portable_ink.py",
                    "radial/stream_fast_field.py",
                    "radial/stream_field_cpu.c",
                ]
            },
            compiled=code,
            seconds_by_backend=times,
            loads=[base_load, fast_load],
            medians=mid,
            speed_ratio=mid[0] / mid[1],
            cost=browser.receipt(limits, start),
        ),
    )
    print(browser.sha(OUT))


if __name__ == "__main__":
    main(*sys.argv[1:])
