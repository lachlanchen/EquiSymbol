"""Time instrumented stages separately on authentic training views only."""

from collections import Counter, defaultdict
from time import perf_counter
from contextlib import contextmanager
from functools import wraps
from itertools import islice
import sys
import torch
from equisymbol.ink_span import camera, answer, interval
from research.whole_intervals import reserve, course
from . import study as a
from .study import w, s, c


def pictures(d):
    train = w.read("roster", d["roster"])
    data = list(c.consume(reserve.FILE, train["files"][reserve.FILE.name]))
    source = c.consume(course.STORE / "pages.gz", d["files"]["pages.gz"])
    iterator = course.samples(data, defaultdict(Counter))
    views = []
    for raw, link in islice(zip(iterator, source, strict=True), 32):
        i, v, page, key = raw[:4]
        assert (link["i"], link["view"], link["source"]) == (i, v, key)
        views.append((page, key))
    assert len(views) == 32
    return views


@contextmanager
def stages(net, statistics):
    saved = {}

    def watch(target, member, stage):
        original = getattr(target, member)

        @wraps(original)
        def timed(*args, **kw):
            torch.cuda.synchronize()
            t = perf_counter()
            value = original(*args, **kw)
            torch.cuda.synchronize()
            statistics[stage] += perf_counter() - t
            return value

        saved[target, member] = original
        setattr(target, member, timed)

    try:
        watch(net.optical.eye, "forward", "eye")
        watch(camera, "split_line", "geometry")
        watch(camera, "geometry", "retina")
        watch(net.optical.eye, "read", "class")
        watch(camera, "scan", "scan")
        watch(camera, "separate", "split")
        watch(net.optical.regions, "forward", "regions")
        watch(net.language.reader, "forward", "transformer")
        watch(net.language, "passage", "meaning")
        watch(interval, "choose", "select")
        watch(answer, "printed", "printed")
        yield
    finally:
        for (obj, member), old in saved.items():
            setattr(obj, member, old)


def measure(call, photos):
    out = []
    torch.cuda.synchronize()
    start = perf_counter()
    for page, key in photos:
        answer = call(page)
        torch.cuda.synchronize()
        out.append(answer)
    elapsed = perf_counter() - start
    return elapsed, [
        c.digest(c.orjson.dumps([r, a.record()]))
        for (p, r), a in zip(photos, out, strict=True)
    ]


@torch.inference_mode()
def main(pin):
    t, b = a.begin(
        "profile",
        a.R / "profile.py",
        w.R / "course.py",
        w.R / "reserve.py",
        s.R / "sheets.py",
        gpu=True,
    )
    net, course_data = a.load(pin)
    frames = pictures(course_data)
    net.read(frames[0][0])
    t1, baseline = measure(net.read, frames)
    stats = Counter()
    with stages(net, stats):
        t2, other = measure(net.read, frames)
    t3, final = measure(net.read, frames)
    assert baseline == other == final
    table = {key: round(value * 1000 / len(frames), 4) for key, value in stats.items()}
    table["assembly"] = (
        1000 * (t2 - stats["scan"] - stats["split"] - stats["meaning"]) / len(frames)
    )
    print("synchronizing measurements in ms", table, flush=True)
    a.release(
        "profile",
        t,
        b,
        whole=pin,
        n=len(frames),
        images=[k for _, k in frames],
        records=baseline,
        plain=[t1, t3],
        probe=t2,
        seconds=dict(stats),
        ms=table,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
