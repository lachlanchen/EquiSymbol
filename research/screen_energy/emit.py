"""Singleton synchronized requests. Separately time audit packet recording."""

from collections import Counter
from importlib.metadata import version
from time import perf_counter_ns
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
import sys

import torch

from . import readers, render, select, study as s
from .study import c

CACHE = "strips.zip"
TIMED = ("intact", "other")


def log(arm):
    assert arm in s.ARMS
    return arm + ".jsonl.gz"


def items(sources, pictures):
    by = {(r["index"], r["view"]): r for r in pictures}
    assert len(by) == len(pictures) == len(sources) * 2
    out = {k: [] for k in TIMED}
    for i, rec in enumerate(sources):
        assert rec["ordinal"] == i
        donor = rec["partner"]
        assert (
            rec["corpus"] == sources[donor]["corpus"]
            and rec["cluster"] != sources[donor]["cluster"]
        )
        for j in (0, 1):
            for layout in render.VIEWS:
                p = by[i, layout]
                assert p["id"] == rec["id"]
                v = dict(
                    position=i,
                    corpus=rec["corpus"],
                    view=layout,
                    id=rec["id"],
                    slot=j,
                    question=p["images"][1 + j]["sha"],
                )
                out["intact"].append(dict(**v, source=i, page=p["images"][0]["sha"]))
                if j == 0 and layout == "phone":
                    out["other"].append(
                        dict(
                            **v,
                            source=donor,
                            page=by[donor, layout]["images"][0]["sha"],
                        )
                    )
    warm = {}
    for r in out["intact"]:
        if r["page"] and r["question"]:
            warm.setdefault((r["corpus"], r["view"]), r)
    assert len(warm) == 4
    return dict(warm=list(warm.values()), **out)


def queries(pin):
    screen = s.read("render", pin)
    docs = s.read("source", screen["source"])
    info = items(
        list(s.rows(docs, select.SOURCES)), list(s.rows(screen, render.ADDRESSES))
    )
    with ZipFile(s.file(screen, render.MEDIA)) as z:
        data = {k: z.read(k) for k in z.namelist()}
        assert len(data) == len(z.infolist()) and all(
            c.digest(x) == k for k, x in data.items()
        )
    data[None] = None
    return info, data


def writer(media):
    wrote = set()

    def add(data, small=False):
        addr = c.digest(data)
        if addr not in wrote:
            assert media is not None
            media.writestr(
                addr, data, compress_type=ZIP_DEFLATED if small else ZIP_STORED
            )
            wrote.add(addr)
        return addr

    return add


def run(part, seq, pixels, reader, add):
    records = []
    n = Counter()
    elapsed = 0.0
    torch.cuda.synchronize()
    first = s.energy.energy()
    begin = perf_counter_ns()
    for j, r in enumerate(seq):
        page, q = pixels[r["page"]], pixels[r["question"]]
        torch.cuda.synchronize()
        start = perf_counter_ns()
        try:
            if page is None or q is None:
                raise ValueError("Missing screen")
            output, trace = reader.ask(page, q)
        except ValueError as e:
            trace = None
            output = dict(stop="unavailable", message=str(e), text=None)
        torch.cuda.synchronize()
        ns = perf_counter_ns() - start
        elapsed += ns * 1e-9
        if trace is not None:
            event = reader.trace(output, trace, add)
            del trace
        else:
            event = None
        n[output["stop"]] += 1
        records.append(dict(part=part, ref=r, ns=ns, reply=output, trace=event))
        if (j + 1) % 64 == 0:
            print(part, j + 1, round(elapsed, 3), dict(n), flush=True)
    torch.cuda.synchronize()
    wall = (perf_counter_ns() - begin) * 1e-9
    board = s.energy.measure(first)
    assert elapsed <= wall and n.total() == len(seq)
    return records, dict(
        seconds=elapsed, wall=wall, board=board, stops=n, calls=len(seq)
    )


def main(arm, pin):
    assert arm in s.ARMS
    t, b = s.begin(
        arm,
        s.R / "render.py",
        s.R / "select.py",
        s.R / "readers.py",
        s.R / "emit.py",
        "research/printed_questions/emit.py",
        "research/printed_questions/prepare.py",
        c.check(s.path("render"), pin),
        *readers.resources(arm),
        gpu=True,
    )
    info, pixels = queries(pin)
    board = s.energy.energy()
    begin = perf_counter_ns()
    model = readers.Lines() if arm == "lines" else readers.Generator(arm)
    torch.cuda.synchronize()
    init = (perf_counter_ns() - begin) * 1e-9
    print("ready", arm, round(init, 3), model.info["parameters"], flush=True)
    media = ZipFile(s.W / CACHE, "x", allowZip64=True) if arm == "lines" else None
    files = {}
    measures = {}
    replies = []
    try:
        add = writer(media)
        for task in ("warm", *TIMED):
            cases, measures[task] = run(task, info[task], pixels, model, add)
            replies.extend(cases)
    finally:
        if media is not None:
            media.close()
    if media is not None:
        files[CACHE] = c.sha(s.W / CACHE)
    files[log(arm)] = c.rows(s.W / log(arm), replies)
    # JSON preserves the order of a positional tuple but reads it as a list.
    # Compare every field in the representation available to a fresh process.
    stored = c.consume(s.W / log(arm), files[log(arm)])
    for disk, record in zip(stored, replies, strict=True):
        assert disk == c.orjson.loads(c.orjson.dumps(record))
    s.finish(
        arm,
        t,
        b,
        board=board,
        files=files,
        render=pin,
        model=model.info,
        setup_seconds=init,
        sessions=measures,
        versions={
            k: version(k)
            for k in ("torch", "transformers", "numpy", "Pillow", "safetensors")
        },
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
