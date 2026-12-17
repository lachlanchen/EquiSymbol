"""Issue every field request on an unopened validation page and seal the returned ink."""

from contextlib import ExitStack
from time import perf_counter
import sys
import gzip
import json
from zipfile import ZipFile

import numpy as np
import torch

from equisymbol import form_reader as reader, form_ink as ink
from radial.stream_folio import png
from research.glyph_law.inputs import bounds
from research.question_change import paths as check
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.visual_support.train import measured
from . import train as t, course as c, data as d

FREEZE = t.log("freeze")
LOG = t.DIR / "outcomes.jsonl.gz"
PIXELS = t.DIR / "answers.zip"


def payload(archive, key):
    b = archive.read(key)
    if d.digest(b) != key:
        raise ValueError("Changed image")
    return b


def picture_pair(reply):
    if not reply.cells:
        return None, None
    (cell,) = reply.cells
    return png(cell.original()), reply.framed()


def deposit(archive, stream):
    out = {}
    for k, b in zip(("crop", "stream"), picture_pair(stream), strict=True):
        if b is None:
            out[k] = None
            continue
        key = d.digest(b)
        d.insert(archive, key, b)
        out[k] = key
    return out


def consult(model, image, queries, names, out):
    # One pass through the page. No form metadata accompanies the tensors.
    tic = perf_counter()
    book = model.open(image)
    opened = perf_counter() - tic
    strips = [payload(names, y["pictures"][face]) for face in ink.TYPE for y in queries]
    strips.append(None)
    tic = perf_counter()
    replies = []
    for i in range(0, len(strips), 128):
        replies.extend(book.ask_many(strips[i : i + 128]))
    asked = perf_counter() - tic
    tic = perf_counter()
    cuts = {}
    observations = []
    for strip, reply in zip(strips, replies, strict=True):
        for k in ("address", "key", "single", "right"):
            index = getattr(reply, k)
            if index is None:
                continue
            if str(index) not in cuts:
                cuts[str(index)] = deposit(out, book.cut(index))
        primary = deposit(out, reply.original)
        if reply.address is not None:
            assert primary == cuts[str(reply.address)]
        observations.append(
            dict(request=None if strip is None else d.digest(strip), **reply.as_dict(), **primary)
        )
    elapsed = perf_counter() - tic
    return dict(
        proposals=book.rectangles.tolist(),
        pictures=cuts,
        replies=observations,
        seconds=dict(page=opened, queries=asked, capture=elapsed),
    )


def inventory(rows):
    counts = {k: [0, 0] for k in d.ALL}
    for r in rows:
        counts[r["lang"]][0] += 1
        counts[r["lang"]][1] += len(r["queries"])
    assert sum(x[0] for x in counts.values()) == 400
    assert sum(counts[k][1] for k in d.LANGUAGES) == 4315 and counts["en"][1] == 445
    return counts


def digest():
    return c.digest(
        (
            "research/form_queries/emit.py",
            "research/form_queries/course.py",
            "equisymbol/form_reader.py",
            "equisymbol/form_ink.py",
            "radial/stream_folio.py",
        )
    )


def authentic(pin):
    x = check.read(FREEZE, pin)
    assert x["bindings"] == digest()
    t.verify(x["release"])
    rows = d.open_rows(c.MATERIAL, d.INPUTS)
    assert inventory(rows) == x["population"]
    d.check(c.MATERIAL, [d.NAMES])
    for path in (LOG, PIXELS):
        check.check(path, x["files"][path.name])
    return x, rows


@torch.inference_mode()
def main(pin):
    start = perf_counter()
    root = bounds(20, True)
    if any(f.exists() for f in (FREEZE, LOG, PIXELS)):
        raise FileExistsError("Preserve the initial release")
    spec = t.verify(pin)
    rows = d.open_rows(c.MATERIAL, d.INPUTS)
    population = inventory(rows)
    d.check(c.MATERIAL, [d.NAMES])
    latencies = []
    with job(0.67) as run, ExitStack() as stack:
        initial = energy(run.gpus)
        tic = perf_counter()
        model = reader.Reader.load(t.MANIFEST, spec["manifest"], run.device)
        torch.cuda.synchronize()
        restore = perf_counter() - tic
        store = {}
        with ZipFile(d.NAMES) as names, ZipFile(PIXELS, "x") as out, gzip.open(
            LOG, "xt", encoding="utf8"
        ) as f:
            for i, r in enumerate(rows):
                tic = perf_counter()
                im = c.read_page(r, store, stack)
                load = perf_counter() - tic
                answers = consult(model, im, r["queries"], names, out)
                record = dict(id=r["id"], source=r["source"], decode_s=load, **answers)
                f.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
                latencies.append([load, *answers["seconds"].values()])
                if i % 50 == 49:
                    print(i + 1, round(perf_counter() - start, 2), flush=True)
            distinct = len(out.NameToInfo)
        cost = measured(root, start, run, initial)
        assert cost["allocated"] < 19 * 2**30
    check.save(
        FREEZE,
        dict(
            release=pin,
            bindings=digest(),
            population=population,
            files={f.name: d.sha(f) for f in (LOG, PIXELS)},
            images=distinct,
            invocations=2 * sum(v[1] for v in population.values()) + len(rows),
            restore_s=restore,
            phases=["decode_and_verify", "page", "queries", "capture"],
            total_s=np.sum(latencies, 0).tolist(),
            median_s=np.median(latencies, 0).tolist(),
            cost=cost,
        ),
    )
    print(d.sha(FREEZE))


if __name__ == "__main__":
    main(*sys.argv[1:])
