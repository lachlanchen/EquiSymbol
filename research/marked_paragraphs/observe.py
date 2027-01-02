"""Log a single pass, including all unusable input records and the frozen baseline."""

from time import perf_counter
import sys
import numpy as np
import torch

from equisymbol.marked_paragraphs import sight
from equisymbol.letter_parts import marks
from equisymbol.full_script import model
from equisymbol.open_quote.model import Attached
from research.answer_runs import course as first, study as original
from research.open_quote import emit, training, study as prior
from research.visual_dialogue import common as c
from . import capture, study as s

WIDTH = 36 * 32
MEMORY = "queries.npy"
ORDER = "pointers.jsonl.gz"


def batches(rows):
    groups = []
    for i, row in enumerate(rows):
        ids = [(i, j) for j, d in enumerate(row["queries"]) if d is not None]
        if ids:
            if len(ids) == 2:
                a, b = map(capture.decode, row["queries"])
                assert (
                    a.before == b.before
                    and a.ids[: a.before + 1] == b.ids[: b.before + 1]
                )
                assert a.actions == b.actions and a.sites == b.sites
            groups.append((max(len(row["queries"][j]["ids"]) for _, j in ids), ids))
    keep = []
    for length, group in sorted(groups):
        total = len(keep) + len(group)
        if keep and (total > 12 or length * total > 3072):
            yield keep
            keep = []
        keep.extend(group)
    if keep:
        yield keep


def restore(panel):
    base = first.tapes()
    body = training.attach(base)
    assert training.frozen(body) == panel["body"]
    shared = emit.build(body, base, panel, "shared")
    expanded = marks.extend(base)
    net = Attached(model.Extension.install(base, expanded, body), shared)
    assert len(net.layers) * net.shape.heads == WIDTH
    return net, body, shared


def features(a):
    return sight.Observation(
        a[:, 0], a[:, 1:].reshape(len(a), 2, WIDTH).transpose(1, 0, 2)
    )


def read(doc):
    source = s.read("capture", doc["capture"])
    rows = list(s.rows(source, capture.DOC))
    pointers = list(s.rows(doc, ORDER))
    x = np.load(s.file(doc, MEMORY), allow_pickle=False, mmap_mode="r")
    assert x.shape == (doc["candidates"], 2 * WIDTH + 1) and x.dtype == np.float32
    assert len(rows) == len(pointers) == source["rows"]
    owner = np.zeros(len(x), bool)
    for i, (row, ptr) in enumerate(zip(rows, pointers, strict=True)):
        assert (row["role"], row["n"], i) == (ptr["role"], ptr["n"], ptr["i"])
        result = []
        for spec, ref in zip(row["queries"], ptr["slices"], strict=True):
            if spec is None:
                assert ref is None
                result.append(None)
                continue
            j, k, ordinal = ref
            assert (
                0 <= j < k <= len(x)
                and 0 <= ordinal < doc["batches"]
                and not owner[j:k].any()
            )
            owner[j:k] = True
            assert k - j == len(row["positions"]) == len(spec["sites"])
            result.append(features(x[j:k]))
        yield row, result
    assert owner.all()


def main(pin):
    t, b = s.begin(
        "observe",
        s.R / "capture.py",
        s.R / "observe.py",
        *emit.CODE,
        s.M / "letter_parts/marks.py",
        c.check(s.path("capture"), pin),
        c.check(prior.path("panel"), s.PANEL),
        c.check(prior.path("shared"), s.SHARED),
        gpu=True,
    )
    doc = s.read("capture", pin)
    panel = prior.read("panel", s.PANEL)
    assert panel["shared"] == s.SHARED
    rows = list(s.rows(doc, capture.DOC))
    batches_ = list(batches(rows))
    out = [
        dict(i=i, role=r["role"], n=r["n"], slices=[None, None])
        for i, r in enumerate(rows)
    ]
    total = sum(len(q["actions"]) for r in rows for q in r["queries"] if q)
    desired = sum(v["queries"] for v in doc["by_view"].values())
    data = np.full((total, 1 + 2 * WIDTH), np.nan, dtype=np.float32)
    meter = original.earlier.energy.energy()
    tick = perf_counter()
    net, body, table = restore(panel)
    torch.cuda.synchronize()
    restored = perf_counter() - tick
    tick = perf_counter()
    index = count = same = checks = steps = padded = 0
    for ib, g in enumerate(batches_):
        selected = [capture.decode(rows[i]["queries"][j]) for i, j in g]
        steps += sum(len(x.ids) for x in selected)
        padded += max(len(x.ids) for x in selected) * len(g)
        verify = ib % 64 == 0 or ib == len(batches_) - 1
        if verify:
            checks += len(g)
        values = sight.observe(net, selected, verify=verify)
        for (i, j), sample in zip(g, values, strict=True):
            assert out[i]["slices"][j] is None
            right = index + len(sample.scores)
            data[index:right, 0] = sample.scores
            data[index:right, 1:] = sample.heads.transpose(1, 0, 2).reshape(
                right - index, -1
            )
            out[i]["slices"][j] = (index, right, ib)
            if j == 1 and out[i]["slices"][0] is not None:
                lo, hi, which = out[i]["slices"][0]
                assert which == ib and hi - lo == right - index
                assert np.array_equal(features(data[lo:hi]).heads[0], sample.heads[0])
                same += 1
            index = right
            count += 1
        if ib % 75 == 0:
            print(ib, len(batches_), count, round(perf_counter() - tick, 3), flush=True)
    torch.cuda.synchronize()
    seconds = perf_counter() - tick
    assert (
        count == desired
        and index == total
        and np.isfinite(data).all()
        and same >= doc["pairs"]
    )
    assert training.frozen(body) == panel["body"]
    terminal = training.frames(table)
    assert terminal == prior.read("shared", s.SHARED)["terminal"]
    files = {
        ORDER: c.rows(s.W / ORDER, out),
        MEMORY: c.install(
            s.W / MEMORY, lambda stream: np.save(stream, data, allow_pickle=False)
        ),
    }
    s.finish(
        "observe",
        t,
        b,
        board=meter,
        files=files,
        capture=pin,
        load_s=restored,
        sight_s=seconds,
        prompts=count,
        batches=len(batches_),
        candidates=total,
        keys=WIDTH,
        same_before=same,
        positions=steps,
        padded=padded,
        ordinary_replays=checks,
        terminal=terminal,
        body=panel["body"],
        shared=s.SHARED,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
