"""Keep projected activations and teacher measures privately, in the same order."""

import sys
from time import perf_counter
import math

from safetensors.torch import load, save
import torch

from equisymbol.visual_dialogue import (
    session,
    reading_field as field,
    retained_sheet as page,
    sightline_session,
)
from equisymbol.visual_dialogue import site_estimator as policy
from . import study as s, teacher
from .study import c, d

LEDGER = s.W / "observations.jsonl.gz"


def target(proc, image, row):
    plane = field.plane(proc, image, policy.LARGE)
    return field.ask(proc, row["question"], plane)


@torch.inference_mode()
def compare(net, proc, item):
    """Require every cache coordinate and complete readback to agree."""
    view = item.planes[0]
    root = session.prefix(proc, session.View(None, view, None, None))
    full = field.prefill(net, root).cache
    before = session.Past(root, full)
    restored = page.prepare(net, root, "grid", budget=view.length)
    size = 0
    for x, y in zip(full.layers, restored.keys.layers, strict=True):
        for a, b in ((x.keys, y.keys), (x.values, y.values)):
            if not torch.equal(a, b):
                raise ArithmeticError("All-retained memory mismatch")
            size += a.numel()
    if not (before.n == restored.n == full.get_seq_length() and size > 0):
        raise ValueError("Bad page cache")
    expected, _ = sightline_session.compose(net, item, before, field.CAP, None)
    answer = page.reply(net, restored, item, field.CAP, None)

    def encoded(v):
        return c.orjson.dumps(v.record(), option=c.orjson.OPT_SORT_KEYS)

    if (
        encoded(expected) != encoded(answer)
        or expected.raw.cells != answer.raw.cells
        or expected.displayed.payload != answer.displayed.payload
    ):
        raise ArithmeticError("Different all-retained response")
    return dict(
        values=size,
        cache=before.n,
        identical=True,
        record=c.digest(encoded(expected)),
        stop=expected.stop,
        actions=len(expected.feedback),
    )


def address(j):
    if not isinstance(j, int) or not 0 <= j < s.N:
        raise ValueError("Wrong training index")
    return s.ROOT / f"{j:04d}.safetensors"


def features(path, sha, layout):
    blob = path.read_bytes()
    if c.digest(blob) != sha:
        raise ValueError("Page activation file changed")
    arrays = load(blob)
    a = arrays["visual"]
    b = arrays["teacher"]
    n = math.prod(layout)
    if (
        tuple(a.shape) != (n, policy.DEPTH)
        or a.dtype != torch.bfloat16
        or tuple(b.shape) != (n + 1, 2)
        or b.dtype != torch.float32
    ):
        raise ValueError("Wrong record dimensions")
    return a, b


def store(j, example):
    a = example.activations
    b = example.measures
    if (
        a.dtype != torch.bfloat16
        or a.size(1) != policy.DEPTH
        or b.shape != (a.size(0) + 1, 2)
    ):
        raise ValueError("Incompatible teacher record")
    if (
        not torch.isfinite(a).all()
        or not torch.isfinite(b).all()
        or (b < 0).any()
        or not torch.allclose(b.sum(0), torch.ones(2), rtol=5e-6)
    ):
        raise ValueError("Invalid representation or distribution")
    f = address(j)
    blob = save({"visual": a.detach().cpu().contiguous(), "teacher": b.contiguous()})
    digest = c.install(f, lambda stream: stream.write(blob))
    if j == 0:
        u, v = features(f, digest, example.layout)
        assert torch.equal(u, a.cpu()) and torch.equal(v, b)
    return dict(
        sha256=digest,
        grid=list(example.layout),
        bytes=len(blob),
        response=float(1 - b[-1, 0]),
        mass=float(1 - b[-1, 1]),
    )


def aggregate(records):
    return dict(
        documents=len(records),
        bytes=sum(x["bytes"] for x in records),
        sites=sum(math.prod(x["grid"]) for x in records),
        response=sum(x["response"] for x in records) / len(records),
        mass=sum(x["mass"] for x in records) / len(records),
        compute_s=sum(x["seconds"] for x in records),
    )


def main(selection):
    name = "teacher"
    tick = s.start(name, True)
    _, files = s.load("selection", selection)
    files |= s.code("record", "teacher") | c.pins([c.M / "sightline_session.py"])
    s.ARCHIVE.mkdir(exist_ok=True, mode=0o700, parents=True)
    if s.ARCHIVE.stat().st_mode & 0o077:
        raise ValueError("Need a private archive")
    s.ROOT.mkdir(mode=0o700)
    gpu = {}
    data = []
    with d.restore("8b", gpu) as (net, proc):
        for i, (identity, row, image) in enumerate(s.images(selection, "fit")):
            q = target(proc, image, row)
            if i == 0:
                match = compare(net, proc, q)
            t = d.NOW()
            report = teacher.teach(net, q, independent=i == 0)
            elapsed = d.NOW() - t
            if i == 0:
                first = dict(
                    ordinal=identity["ordinal"], independent=report.check, reuse=match
                )
            record = store(identity["ordinal"], report)
            data.append(record | dict(ordinal=identity["ordinal"], seconds=elapsed))
            if i % 64 == 0:
                print(
                    "fitted pages observed",
                    i + 1,
                    "seconds",
                    round(perf_counter() - tick[0], 2),
                    flush=True,
                )
            del report, q
    data.sort(key=lambda x: x["ordinal"])
    assert [r["ordinal"] for r in data] == list(range(s.N))
    ledger = c.rows(LEDGER, data)
    s.publish(
        name,
        tick,
        files,
        selection=selection,
        ledger=ledger,
        first=first,
        summary=aggregate(data),
        device=gpu,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
