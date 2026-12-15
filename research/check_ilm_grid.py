"""Exact and timed comparisons of a visual interaction loss on original training pages."""

from time import perf_counter_ns, perf_counter
from collections import defaultdict
import os
from pathlib import Path
from statistics import median
import sys
import torch
from radial.ilm import grid
from radial.ilm.forecast import PredictiveReader
from research.emit_stream_inline import cpu, receipt
from research.count_reopened_pages import books, SOURCES
from research.stream_legend import write, sha

BASE = Path("evidence/stream-v1/jepa/interactions/grid")
STEPS = (8, 16, 32, 64)
SOURCE = ("en_train", "zh_train")
CODE = [
    "research/check_ilm_grid.py",
    "research/formal/InteractionGrid.lean",
    "radial/ilm/grid.py",
    "radial/ilm/context.py",
    "radial/ilm/forecast.py",
    "radial/ilm/language.py",
    "radial/ilm/evidence.py",
    "research/count_reopened_pages.py",
]


def explicit(pred, target):
    q, n, c = pred.shape

    def vector(x):
        d = x[:, None] - x[None, :]
        v = (d[:, :, :, None] - d[:, :, None, :]).flatten()
        y = v / (q * (q - 1) * n * (n - 1)) ** 0.5
        return y / y.norm().clamp_min(1.0e-6)

    return 1.0 - torch.dot(vector(pred), vector(target))


def unique(q, n):
    i, k = torch.triu_indices(q, q, 1)
    j, right = torch.triu_indices(n, n, 1)

    def vector(x):
        d = x[i] - x[k]
        vector = (d[:, j] - d[:, right]).flatten()
        v = vector / (len(i) * len(j)) ** 0.5
        return v / v.norm().clamp_min(1.0e-6)

    return lambda a, b: 1.0 - torch.dot(vector(a), vector(b))


def trial(x, y):
    q, n, c = x.shape
    actions = dict(ordered=explicit, distinct=unique(q, n), grid=grid.align)
    t = defaultdict(list)
    results = {}
    names = list(actions)
    for i in range(-1, 11):
        order = names if i % 2 == 0 else names[::-1]
        for name in order:
            z = x.clone().requires_grad_(True)
            start = perf_counter_ns()
            v = actions[name](z, y)
            (g,) = torch.autograd.grad(v, z)
            dt = perf_counter_ns() - start
            assert torch.isfinite(g).all() and torch.isfinite(v).all()
            if i < 0:
                results[name] = float(v), g
            else:
                assert float(v) == results[name][0] and torch.equal(g, results[name][1])
                t[name].append(dt)
    return dict(
        ordered=q * q * n * n,
        distinct=q * (q - 1) * n * (n - 1) // 4,
        grid=q * n,
        channels=c,
        cosine_loss=results["grid"][0],
        loss_discrepancy=max(abs(v - results["grid"][0]) for v, g in results.values()),
        gradient_discrepancy=max(
            float((g - results["grid"][1]).abs().max()) for v, g in results.values()
        ),
        times_ns=t,
        median_ns={k: median(v) for k, v in t.items()},
    )


def cases(name):
    seen = set()
    for i, article in enumerate(books(name)):
        for j, b in enumerate(article["paragraphs"]):
            text = b["context"]
            if text in seen or len(text) < 64:
                continue
            questions = list(dict.fromkeys(q["question"] for q in b["qas"]))
            if len(questions) < 4:
                continue
            seen.add(text)
            yield [i, j], text, questions[:4]
            if len(seen) == 4:
                return
    raise ValueError("Too few cases")


def corpus(reader, name):
    output = []
    for address, prompt, questions in cases(name):
        start = perf_counter()
        text = reader.stream(prompt)
        qs = [reader.stream(z) for z in questions]
        assert (
            text.projection.text == prompt
            and len(text) == len(prompt)
            and all(
                z.projection.text == v and len(z) == len(v) for z, v in zip(qs, questions, strict=True)
            )
        )
        marks = text.blind()
        queries = [q.blind() for q in qs]
        t = perf_counter()
        intact = grid.encode(reader, queries, marks)
        e = perf_counter()
        erased = grid.encode(reader, queries, marks, kind="erased")
        end = perf_counter()
        assert intact.windows == erased.windows and intact.coverage == erased.coverage
        rows = {}
        for n in STEPS:
            r = [(i * len(text) // n, (i + 1) * len(text) // n) for i in range(n)]
            full = intact.regions(r).double()
            off = erased.regions(r).double()
            rows[str(n)] = trial(full, off)
        output.append(
            dict(
                address=address,
                windows=intact.windows,
                cells=len(text),
                fingerprint=text.fingerprint,
                query=[q.fingerprint for q in qs],
                lengths=[len(q) for q in qs],
                ink_seconds=t - start,
                encode_seconds=e - t,
                erased_seconds=end - e,
                comparison=rows,
            )
        )
        print(name, address, len(text), rows["64"]["median_ns"], flush=True)
    assert len(output) == 4
    stats = {}
    for n in map(str, STEPS):
        trials = [v["comparison"][n] for v in output]
        typical = {k: median(x["median_ns"][k] for x in trials) for k in ("ordered", "distinct", "grid")}
        total = median(x["encode_seconds"] + x["erased_seconds"] for x in output)
        stats[n] = dict(
            loss_error=max(x["loss_discrepancy"] for x in trials),
            gradient_error=max(x["gradient_discrepancy"] for x in trials),
            encoded_seconds=total,
            median_ns=typical,
            relative={k: v / typical["grid"] for k, v in typical.items()},
            with_encoding={
                k: (v + total * 1e9) / (typical["grid"] + total * 1e9) for k, v in typical.items()
            },
        )
    return dict(source=SOURCES[name][1], pages=output, summary=stats)


def main(plan):
    start = perf_counter()
    c = cpu()
    out = BASE / "result.json"
    assert (
        __debug__
        and sha(BASE / "protocol.md") == plan
        and not out.exists()
        and len(os.sched_getaffinity(0)) == 1
    )
    model = PredictiveReader.bundled()
    assert sha(model.path) == model.pin
    model.context
    before = perf_counter()
    rows = {name: corpus(model, name) for name in SOURCE}
    eligible = all(
        x["loss_error"] < 1.0e-8 and x["gradient_error"] < 1.0e-6
        for v in rows.values()
        for x in v["summary"].values()
    ) and all(
        min(v["summary"]["64"]["relative"][k] for k in ("ordered", "distinct")) > 1.0
        for v in rows.values()
    )
    cost = receipt(c, start)
    assert cost["seconds"] < 1800 and cost["swap_bytes"] == 0
    write(
        out,
        dict(
            protocol=plan,
            model=model.pin,
            pin={k: sha(k) for k in CODE},
            torch=str(torch.__version__),
            setup_seconds=before - start,
            cpu=next(iter(os.sched_getaffinity(0))),
            pages=rows,
            eligible=eligible,
            cost=cost,
        ),
    )
    print(sha(out), eligible, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
