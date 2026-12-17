"""Matched CPU execution for book access, retaining every earlier failure."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from equisymbol.measured_ink import Title, measurements, OPTICAL
from equisymbol.visual_cache import identity
from . import articles as a, source as d

POLICY = "60dd0f4283ac2f95b81595f3099802b91334aa38c7ffd058eaa651a934ea9804"
INPUTS = "8791eca59af307efad57a8c3cac24bada792454e7cf3c710ef476e8970c449d5"
OPTICS = Path(".local/stream-v1/visual-language/optical.bin")
TARGET = d.OUT / "visit-time.json"
PICK = tuple(32 * j + j % 4 for j in range(32))
BOUND = [
    d.CODE / "timing.py",
    "equisymbol/measured_ink.py",
    "equisymbol/visual_cache.py",
    "equisymbol/optics.py",
    "radial/stream_dialogue_binding.py",
    "radial/stream_shelf.py",
    "radial/stream_typebank.py",
]


def bindings():
    a.verify(INPUTS)
    assert a.sha(d.OUT / "execution.md") == POLICY and a.sha(OPTICS) == OPTICAL
    return dict(inputs=INPUTS, optical=OPTICAL, policy=POLICY, files={str(k): a.sha(k) for k in BOUND})


def signature(visit):
    record = visit.reference.record()
    return (
        tuple(record[k] for k in ("question", "left", "right", "address", "title")),
        (visit.entry.identity, visit.entry.page.fingerprint) if visit.entry is not None else None,
    )


def equal(visit, expected, opened):
    key, page = signature(visit)
    item = expected["reference"]
    k = expected["visit"]
    choice = key == tuple(item[j] for j in ("question", "left", "right", "address", "title"))
    if opened is None:
        book = page is None and k["status"] == "absent"
    else:
        book = (
            k["status"] == "found" and page == (k["record"], k["source"]) and visit.entry.page == opened
        )
    return choice, book


def repeat(reference, fast, cases, fingerprint):
    """Measure each request from its original inputs. Score outside the measured region."""
    modes = dict(original=reference, cached=fast)
    times = {key: [] for key in modes}
    n = 0
    paired = 0
    expected = [fingerprint(reference(cases[0])), fingerprint(fast(cases[0]))]
    first_same = expected[0] == expected[1]
    history = [None] * len(cases)
    for p in range(3):
        for name in list(modes)[:: 1 if p % 2 == 0 else -1]:
            run = modes[name]
            samples = []
            for j, x in enumerate(cases):
                t = perf_counter()
                result = run(x)
                samples.append(perf_counter() - t)
                proof = fingerprint(result)
                if history[j] is None:
                    history[j] = proof
                paired += int(proof == history[j])
                n += 1
                del result
            times[name].append(samples)
            print("pass", name, p, round(sum(samples), 4), flush=True)
    passes = {k: [sum(a) for a in calls] for k, calls in times.items()}
    total = {k: median(v) for k, v in passes.items()}
    individual = {k: median(t for cycle in v for t in cycle) for k, v in times.items()}
    return dict(
        total=n,
        same=paired,
        steady=n == paired and first_same,
        faster=all(x["cached"] < x["original"] for x in (total, individual)),
        request_seconds=times,
        pass_seconds=passes,
        median_pass=total,
        median_request=individual,
        ratio_pass=total["original"] / total["cached"],
        ratio_request=individual["original"] / individual["cached"],
    )


@torch.inference_mode()
def main():
    root = a.cpu()
    start = perf_counter()
    if TARGET.exists() or not __debug__:
        raise RuntimeError("Preserve the first result and all checks")
    seal = bindings()
    src = a.plan.Sources()
    head = a.subject(a.camera(), a.projection(*a.MAPPING), a.TITLES)
    t = perf_counter()
    bank = measurements(OPTICS)
    cached = Title(head, bank)
    table = dict(
        seconds=perf_counter() - t,
        bytes=OPTICS.stat().st_size,
        rows=len(bank.rows),
        visual_classes=len(bank.first),
        resident_values=bank.rows.numel() * bank.rows.element_size(),
    )
    rows = {}
    stats = dict(
        requests=0,
        opened=0,
        marks=0,
        outside=0,
        query_exact=0,
        page_exact=0,
        max_probability_delta=0.0,
        wall=0.0,
    )
    with closing(a.plan.app.library()) as stock:
        shelf = a.Shelf(src.joint, stock)
        prior = a.Library(head, shelf, model=head.reader)
        faster = a.Library(cached, shelf, model=head.reader)

        def check(i, q, old, stored):
            stats["requests"] += 1
            stats["marks"] += len(q)
            stats["outside"] += sum(identity(g) not in bank.first for g in q.cells)
            t = perf_counter()
            result = faster.visit(q)
            stats["wall"] += perf_counter() - t
            same, book = equal(result, stored, old)
            stats["query_exact"] += int(same)
            stats["page_exact"] += int(book)
            stats["opened"] += int(result.entry is not None)
            outputs = result.reference.record()
            for name in ("probability", "second"):
                stats["max_probability_delta"] = max(
                    stats["max_probability_delta"], abs(outputs[name] - stored["reference"][name])
                )
            if i in PICK:
                rows[i] = q

        assert sum(1 for _ in a.original(src, check)) == 2048
        assert tuple(rows) == PICK and stats["requests"] == 1024
        print("replay", stats, flush=True)
        test = repeat(prior.visit, faster.visit, list(rows.values()), signature)
    approved = stats["page_exact"] == stats["query_exact"] == 1024 and test["steady"] and test["faster"]
    assert seal == bindings()
    cost = a.receipt(root, start)
    assert cost["seconds"] <= 5400 and cost["swap_bytes"] == 0
    a.write(
        TARGET,
        dict(
            bindings=seal,
            table=table,
            verification=stats,
            sample=PICK,
            timing=test,
            adopt=approved,
            cost=cost,
        ),
    )
    print("terminal", approved, cost, a.sha(TARGET), flush=True)


if __name__ == "__main__":
    main()
