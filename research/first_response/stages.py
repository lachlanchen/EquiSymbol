"""Find where wall time goes in a single first response on the training set."""

from __future__ import annotations

import statistics
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from time import perf_counter, perf_counter_ns
from unittest.mock import patch

import torch

from equisymbol import focused as f
from equisymbol.uncertain_page import Reply
from research.evidence_geometry import program as p
from research.reading_time.stages import cases
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, write

PUBLIC = Path("evidence/stream-v1/first-response/")
LOCAL = Path(".local/stream-v1/first-response/")
PLAN = "9c26a77387855799810e117622f091002c02f2932d1def4ad0f7e359669b637f"
PIN = "6ac8eee95583e7e9bed4046f76358b231d8cef51efc96d9eec61f7b7ff3e2bce"
MODEL = "bound"
PHASES = (
    "question",
    "read_file",
    "geometry",
    "centers",
    "visual_keys",
    "agreement",
    "phrases",
    "reading",
    "interval",
    "spelling",
    "other",
)


def bindings():
    assert __debug__ and sha(PUBLIC / "cost.md") == PLAN
    files = (
        "research/first_response/stages.py",
        "equisymbol/phrase_system.py",
        "equisymbol/phrase_execution.py",
        "equisymbol/phrase_reader.py",
        "equisymbol/page_flow.py",
        "equisymbol/flow_planes.cpp",
        "equisymbol/flow_runs.cpp",
        "equisymbol/alphabet_lines.cpp",
        "equisymbol/alphabet_lines.py",
    )
    return dict(protocol=PLAN, engine=p.bind(MODEL, PIN), sources={n: sha(n) for n in files})


class SpanTimer:
    """Partition caller wall time in a single-threaded request.

    Each inner call subtracts its time from the active outer call.
    CUDA is synchronized by the unmodified caller. Most GPU launches are
    charged to the following device-to-host operation in the same stage.
    """

    def __init__(self):
        self.stats = Counter()
        self.parent = "other"

    def measure(self, name, call):
        def metered(*args, **kw):
            parent = self.parent
            self.parent = name
            start = perf_counter_ns()
            try:
                return call(*args, **kw)
            finally:
                ns = perf_counter_ns() - start
                self.parent = parent
                self.stats[name] += ns
                self.stats[parent] -= ns

        return metered

    def wrap(self, stack, obj, attr, name):
        stack.enter_context(patch.object(obj, attr, self.measure(name, getattr(obj, attr))))

    def intercept(self, model, stack):
        self.wrap(stack, type(model.model), "prepare", "question")
        self.wrap(stack, f.flow, "unpack", "read_file")
        self.wrap(stack, f.flow, "bands", "geometry")
        self.wrap(stack, type(model.base), "_located", "centers")
        self.wrap(stack, f.Camera, "run", "visual_keys")
        self.wrap(stack, f.flow, "run_probabilities", "agreement")
        self.wrap(stack, type(model.attention.lexicon), "group", "phrases")
        self.wrap(stack, f.Launcher, "__call__", "reading")
        self.wrap(stack, f.Observed, "answer", "interval")
        self.wrap(stack, Reply, "spelling", "spelling")


def inspect(model):
    pages = list(cases())
    assert len(pages) == 64
    seen = {}
    for k, raw, query in pages:
        field, _, expected, _ = p.timer.one(model, raw, query)
        assert not expected["error"]
        seen[k] = dict(
            view=k[0],
            index=k[1],
            image=sha256(raw).hexdigest(),
            bytes=len(raw),
            question=sha256(query.encode()).hexdigest(),
            cells=len(field),
            layout=model.attention.last_layout,
            expected=expected,
            results=[],
        )
    schedule = ("original", "instrumented")
    for step in range(5):
        for key, raw, query in pages[:: 1 if step % 2 == 0 else -1]:
            row = seen[key]
            current = {}
            for arm in schedule[:: 1 if (step + int(key[1])) % 2 == 0 else -1]:
                watch = SpanTimer()
                with ExitStack() as controls:
                    if arm == "instrumented":
                        watch.intercept(model, controls)
                    _, _, answer, price = p.timer.one(model, raw, query)
                ok, delta = p.focus.compare(row["expected"], answer)
                assert ok and not answer["error"] and tuple(row["layout"]) == model.attention.last_layout
                watch.stats["other"] += price["ns"]
                assert watch.parent == "other" and min(watch.stats.values()) >= 0
                assert sum(watch.stats.values()) == price["ns"] and set(watch.stats) <= set(PHASES)
                current[arm] = dict(price, delta=delta, stages=dict(watch.stats), answer=answer)
            row["results"].append(current)
        print("pass", step + 1, flush=True)
    return list(seen.values())


def reduce(rows):
    median = statistics.median
    assert len(rows) == 64
    report = {}
    for view in sorted(set(r["view"] for r in rows)):
        group = [r for r in rows if r["view"] == view]
        assert sorted(r["index"] for r in group) == list(range(32))
        timed = [t for r in group for t in r["results"]]
        assert len(timed) == 160
        check = [
            p.focus.compare(row["expected"], t[k]["answer"])
            for row in group
            for t in row["results"]
            for k in ("original", "instrumented")
        ]
        assert all(o for o, _ in check)
        bins = [t["instrumented"]["stages"] for t in timed]
        n = sum(sum(a.values()) for a in bins)
        detail = {}
        for phase in PHASES:
            x = [z.get(phase, 0) for z in bins]
            detail[phase] = dict(
                mean_us=sum(x) / len(x) / 1e3, median_us=median(x) / 1e3, share=sum(x) / n
            )
        clocks = {}
        for arm in ("original", "instrumented"):
            s = [t[arm]["ns"] for t in timed]
            clocks[arm] = dict(median_us=median(s) / 1e3, mean_us=sum(s) / len(s) / 1e3)
        report[view] = dict(
            questions=len(group),
            calls=len(check),
            timings=clocks,
            stages=detail,
            drift=max(d for _, d in check),
        )
    return report


@torch.inference_mode()
def main():
    start = perf_counter()
    p.BASE.train.bounds(20, True)
    p.BASE.numerical()
    out = PUBLIC / "stages.json"
    raw = LOCAL / "stages.gz"
    assert not (out.exists() or raw.exists())
    b = bindings()
    with p.BASE.train.job(0.78) as owner:
        assert owner.world == 1
        first = p.BASE.train.energy(owner.gpus)
        model = p.build(p.open_reader(MODEL, owner.device), "focus")
        rows = inspect(model)
        digest = save_rows(raw, rows)
        report = reduce(rows)
        assert report == reduce(list(load_rows(raw, digest)))
        assert bindings() == b
        cost = p.BASE.train.guard(start)
        assert cost["wall_seconds"] < 1200
        write(
            out,
            dict(
                bindings=b,
                rows=digest,
                timing=report,
                routes=dict(model.routes),
                cost=cost,
                energy=[first, p.BASE.train.energy(owner.gpus)],
            ),
        )
    print("stages", sha(out), flush=True)


if __name__ == "__main__":
    main()
