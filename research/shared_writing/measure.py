"""Check all scores before measuring the very same visual conversations."""

from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import gc
from importlib.metadata import version
import sys
from time import perf_counter

import cv2
import orjson
import torch

from equisymbol import compiled_ink as ink, ilm_memory as memory
from equisymbol.visual_dialogue import reading_notebook as n, surface
from research.follow_ink import machine
from research.visual_values import study as vision
from . import attention, panel, reference, study as s
from .study import c

CASES = s.A / "replies.jsonl.gz"
RAW = s.A / "time.jsonl.gz"
LEAN = "research/formal/SharedWriting.lean"


def outline():
    return dict(
        allocated=torch.cuda.memory_allocated(),
        reserved=torch.cuda.memory_reserved(),
        peak=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
    )


def endclock():
    torch.cuda.synchronize()
    return perf_counter()


@contextmanager
def clock(row):
    torch.cuda.synchronize()
    a = machine.sample(0)
    t = perf_counter()
    yield
    elapsed = endclock() - t
    b = machine.sample(0)
    row.update(
        first=a,
        last=b,
        wall_s=elapsed,
        whole_board_j=machine.consumed(a, b),
        gpu=outline(),
    )


def stable(record):
    return orjson.dumps(record, option=orjson.OPT_SORT_KEYS)


def serial(entry):
    meta, files = entry.export()
    assert "decisions.eqg" in files and "answer.eqg" in files
    assert {name: c.digest(x) for name, x in files.items()} == meta["files"]
    return dict(
        record=meta["answer"],
        positions=meta["prompt_positions"],
        path=meta["path"],
        reused=meta["history_positions"],
        files=meta["files"],
        metadata=c.digest(stable(meta)),
    )


def compare_bytes(actual, want, what):
    a, b = stable(actual), stable(want)
    if a != b:
        raise AssertionError(
            (
                what,
                c.digest(a),
                c.digest(b),
                [k for k in actual if actual[k] != want.get(k)],
            )
        )


class Audit:
    def __init__(self):
        self.data = []
        self.marks = []

    def inspect(self, i, x):
        assert (
            x.shape == (1, surface.SIZE)
            and x.dtype == torch.float32
            and i == len(self.data)
        )
        self.data.append(x.cpu())

    def emit(self, i, mark):
        assert i == len(self.marks)
        self.marks.append((mark.surface.fingerprint, mark.boundary, mark.ties))

    def match(self, other):
        assert self.data and len(self.data) == len(other.data) == len(self.marks)
        assert self.marks == other.marks
        h = sha256()
        maximum = []
        for pos, (a, b) in enumerate(zip(self.data, other.data, strict=True)):
            if not torch.isfinite(a).all() or not torch.equal(
                a.view(torch.uint8), b.view(torch.uint8)
            ):
                raise AssertionError(
                    (
                        "score",
                        pos,
                        int(torch.count_nonzero(a != b)),
                        float((a - b).abs().max()),
                    )
                )
            h.update(a.numpy().tobytes())
            maximum.append([float(a[0, i]) for i in surface.STOPS])
        return dict(
            decisions=len(self.data),
            scalars=surface.SIZE * len(self.data),
            logits=h.hexdigest(),
            stops=c.digest(stable(maximum)),
            marks=c.digest(stable(self.marks)),
        )


def check_state(x, y):
    if x is None:
        assert y is None
        return dict(preserved=False, bytes=0)
    assert x.arm == y.arm and x.key == y.key
    assert x.state.report() == y.state.report()
    for u, v in ((x.state.root, y.state.root), (x.state.history, y.state.history)):
        if u is not None:
            assert u.content.ids == v.content.ids and n.same_bits(u, v)
        else:
            assert v is None
    return dict(preserved=True, **x.state.report())


def replay(engine, item, arm, prior=(None, None), force=None):
    left = Audit()
    right = Audit()
    q = item.question

    def run(call, idx, probe):
        return engine._run(
            call,
            arm,
            q,
            **item.options(prior[idx]),
            before_feedback=probe.emit,
            inspect=probe.inspect,
            intervene=reference.change(force) if force else None,
        )

    a, x = run(reference.compose, 0, left)
    b, y = run(engine.work.compose, 1, right)
    standard = serial(a)
    compare_bytes(serial(b), standard, (arm, item.name))
    assert a.export()[1] == b.export()[1]
    assert a.reply.answer.displayed.payload == b.reply.answer.displayed.payload
    test = left.match(right)
    assert test["decisions"] == len(standard["record"]["feedback"])
    if force:
        assert standard["record"]["feedback"][0] == ord(force) - 33
    return dict(
        name=item.name,
        arm=arm,
        forced=force,
        analysis=test,
        cache=check_state(x, y),
        answer=standard,
    ), (x, y)


def exact(engine):
    pending = {}
    records = []
    for case in panel.PANEL:
        for arm in panel.ARM:
            old = pending.pop(arm) if case.name == "later" else (None, None)
            row, pair = replay(engine, case, arm, old)
            records.append(row)
            if case.name == "train":
                pending[arm] = pair
            del pair, old
        print(
            "all scores",
            case.name,
            [v["analysis"]["decisions"] for v in records[-3:]],
            flush=True,
        )
    assert not pending
    for arm in panel.ARM:
        case = panel.PANEL[0]
        natural = next(r for r in records if r["name"] == case.name and r["arm"] == arm)
        letter = "A" if natural["answer"]["record"]["feedback"][0] == 33 else "B"
        row, _ = replay(engine, case, arm, force=letter)
        assert (
            row["answer"]["record"]["feedback"][0]
            != natural["answer"]["record"]["feedback"][0]
        )
        assert row["analysis"]["decisions"] > 1
        records.append(row)
    return records


def ordinary(desk, arm, q, *, history, follow, **options):
    if arm != "original":
        return desk.ask(arm, q, history=history, follow=follow, **options)
    with ink.access(desk, arm) as (reader, key):
        book = n.Notebook(reader)
        if follow:
            assert key == history.key and arm == history.arm
            book._state = history.state
        entry = book.ask(q, mode="whole", follow=follow, **options)
        new = (
            memory.History(arm, key, book._state) if book.history is not None else None
        )
        return entry, new


def run_one(engine, backend, item, arm, pending):
    start = endclock()
    prior = pending.pop(arm) if item.name == "later" else None
    opts = item.options(prior)
    if backend == "ordinary":
        entry, history = ordinary(engine.desk, arm, item.question, **opts)
    else:
        assert backend == "compiled"
        entry, history = engine.ask(arm, item.question, **opts)
    export = serial(entry)
    result = stable(export)
    if item.name == "train":
        pending[arm] = history
    elapsed = endclock() - start
    return dict(
        name=item.name,
        arm=arm,
        wall_s=elapsed,
        hash=c.digest(result),
        completed=history is not None,
        decisions=len(export["record"]["feedback"]),
        stop=export["record"]["stop"],
    )


def measure(engine, expected):
    timings = []
    by_pass = []
    for i, order in enumerate(panel.ORDER):
        for backend in order:
            entry = dict(backend=backend, rep=i)
            pending = {}
            with clock(entry):
                for item in panel.PANEL:
                    for arm in panel.ARM:
                        row = run_one(engine, backend, item, arm, pending)
                        assert (row["hash"], row["completed"]) == expected[
                            (item.name, arm)
                        ], (backend, arm, item.name)
                        timings.append(dict(row, backend=backend, rep=i))
            assert not pending
            by_pass.append(entry)
            print(
                backend,
                i,
                round(entry["wall_s"], 4),
                entry["whole_board_j"],
                flush=True,
            )
    return timings, by_pass


def main(attested, package):
    start = s.begin("measured", True)
    gate = s.read("attention", attested)
    assert gate["passed"] and attention.certified(gate["rows"])
    release = vision.read("browser", package)
    assert release["bindings"]["equisymbol/ilm_memory.py"] == c.sha(
        "equisymbol/ilm_memory.py"
    )
    proof = c.read(s.A / "proof.json")["modules"][LEAN]
    c.check(LEAN, proof["source"])
    assert proof["count"] == 10
    assert all(
        case.question in (s.A / "protocol.md").read_text() for case in panel.PANEL
    )
    bound = s.bind(
        s.path("attention"),
        vision.path("browser"),
        s.M,
        s.R / "reference.py",
        s.R / "measure.py",
        s.R / "attention.py",
        s.R / "panel.py",
        LEAN,
        s.A / "proof.json",
        s.A / "theory.md",
        "equisymbol/compiled_ink.py",
        "research/follow_ink/machine.py",
        "research/vision_paths.py",
        *(case.source for case in panel.PANEL if case.source),
    )
    bound |= release["bindings"]
    for k in (CASES, RAW):
        if k.exists():
            raise FileExistsError(k)
    cv2.setNumThreads(1)
    ticks = {}
    before = machine.sample(0)
    init = perf_counter()
    with memory.base.opened("0", columns="off") as app:
        desk = memory.Writers(app)
        for arm in memory.v.ARMS:
            desk.get(arm)
        surface.partner()
        after = endclock()
        second = machine.sample(0)
        ticks["restore"] = dict(
            first=before,
            last=second,
            wall_s=after - init,
            whole_board_j=machine.consumed(before, second),
            gpu=outline(),
        )
        gc.collect()
        torch.cuda.empty_cache()
        base = outline()
        gpu = dict(
            device=torch.cuda.get_device_name(),
            torch=version("torch"),
            transformers=version("transformers"),
            before_capture=base,
        )
        ticks["prepare"] = {}
        with clock(ticks["prepare"]):
            engine = ink.Compiled(desk)
        report = engine.about["recurrent"]
        assert report["launches"] == 52 and report["scratch"] == 936 * 2**20
        print("prepared", report, outline(), flush=True)
        gpu["retained_extra_bytes"] = torch.cuda.memory_allocated() - base["allocated"]
        ticks["inspect"] = {}
        with clock(ticks["inspect"]):
            records = exact(engine)
        assert len(records) == 39
        expected = {
            (r["name"], r["arm"]): (
                c.digest(stable(r["answer"])),
                r["cache"]["preserved"],
            )
            for r in records
            if r["forced"] is None
        }
        assert len(expected) == 36
        gc.collect()
        rows, paired = measure(engine, expected)
        gpu["end"] = outline()
    assert len(rows) == 288
    cases = c.rows(CASES, records)
    times = c.rows(RAW, rows)
    s.publish(
        "measured",
        start,
        bound,
        attention=attested,
        browser=package,
        gpu=gpu,
        program=report,
        intervals=ticks,
        paired=paired,
        cases=cases,
        times=times,
        checked=len(rows),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
