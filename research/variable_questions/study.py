"""Shared provenance and hard resource bounds for the calculation experiment."""

import os
from pathlib import Path
from research.ink_span import study as energy
from research.visual_dialogue import common as c

NAME = "variable-questions"
R = Path("research/variable_questions")
A = c.BASE / NAME
W = c.HOME / NAME
E = Path("equisymbol")
PLAN = "11e671640b9ec5cfe30f20c40b674a642a654db9bcbc017733f99aaec7901162"
PARENT = c.HOME / "retained-answers/reader.json"
PIN = "cfe56f4eb7ea83c443226e2eb6ec9c8d6b0ae2e3d3803b96293bfc376703b0b3"
ARMS = ("result_only", "calculation")
ALL = ("retained", *ARMS)
SEED = 30270322


def path(stage):
    return A / (stage + ".json")


def begin(stage, *extra, gpu=False):
    t = c.start()
    os.umask(0o077)
    assert not path(stage).exists()
    assert int(c.cost(t)["memory.max"]) <= (20 if gpu else 11) << 30
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("-1", ""))
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert W.is_dir() and W.stat().st_uid == os.getuid()
    assert not W.is_symlink() and W.stat().st_mode & 0o077 == 0
    assert not gpu
    bindings = c.pins(
        [
            c.check(A / "protocol.md", PLAN),
            *sorted(Path("research/reading_quantities").glob("*.py")),
            *sorted(R.glob("*.py")),
            "research/visual_dialogue/common.py",
            "research/ink_span/study.py",
            "research/formal/ReadingQuantities.lean",
            "tests/test_variable_questions.py",
            "research/parallel_reading/sources.py",
            *(
                E / (k + ".py")
                for k in (
                    "addressed_reader",
                    "numerical_vision",
                    "number_places",
                    "responsive_page",
                    "paragraph_reader",
                    "evidence_reader",
                    "window_reader",
                    "phrase_reader",
                    "visual_cache",
                    "phrase_runs",
                    "phrase_system",
                )
            ),
            E / "phrase_runs.cpp",
            c.check(PARENT, PIN),
            *extra,
        ]
    )
    return t, bindings


def read(stage, pin):
    d = c.read(path(stage), pin)
    assert d["stage"] == stage and d["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(d["bindings"])
    return d


def finish(stage, t, b, *, board=None, **values):
    if board is not None:
        measure = energy.measure(board)
        assert measure["allocated"] < 23 << 30
        values["board"] = measure
    c.verify(b)
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0"
    total = sum(p.stat().st_size for p in W.rglob("*") if p.is_file())
    assert total < 4 << 30
    out = c.save(
        path(stage), dict(stage=stage, bindings=b, cost=cost, storage=total, **values)
    )
    read(stage, out)
    print(stage, out, flush=True)


def file(doc, k):
    return c.check(W / k, doc["files"][k])


def rows(doc, k):
    return c.consume(W / k, doc["files"][k])
