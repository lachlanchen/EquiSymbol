"""Shared provenance and hard resource bounds for reading and calculating from a shared page."""

import os
from pathlib import Path
from research.ink_span import study as energy
from research.visual_dialogue import common as c

NAME = "return-value"
R = Path("research/return_value")
A = c.BASE / NAME
W = c.HOME / NAME
E = Path("equisymbol")
PLAN = "9ce3c8401de1ac543106feacdeed2b4b86a52a80de6c9af7bdf07c224049d20d"
PARENT = c.HOME / "retained-answers/reader.json"
PIN = "cfe56f4eb7ea83c443226e2eb6ec9c8d6b0ae2e3d3803b96293bfc376703b0b3"
REPLAY = "7535df3f1065ad379285b4daff19a52ef27492c805f52a640e26921d232cfd59"
EARLIER = "26af3d568cb2b94196ab989464c174436fd3440cafe6e00f5fe22235242e0c18"
ARMS = ("cloze",)
PILOTS = ("retained", "result_only", "calculation")
ALL = (*PILOTS, *ARMS)
SEED = 30270408
CU = "8a79e2807998051ddf6d69401bac433423e5c789390720be9d51b8a80ccdaf41"
CHECK = "d1744cc26c9eb70b1483344fe3978448d517afd1c31c17a7e209692cead86562"
PANEL = "8e443812d20da0f0a5fc079a5346323bb49c8f8ca6d3f5a405664017c7a1ceff"
VUCHECK = "5298c5212e6ca0704b83c77d3eec25d2308e1fac072f96bed4b017dafa8dd2ba"
GROUPS = ("calculation", "mixed", "retrieval")
EPOCHS = 8


def path(stage):
    return A / (stage + ".json")


def begin(stage, *extra, gpu=False):
    t = c.start()
    os.umask(0o077)
    assert not path(stage).exists()
    assert int(c.cost(t)["memory.max"]) <= (16 if gpu else 11) << 30
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("-1", ""))
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert W.is_dir() and W.stat().st_uid == os.getuid()
    assert not W.is_symlink() and W.stat().st_mode & 0o077 == 0
    if gpu:
        import torch

        assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name(
            0
        )
        torch.cuda.set_per_process_memory_fraction(0.94, 0)
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = False
    bindings = c.pins(
        [
            c.check(A / "protocol.md", PLAN),
            *sorted(Path("research/reading_quantities").glob("*.py")),
            *sorted(Path("research/variable_questions").glob("*.py")),
            "research/answer_address/restore.py",
            A / "kernel.json",
            A / "law.md",
            *sorted(R.glob("*.py")),
            "research/visual_dialogue/common.py",
            "research/ink_span/study.py",
            "research/formal/ReturnValue.lean",
            "tests/test_return_value.py",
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
    assert total < 8 << 30
    out = c.save(
        path(stage), dict(stage=stage, bindings=b, cost=cost, storage=total, **values)
    )
    read(stage, out)
    print(stage, out, flush=True)


def file(doc, k):
    return c.check(W / k, doc["files"][k])


def rows(doc, k):
    return c.consume(W / k, doc["files"][k])
