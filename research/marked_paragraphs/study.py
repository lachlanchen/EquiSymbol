"""Integrity and resource limits for the marked paragraph comparison."""

import os
from pathlib import Path
from research.visual_dialogue import common as c

PLAN = "3a7ed28d5f638978097d9d50a12d7027524a0a2ce10be1620acec18c3f87c6ca"
NAME = "marked-paragraphs"
A, W = c.BASE / NAME, c.HOME / NAME
E = Path("equisymbol/marked_paragraphs")
R = Path("research/marked_paragraphs")
SEED = 30270513


def path(name):
    return A / (name + ".json")


def begin(stage, *files, gpu=False):
    t = c.start()
    os.umask(0o077)
    W.mkdir(mode=0o700, exist_ok=True)
    assert (
        W.is_dir()
        and not W.is_symlink()
        and W.stat().st_uid == os.getuid()
        and not W.stat().st_mode & 0o077
    )
    assert not path(stage).exists() and int(c.cost(t)["memory.max"]) <= 14 << 30
    assert len(os.sched_getaffinity(0)) == 1 and os.getenv(
        "CUDA_VISIBLE_DEVICES", ""
    ) in (("0",) if gpu else ("", "-1"))
    if gpu:
        import torch

        assert not torch.cuda.is_initialized()
        assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name(
            0
        )
        torch.cuda.set_per_process_memory_fraction(
            min(0.9, (20 << 30) / torch.cuda.get_device_properties(0).total_memory), 0
        )
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = False
    return t, c.pins(
        [
            c.check(A / "protocol.md", PLAN),
            R / "study.py",
            R / "__init__.py",
            E / "page.py",
            E / "sight.py",
            E / "measure.py",
            R / "optimize.py",
            E / "__init__.py",
            "research/visual_dialogue/common.py",
            *files,
        ]
    )


def read(stage, pin):
    d = c.read(path(stage), pin)
    assert (
        d["stage"] == stage
        and d["verified"]
        and d["bindings"][str(A / "protocol.md")] == PLAN
    )
    c.verify(d["bindings"])
    return d


def file(doc, key):
    return c.check(W / key, doc["files"][key])


def rows(doc, key):
    import gzip
    import json

    with gzip.open(file(doc, key)) as f:
        for line in f:
            yield json.loads(line)


def finish(stage, t, b, *, board=None, **fields):
    if board is not None:
        from research.answer_runs import study as first

        meter = first.earlier.energy.measure(board)
        assert meter["allocated"] < 22 << 30
        fields["board"] = meter
    c.verify(b)
    cost = c.cost(t)
    size = sum(p.stat().st_size for p in W.rglob("*") if p.is_file())
    assert size < 4 << 30 and cost["memory.swap.peak"] == "0" and cost["wall_s"] < 10800
    pin = c.save(
        path(stage),
        dict(stage=stage, bindings=b, verified=True, cost=cost, storage=size, **fields),
    )
    read(stage, pin)
    print(stage, pin, flush=True)


SOURCE = "37457def0c0ad0f86ab186d765945343bf89b46a0585dcbe3d1cd30033485c7d"
PRIOR_DETECTOR = "8c3e54d288c4ddcd69769f81d0edfbd02f6d0f7293ddda893ce40ee32d274481"
PRIOR = "89b1fc5cc3c1e27ddf372d4ee975f154afac34a2f1fc2b6d33505b2fec57ad2b"
CASES = "22c301acdbe3802e1cbc49c6f8343cf850c76059811e9ca7ca4ce92d8ddf082a"
OLD_GRADES = "22c1aee6a83aa4de344a4968974740a4254dcf9d37e77fe57a0cd3d245290d43"
SHARED = "27e4d1efb337194b9279f3848de3f7eeee8077f0afac72126fad98a062baeea8"
PANEL = "f6f14fa4b1bf2d3e1b3095be8a0e42bedcb04c21e074201262658b792040f1aa"
VIEWS = ("first", "second")
M = Path("equisymbol")


def cases():
    from research.ink_in_context.study import E

    return list(c.consume(E / "cases.jsonl.gz", CASES))
