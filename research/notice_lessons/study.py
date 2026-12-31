"""Independent one-core sequence and checksums for longer native quotations."""

import os
from pathlib import Path

from research.ink_span import study as energy
from research.visual_dialogue import common as c

NAME = "notice-lessons"
A = c.BASE / NAME
W = c.HOME / NAME
R = Path("research/notice_lessons")
E = Path("equisymbol")
PARENT = c.HOME / "return-value/cloze.json"
PIN = "6c9b8c73ae7088f931ec5fff1c29795738df4a2359d5085d1970d75e9bf08f37"
PLAN = "c19cd86f5d6abbd03006853d9df95fe414e9ff390c4fb3437a0d20817ad1621b"
TRAIN = "3f02da0a544eb6f05ee8b7b5f329594fdbe568d82c071a47b6668966809cd70d"
DEV = "5ced8cbe6617c132999a57b3ab910fc242501357fc99cbc5a1802f0a1b9ce4bf"
SEED = 30270426
ARTICLES = "7535df3f1065ad379285b4daff19a52ef27492c805f52a640e26921d232cfd59"
NUMBERS = "bab95ed3ada3ac4cd24ffb584e1e69cc6996d60a7d4700cc78468c5a5effa382"
MODES = ("small", "full")
ARMS = ("original", "initial", "small", "limited", "full")
VIEWS = ("pictured", "typed")
DRAWS = 10000


def code():
    return [
        E / "quote_lessons.py",
        E / "long_quotes.py",
        E / "quote_fit.py",
        *[
            E / (v + ".py")
            for v in (
                "paragraph_reader",
                "addressed_reader",
                "responsive_page",
                "number_places",
                "phrase_reader",
                "visible_reply",
                "mark_sheet",
                "turn_reader",
                "direct_reader",
                "visual_cache",
                "visual_features",
                "page_reflow",
                "window_reader",
                "window_system",
                "evidence_reader",
                "numerical_vision",
                "phrase_runs",
                "phrase_system",
                "pipeline",
                "vision",
                "page_flow",
            )
        ],
        "radial/stream_image_pointer.py",
        "radial/stream_selection_input.py",
        "radial/stream_exchange.py",
        "radial/stream_unlabelled_reader.py",
        "radial/stream_folio.py",
        "radial/ilm/tokens.py",
        c.check(PARENT, PIN),
        *c.read(PARENT, PIN)["files"].keys(),
    ]


def path(stage):
    return A / (stage + ".json")


def begin(stage, *extra, gpu=False):
    t = c.start()
    os.umask(0o077)
    assert not path(stage).exists()
    assert int(c.cost(t)["memory.max"]) <= 16 << 30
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
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.benchmark = False
    return t, c.pins(
        [
            c.check(A / "protocol.md", PLAN),
            R / "study.py",
            "research/visual_dialogue/common.py",
            "research/ink_span/study.py",
            *extra,
        ]
    )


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
    assert cost["wall_s"] < 10800
    assert cost["memory.swap.peak"] == "0"
    total = sum(p.stat().st_size for p in W.rglob("*") if p.is_file())
    assert total < 12 << 30
    out = c.save(
        path(stage), dict(stage=stage, bindings=b, cost=cost, storage=total, **values)
    )
    read(stage, out)
    print(stage, out, flush=True)


def file(doc, k):
    return c.check(W / k, doc["files"][k])


def rows(doc, k):
    return c.consume(W / k, doc["files"][k])
