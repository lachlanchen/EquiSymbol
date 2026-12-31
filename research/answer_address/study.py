"""One precommitted comparison of the locations supporting a response."""

import os
from pathlib import Path
from research.ink_span import study as energy
from research.visual_dialogue import common as c
from research.reading_windows import study as articles  # noqa: F401
from research.paragraph_arithmetic import study as calc  # noqa: F401

NAME = "answer-address"
R = Path("research/answer_address")
A = c.BASE / NAME
W = c.HOME / NAME
E = Path("equisymbol")
PLAN = "c0f4fa3c1ff125d2cfa32ee61690b65b386bca0389b3f30a230b908e5c4d7520"
LESSONS = "96e00b64502a1923fbd2bcb3e7dc721a96a208fdef8866b152a8ec1abfb383cb"
JOINT = "6c2e939558ee9e42819a4ec3ac41e44ff089d52a1ff07e214416d658312eeaa8"
NUMBERS = "b051cb271d543225d06b8a2d6e38b765e6c453cd48767a63096b746eecd2131f"
PLACES = "ef0a69504c3fa67f44df0c5912ee75b5fb483b70a37df3116c0cf0e58ca64af6"
ARITHMETIC = "54bbe861a792c387a885cc12623014dea8046775b45e6b514034af4a861884ea"
PRIOR = "6f95ec3c8b6e0c3eed480291959bd20b2c744770943a51f7c2e1a5141b237234"
ARMS = ("page", "address")
SEED = 30270186
EPOCHS = 2


def path(stage):
    return A / (stage + ".json")


def begin(stage, *more, gpu=False):
    t = c.start()
    os.umask(0o077)
    assert not path(stage).exists()
    assert int(c.cost(t)["memory.max"]) <= (20 if gpu else 11) << 30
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
    b = c.pins(
        [
            c.check(A / "protocol.md", PLAN),
            A / "kernel.json",
            A / "law.md",
            R / "__init__.py",
            R / "study.py",
            "research/visual_dialogue/common.py",
            "research/ink_span/study.py",
            "research/formal/AnswerAddress.lean",
            "tests/test_addressed_reader.py",
            E / "addressed_reader.py",
            E / "number_places.py",
            E / "numerical_vision.py",
            E / "evidence_reader.py",
            E / "phrase_reader.py",
            E / "window_reader.py",
            E / "phrase_runs.py",
            E / "phrase_runs.cpp",
            E / "visual_cache.py",
            "research/reading_windows/study.py",
            "research/paragraph_arithmetic/study.py",
            *more,
        ]
    )
    return t, b


def read(stage, pin):
    d = c.read(path(stage), pin)
    assert d["stage"] == stage and d["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(d["bindings"])
    return d


def finish(stage, t, b, *, board=None, **values):
    if board is not None:
        v = energy.measure(board)
        assert v["allocated"] < 23 << 30
        values["board"] = v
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
