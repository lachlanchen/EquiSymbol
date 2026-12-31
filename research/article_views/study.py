"""Private sources, original fitting order and signed costs for article views."""

import os
from pathlib import Path

from research.visual_dialogue import common as c
from research.ink_span import study as energy


ROOT = Path("research/article_views")
PUBLIC = c.BASE / "article-views"
WORK = c.HOME / "article-views"
PLAN = "36c1ea99a750d6e8db7b2a66c0e76f8040384f52e8e5f925efa36bfab445abc9"
QUESTIONS = "97e11facb0789c0f58288b75f9fe882c07562139ec48e0cb0cb5496e55bfd0f2"
COURSE = "56ee7ed383e10c0a12b6befcdd6c2143c2e535b8a9d07be3d7e840d7f0dba9ce"
E = Path("equisymbol")
METHODS = ("Joint", "Inside", "Across")
SEED = 30270188


def path(key):
    return PUBLIC / (key + ".json")


def begin(stage, *files, gpu=False):
    t = c.start()
    os.umask(0o077)
    assert __debug__ and not path(stage).exists()
    assert int(c.cost(t)["memory.max"]) <= 20 << 30
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert (
        WORK.is_dir()
        and not WORK.is_symlink()
        and WORK.stat().st_uid == os.getuid()
        and not WORK.stat().st_mode & 0o077
    )
    bound = c.pins(
        [
            ROOT / "__init__.py",
            ROOT / "study.py",
            "research/visual_dialogue/common.py",
            "research/ink_span/study.py",
            c.check(PUBLIC / "protocol.md", PLAN),
            c.check(PUBLIC / "questions.json", QUESTIONS),
            *files,
        ]
    )
    if gpu:
        import torch

        assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name(
            0
        )
        torch.cuda.set_per_process_memory_fraction(0.94, 0)
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = False
    return t, bound


def read(key, h):
    doc = c.read(path(key), h)
    assert doc["stage"] == key and doc["bindings"][str(PUBLIC / "protocol.md")] == PLAN
    c.verify(doc["bindings"])
    return doc


def finish(key, t, b, *, board=None, **items):
    if board is not None:
        items["board"] = energy.measure(board)
        assert items["board"]["allocated"] < 23 << 30
    c.verify(b)
    size = sum(f.stat().st_size for f in WORK.rglob("*") if f.is_file())
    assert size <= 5 << 30
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0"
    body = dict(stage=key, bindings=b, cost=cost, storage=size, **items)
    h = c.save(path(key), body)
    read(key, h)
    print(key, h, flush=True)


def file(doc, k):
    return c.check(WORK / k, doc["files"][k])


def entries(doc, k):
    return c.consume(WORK / k, doc["files"][k])


def model(arm):
    assert arm in METHODS
    return "joint.safetensors" if arm == "Joint" else f"{arm}.safetensors"
