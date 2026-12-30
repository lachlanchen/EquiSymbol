"""Bind the hypothesis, sources and one-device costs of the shared-onset trial."""

import os
from pathlib import Path

from research.continuing_ink import study as prior
from research.continuing_ink.study import c, energy
from equisymbol import first_mark as m
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon, partner_bytes


A = c.BASE / "first-mark"
R = Path("research/first_mark")
W = c.HOME / "first-mark"
PLAN = "f66554702ba5897fdbe7cf4853d6fa44f728189685b82878e7c1e752bb157efd"
FIT = "16a816b60dbb430c48a8605c2a181a34498a1a3d0b5b799e6f43c08f83f7140b"
RESTORE = "997602002c380cdb3b47358a15ed9ab057bade2de691ca387da9dbd3977106a8"
SCREENS = "ea136a3cc5bcfe76075a3f3639b8efed5927d8520a352856e400153d973119c7"
CONTROL = "6c48ce8a4fdd7b187f9bb31f058ba61ebf5b7ac1ede15aad7007e7f031fb8e97"
AUDIT = "826dcf6334605ceee88bb57dc2160e8280d31d61e68e23f4b58cf9439252ec82"
SEED = 30270143
DRAW = 30270144
COURSE = "course/train.jsonl.gz"
TRAIN = 6395
TESTS = ("val", "test")
GROUPS = {"val": 920, "test": 919}
RULES = (
    "stock",
    "adapted",
    "guided",
    "mixed",
    "displaced",
    "clean",
    "adapted_displaced",
)


def bindings():
    return [
        R / "study.py",
        R / "__init__.py",
        A / "kernel.json",
        "research/formal/FirstMark.lean",
        "research/visual_dialogue/common.py",
        "research/ink_span/study.py",
        "research/continuing_ink/study.py",
        "radial/ilm/tokens.py",
        "radial/stream_actions.py",
        "radial/stream_visual_slots.py",
        "equisymbol/visible_reply.py",
        "equisymbol/first_mark.py",
        "equisymbol/first_mark_visual.py",
        "equisymbol/strip_author.py",
        "equisymbol/visual_dialogue/network.py",
        "equisymbol/reading_on/filter.py",
        "equisymbol/reading_on/model.py",
        "equisymbol/continuing_ink.py",
        "equisymbol/story_writer.py",
        "tests/test_first_mark.py",
    ]


def path(key):
    return A / (key + ".json")


def curves():
    doc = prior.read("materials", FIT)
    book = Carrier.receive(
        lexicon(), prior.file(doc, "study/alphabet.eqg").read_bytes()
    )
    code = m.Strips(book, partner_bytes())
    assert code.size == doc["palette"]["letters"] + 1 == 705
    return doc, code


def read(key, pin):
    doc = c.read(path(key), pin)
    assert doc["stage"] == key and doc["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(doc["bindings"])
    for name, stamp in doc.get("files", {}).items():
        c.check(W / name, stamp)
    return doc


def records(doc, key):
    return c.consume(W / key, doc["files"][key])


def start(key, *deps, gpu=False):
    os.umask(0o077)
    t = c.start()
    assert int(c.cost(t)["memory.max"]) <= ((16 if gpu else 10) << 30)
    assert not path(key).exists()
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert (
        W.stat().st_uid == os.getuid()
        and not W.is_symlink()
        and not W.stat().st_mode & 0o077
    )
    device = None
    if gpu:
        import torch

        assert (
            os.environ["CUDA_VISIBLE_DEVICES"] == "0" and torch.cuda.device_count() == 1
        )
        assert "4090" in torch.cuda.get_device_name()
        torch.cuda.set_per_process_memory_fraction(0.92, 0)
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        device = energy.energy()
    else:
        assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in ("", "-1")
    return t, c.pins([c.check(A / "protocol.md", PLAN), *bindings(), *deps]), device


def finish(key, start, **fields):
    t, b, board = start
    if board is not None:
        fields["board"] = energy.measure(board)
        assert fields["board"]["allocated"] < 23 << 30
    c.verify(b)
    total = sum(p.stat().st_size for p in W.rglob("*") if p.is_file())
    assert total < 12 << 30
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0"
    pin = c.save(
        path(key), dict(stage=key, bindings=b, cost=cost, added=total, **fields)
    )
    read(key, pin)
    print(key, pin, flush=True)
