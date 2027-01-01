"""Bindings, ownership and numerical limits of the bilingual writing comparison."""

import os
from pathlib import Path

from research.open_reading import study as earlier
from research.ink_translation import study as initial, book, course as course
from research.chat_assets import CHECKPOINT, WEIGHTS, REVISION as REVISION
from research.visual_dialogue import common as c


NAME = "following-ink"
A, W = c.BASE / NAME, c.HOME / NAME
E, R = Path("equisymbol/following_ink"), Path("research/following_ink")
PLAN = "5a5546efd79667e476b1398a7da0d3a6881ddb0ff09ac418ac3862bbae6a680c"
METHOD = "0f765fbb0df49fef4f2091a367899cb6d54ceb0b78a54d6f86aa69a2fb64edb5"
SEED = 30270228
WMT = Path.home() / ".cache/equisymbol/following-ink/wmt25.jsonl"
WMT_URL = "https://raw.githubusercontent.com/wmt-conference/wmt25-general-mt/2fc0874d85278d8c7e0807951e54d8422e7957e4/data/wmt25-genmt.jsonl"
WMT_SHA = "33b14dc670e28225ce742290718c513c1545c2c500d33667a4d01d776ca58dbc"
TOK = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
ARCH = "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd"
INHERITED = {"model.safetensors": WEIGHTS, "tokenizer.json": TOK, "config.json": ARCH}
OLD = {
    "course": "0dfb7f238f04456a1cdf9a3fe226227baf7083bfce47a2c65a21f325c6a0f995",
    "book": "620cc9b284711c2e2182949278f39ff72c2f3b7835bac419d977fe4b1b0be924",
    "outputs": "1c000e729a35813d3f6b71ce35ae085a729819e5503e0b420b368e9d8c32eff7",
    "inputs": "09fb8ea938f5ea06b7544ad4522d188f54ffb347bd4b05767b4d80eb7ab66ce8",
    "verification": "ecbf7c5bae4ef901c9c59f45bb658555ad826f104b10ecdcab068e7c8ecdc0af",
    "write": "c8747fe8b99050338ff6fd69aa1d15b2215109aebc320d17d10534fb2b20366d",
    "score": "ef785d772dfcbe54f3f02b6d5e5a846450ffc87812e70f95aa13ce86e26e5fc8",
    "audit": "7661617cba46a46d4452b6fff8afd62bcd8d499119868edcebd4cf477c37f410",
}
CODE = [
    R / "__init__.py",
    E / "__init__.py",
    "research/chat_assets.py",
    initial.R / "study.py",
    initial.R / "book.py",
    initial.R / "course.py",
    *initial.CODE,
]


def prior(k):
    return initial.read(k, OLD[k])


def inventory():
    return c.read(initial.file(prior("book"), book.FILE))


def path(stage):
    return A / (stage + ".json")


def pretrain(name):
    return c.check(CHECKPOINT / name, INHERITED[name])


def begin(stage, *more, gpu=False):
    t = c.start()
    os.umask(0o077)
    assert not path(stage).exists()
    assert int(c.cost(t)["memory.max"]) <= 16 << 30
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert (
        W.is_dir()
        and W.stat().st_uid == os.getuid()
        and not W.is_symlink()
        and W.stat().st_mode & 0o077 == 0
    )
    if gpu:
        import torch

        assert not torch.cuda.is_initialized()
        assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name(
            0
        )
        torch.cuda.set_per_process_memory_fraction(
            min(0.935, (22 << 30) / torch.cuda.get_device_properties(0).total_memory), 0
        )
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = False
    b = c.pins(
        [
            R / "__init__.py",
            R / "study.py",
            "research/vision_paths.py",
            "research/visual_dialogue/common.py",
            "research/ink_span/study.py",
            earlier.R / "study.py",
            c.check(A / "protocol.md", PLAN),
            c.check(A / "training.md", METHOD),
            *CODE,
            *more,
        ]
    )
    return t, b


def read(stage, pin):
    d = c.read(path(stage), pin)
    assert (
        d["stage"] == stage
        and d["verified"]
        and d["bindings"][str(A / "protocol.md")] == PLAN
    )
    c.verify(d["bindings"])
    return d


def file(doc, k):
    return c.check(W / k, doc["files"][k])


def rows(doc, k):
    return c.consume(W / k, doc["files"][k])


def finish(stage, t, b, *, board=None, **values):
    if board is not None:
        measured = earlier.energy.measure(board)
        assert measured["allocated"] < 22 << 30
        values["board"] = measured
    c.verify(b)
    cost = c.cost(t)
    storage = sum(p.stat().st_size for p in W.rglob("*") if p.is_file())
    assert storage < 10 << 30 and cost["wall_s"] < (360 if stage == "fit" else 170) * 60
    assert cost["memory.swap.peak"] == "0"
    out = c.save(
        path(stage),
        dict(
            stage=stage, bindings=b, cost=cost, storage=storage, verified=True, **values
        ),
    )
    read(stage, out)
    print(stage, out, flush=True)
