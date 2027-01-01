"""Bindings, ownership and numerical limits of the bilingual writing comparison."""

import os
from pathlib import Path

from research.open_reading import study as earlier
from research.vision_paths import raw_root
from research.visual_dialogue import common as c
from . import download

NAME = "ink-translation"
A, W = c.BASE / NAME, c.HOME / NAME
E, R = Path("equisymbol/ink_translation"), Path("research/ink_translation")
PLAN = "a3a3f2e34474cf041cf57edb4001a4efb61c8a2521bf8d46ec3606df1891a5ce"
METHOD = "2520e6be1b15b1df40ea672232efb33a399000df0f2d9ce7dff9efb59260d27b"
SEED = 30270226
EXPORT = "eda99c37b64d9e3af0afbb51c9d6135ec9b86a9e61093a85f34950ab5232c3ee"
RELEASE = "0937ba9850e7cc8f9d817ddd246a62c2d9ba1a7375fee674bc5218914e7f0321"
PANEL = "8ee4f9de7b8b79d5c4d902a0759af3e9ac684a0c078a649e642870ff309a3cdf"
REVISION = "408d9bc410a388e1d9aef112a2daba955b945255"
TRANSFORMER = (
    Path.home()
    / ".cache/huggingface/hub/models--Helsinki-NLP--opus-mt-en-zh/snapshots"
    / REVISION
)
PRETRAIN = {
    "config.json": "bcae8ed74fed77fb51c58462b62397fee6b1a1a34aece79183a0dd02ad329e71",
    "vocab.json": "f1832ca38f7aa158b9a944ff583e4901e6b37d9d4ad9241f03838e636e9cfb03",
    "source.spm": "5775ddc9e3ff2fae91554da56468ad35ff56edaba870fea74447bc7234bfdaa8",
    "pytorch_model.bin": "69a1d6ec829cee349360b3b677ac0aa99a7d88822d1a6578370029efffdca3f5",
}
WIN = download.CACHE / "en-zh_CN.jsonl"
SCREEN = download.CACHE / "pages.parquet"
LABELS = "984ec4da714800aae2b9ee6e2601d1cadb01a770e01ed385d5283ce7a0585287"
IMAGES = download.CHECK["pages.parquet"][-1]
CORPORA = {
    "news_commentary/v18.en-zh.tsv.gz": "47288c33b6b3f6c2494da0bda3c66e5ff2ba5891a1b2334a309ec4275255543b",
    "ted2020/en-zh_cn.txt.zip": "f1a4e205458d67318d1eee31121c5350b3748caa2bca654a6b52a4a69e8d6202",
    "opus100-en-zh/train.parquet": "e48b522a92493526c39bb9417a5ece77cf406b07c59797bc652072b296914dd9",
}
SOURCE = [raw_root() / k for k in CORPORA]
CODE = [
    E / "__init__.py",
    E / "addresses.py",
    *earlier.TILES,
    "equisymbol/visual_grid.py",
    "equisymbol/line_alphabet.py",
    "radial/stream_folio.py",
    "radial/ilm/tokens.py",
    "equisymbol/paired_stream.py",
]
ARMS = ("write", "predict")
SYSTEMS = (*ARMS, "original")


def path(stage):
    return A / (stage + ".json")


def begin(stage, *more, gpu=False):
    t = c.start()
    os.umask(0o077)
    assert not path(stage).exists()
    assert int(c.cost(t)["memory.max"]) <= 12 << 30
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
            R / "download.py",
            "research/vision_paths.py",
            "research/visual_dialogue/common.py",
            "research/ink_span/study.py",
            earlier.R / "study.py",
            c.check(A / "protocol.md", PLAN),
            c.check(A / "training.md", METHOD),
            c.check(earlier.path("export"), EXPORT),
            c.check(earlier.path("python"), RELEASE),
            *CODE,
            *more,
        ]
    )
    return t, b


def teacher(name):
    return c.check(TRANSFORMER / name, PRETRAIN[name])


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
    assert storage < 8 << 30 and cost["wall_s"] < 179 * 60
    assert cost["memory.swap.peak"] == "0"
    out = c.save(
        path(stage),
        dict(
            stage=stage, bindings=b, cost=cost, storage=storage, verified=True, **values
        ),
    )
    read(stage, out)
    print(stage, out, flush=True)
