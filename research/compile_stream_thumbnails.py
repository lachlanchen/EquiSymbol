"""Bind training inputs to the smaller reader and check the raw ink interface."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from hashlib import sha256
import sys
from time import perf_counter

import numpy as np
import torch

from research import prepare_stream_pages as data, stream_page_schedule as order
from research import train_stream_page_quotation as prev
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, sha, write
from radial.stream_glance import Selector, ARMS
from radial.stream_thumbnail import Thumbnail

PUBLIC = data.PUBLIC / "glance"
PRIVATE = data.PRIVATE / "glance"
REPORT = PUBLIC / "training-pages.json"
HERE = "research/compile_stream_thumbnails.py"
SOURCE = "e7015ed425d7379b3bb28eb3db840d8fbae47b0e9a02950a754951062b3edc6b"
READER = "e57a83b205cd9be26033f1b79321c2df6d464b49e4a4943ff6b6e95d503234e8"
IMAGES = "08c0555724a85fb6fd2777ead5ed69c8c51e89c92ccb45f6d9c495a4214ba070"
METHOD = "30b02f2d338467688fd52af0ddbbca54eca629929276e044024e54607a885db3"
STEPS = 16384
SCRIPT = [
    HERE,
    "research/stream_page_schedule.py",
    "research/stream_page_quotation.py",
    "research/stream_visual_pretraining.py",
    "radial/stream_thumbnail.cpp",
    "radial/stream_thumbnail.py",
    "radial/stream_glance.py",
    "radial/stream_visual_encoder.py",
    "radial/stream_visual_quotation.py",
    "radial/stream_image_pointer.py",
    "radial/stream_attention_transfer.py",
    "radial/stream_pointer_vision.py",
]


def bindings():
    if not __debug__ or sha(PUBLIC / "design.md") != METHOD or sha(data.SOURCE) != SOURCE:
        raise ValueError("Need the original design and preprocessing")
    path, weight = prev.paths("pages")
    if sha(path) != READER:
        raise ValueError("Wrong reading model")
    reader = read(path)
    assert prev.bindings(IMAGES) == reader["bindings"]
    assert Path(reader["file"]) == weight and sha(weight) == reader["weights"]
    return dict(
        source=SOURCE,
        teacher=READER,
        teacher_weights=reader["weights"],
        pretraining=IMAGES,
        material=prev.REGISTRY,
        plan=METHOD,
        scripts={s: sha(s) for s in SCRIPT},
    )


def dimensions():
    with torch.random.fork_rng(devices=[]):
        return {a: Selector(a).dimensions() for a in ARMS}


def verify(pin, *, bind=True):
    if not pin or not __debug__ or sha(REPORT) != pin:
        raise ValueError("Require signed schedule")
    report = read(REPORT)
    if bind:
        assert report["bindings"] == bindings()
    assert report["dimensions"] == dimensions()
    return report


def prepare(pin):
    start = perf_counter()
    cg = cpu()
    if pin != METHOD or REPORT.exists():
        raise ValueError("Require an unrun study and exact protocol")
    bound = bindings()
    records = data.authenticated(SOURCE)
    batch, spec = order.shuffled(records, STEPS)
    assert batch.shape == (STEPS, order.BATCH) and spec["slots"] == 1610612736
    assert all(x["repeated"] == 0 and x["unique"] > 0 for x in spec["groups"].values())
    for key in order.PINNED:
        r = spec["groups"][key]
        assert r["unique"] == r["available"]
    print("windows", batch.size, spec["slots"], flush=True)
    task = prev.data
    doc = task.verify(prev.REGISTRY)
    roster, keys, labels, bank, layout = task.rows()
    _, questions = task.chapters(roster)
    assert questions == doc["schedule"]
    pictures = list(task.material.images())
    assert len(pictures) == len(bank) - 1 == 10831
    kinds = Counter(str(p.width) + "x" + str(p.height) for p in pictures)
    assert labels.size and len(keys) == len(layout) and len(roster) == 67442
    assert (keys > 0).all() and keys.max() == len(pictures)
    slow = Thumbnail(compiled=False)
    native = Thumbnail(compiled=True)
    tick = perf_counter()
    actual = native(pictures)
    elapsed = perf_counter() - tick
    tick = perf_counter()
    check = slow(pictures)
    control_time = perf_counter() - tick
    target = (actual.astype("f") / 255).astype(np.float16)
    assert np.array_equal(check, actual) and np.array_equal(bank[1:, 128:], target)
    print("optics", actual.shape, elapsed, control_time, flush=True)
    # A full byte census, including every noncanonical training view.
    bins = Counter()
    from safetensors.torch import load_file

    for source, kind in [(data.ATLAS, "frozen"), (data.DATA / "typed.safetensors", "canonical")]:
        obs = load_file(str(source))[kind].view(-1, 384)
        n = len(obs)
        for a in range(0, n, 16384):
            x = obs[a : a + 16384, 128:].float()
            assert x.isfinite().all() and x.min() >= 0 and x.max() <= 1
            bytes_ = (255 * x).round()
            assert torch.equal((bytes_ / 255).half().float(), x)
        bins[kind] = n
    sizes = dimensions()
    assert sizes["shift"]["total"] * 100 <= 40566178
    v = dict(
        bindings=bound,
        dimensions=sizes,
        preparation=spec,
        questions=questions,
        question_pictures=dict(
            total=len(pictures),
            sizes=dict(kinds),
            native_seconds=elapsed,
            reference_seconds=control_time,
            binary=native.digest,
            bytes_sha256=sha256(actual.tobytes()).hexdigest(),
            native_errors=0,
            bank_errors=0,
        ),
        pretraining_views=dict(bins),
        cost=receipt(cg, start),
    )
    write(REPORT, v)
    print(sha(REPORT), dict(bins), v["cost"], flush=True)


if __name__ == "__main__":
    prepare(*sys.argv[1:])
