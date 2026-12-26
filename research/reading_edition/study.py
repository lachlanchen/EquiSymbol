"""Files and stage boundaries for the full-page illustration check."""

from pathlib import Path
from time import perf_counter
from contextlib import contextmanager
import os
import cv2
import torch
from equisymbol import ilm_reader, scan_alphabet
from research.follow_ink import machine
from research.scan_alphabet import choose
from research.visual_dialogue import common as c
from research.sightline.checkout import list_files

A = c.BASE / "reading-edition"
R = Path("research/reading_edition")
W = c.HOME / "reading-edition"
LIST = Path("ilm-reader-files.txt")
PLAN = "7d5316105cb7197c3aa560dd5c94b03d7e4adace375d849074d6bde329feabde"
SOURCE = "d1b212faec54f6fcb1c191627e1d11c0b20b61d99600347c9d6ed208db8e3aa0"
REFERENCE = "56894a394eb044c099cfb59dd2d0846024ffe4f2b1a2f58bc5e040366cbed980"
OLD = "caac15df86a08db423fd3d8044a0f08c15ae4dd54f4849653a770b5bab91bc8e"
SHIPPING = "3f7dfd26acf4aec06ad819f2b0eacef015ab7bec41d1148671855597de5c3bc6"
PAGES = c.BASE / "reading-desk/pages.json"
VIEWS = ("horizontal", "spelling")
QUESTIONS = {
    "zh": "按要求的顺序只展示本页有的字形。如有两个不同的字形，请简要比较一处可见的差别。没有的请说明。",
    "en": "Show only the requested forms present on this page, in order. If there are two different forms, briefly compare one visible feature. Say which forms are absent.",
}


def pair(i):
    seq = [q for q in choose.inputs(i) if q["kind"] == "pair"]
    assert [q["language"] for q in seq] == ["zh", "en"]
    return tuple(q["question"] + "\n" + QUESTIONS[q["language"]] for q in seq)


def shipping():
    # Project out the contents of the earlier answers and target boxes.
    pages = c.read(PAGES, SHIPPING)["cases"]
    for row in pages["rows"]:
        path = PAGES.parent / (row["name"] + ".png")
        yield c.check(path, pages["files"][path.name]), row["queries"]


def begin(name, gpu=False):
    start = c.start()
    if gpu != (os.environ.get("CUDA_VISIBLE_DEVICES") == "0"):
        raise RuntimeError("Unexpected GPU state")
    if path(name).exists():
        raise FileExistsError(name)
    c.check(A / "protocol.md", PLAN)
    W.mkdir(parents=True, mode=0o700, exist_ok=True)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise PermissionError(W)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    return start


def path(stage):
    return A / (stage + ".json")


def bind(*extra):
    base = {str(A / "protocol.md"): PLAN, str(choose.OUT): SOURCE, str(PAGES): SHIPPING}
    c.verify(base)
    return (
        c.common()
        | base
        | c.pins(
            [
                R / "study.py",
                R / "__init__.py",
                "research/scan_alphabet/choose.py",
                "research/stream_whole_questions.py",
                "research/stream_plate_sources.py",
                "research/follow_ink/machine.py",
                *extra,
            ]
        )
    )


def install(private_camera=False):
    required = list_files(LIST.read_text())
    if any(not f.is_file() or f.is_symlink() for f in required):
        raise ValueError("An installation file is missing")
    if private_camera:
        cfg = c.read(scan_alphabet.MOUNT, scan_alphabet.EXPECTED)
        for ref in cfg["assets"].values():
            f = c.check(ref["file"], ref["sha256"])
            if f not in required:
                required.append(f)
        required.append(Path(scan_alphabet.MOUNT))
    return required


def read(stage, pin):
    if not pin:
        raise ValueError("An external digest is required")
    row = c.read(path(stage), pin)
    assert row["stage"] == stage and row["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(row["bindings"])
    return row


def publish(stage, start, bindings, **record):
    c.verify(bindings)
    h = c.save(
        path(stage), dict(stage=stage, bindings=bindings, cost=c.cost(start), **record)
    )
    print(stage, h, round(c.cost(start)["wall_s"], 3), flush=True)


@contextmanager
def opened(meta, *, shelf=False):
    first = machine.sample(0)
    t = perf_counter()
    with ilm_reader.opened("0", columns="required", shelf=shelf) as model:
        now = tick()
        info = model.about
        assert info["components"]["backbone"] == 8767123696 and info["camera"]
        print(
            "writer",
            info["parameters"],
            info["components"]["backbone"],
            round(now - t, 3),
            flush=True,
        )
        desk = model._desk
        assert model._gate.base.net is desk.book.reader.net is model._ink.net
        meta.update(
            device=torch.cuda.get_device_name(0),
            torch=torch.__version__,
            allocator_fraction=0.94,
            setup_s=now - t,
            reader=info,
            atlas=dict(
                entries=len(desk.book.book.entries),
                pictures=sum(desk.book.book.counts.values()),
            ),
        )
        yield model
        meta.update(
            allocated_peak=torch.cuda.max_memory_allocated(),
            reserved_peak=torch.cuda.max_memory_reserved(),
        )
        assert not model._gate.active and not model._gate.delta.in_use
    final = machine.sample(0)
    meta.update(
        first=first,
        final=final,
        whole_board_j=machine.consumed(first, final),
        wall_s=perf_counter() - t,
    )


def tick():
    torch.cuda.synchronize()
    return perf_counter()
