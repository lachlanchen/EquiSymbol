"""Make latent targets from the intact training pages. No evaluation pages or edited views."""

from __future__ import annotations
from math import ceil
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from safetensors.torch import load_file, save_file
from equisymbol.visual_dialogue import ink, visual_quote as v
from research.stream_runtime import job
from research.follow_ink import machine, paper, project
from research.visual_quote.fit import project_once
from .compose import serving, course
from .study import c, R, M, E, CACHE, admission, base, pins, receive, publish

FILE = CACHE / "intact.safetensors"


def boxes(sheet, spans, grid):
    """Each scalar gets equal weight. Sum exact areas inside its box before averaging."""
    h, w = v.grid(grid)
    A = torch.zeros(4, h * w, dtype=torch.float64)
    for i, (a, b) in enumerate(spans):
        if not (0 <= a < b <= len(sheet.boxes)):
            raise ValueError("Invalid interval")
        for rect in sheet.boxes[a:b]:
            for j, mass in paper.weights((rect,), sheet.image.size, h, w):
                A[i, j] += mass / (b - a)
    if not torch.allclose(
        A[: len(spans)].sum(-1),
        torch.ones(len(spans), dtype=A.dtype),
        rtol=0,
        atol=1e-11,
    ):
        raise ArithmeticError("Wrong character mass")
    return A.float()


def directions(rows, course_rows, prefix):
    bank = project.Bank(prefix["projection"])
    assert len(course_rows) == 3472 and len(rows) == 3472
    mats = []
    hashes = []
    for i, row in enumerate(rows):
        j = row["ordinal"]
        doc = course_rows[j]
        ref = bank.rows[4 * j]
        obj = ref["student"]["planes"][0]
        spans = row["spans"]
        if not (
            i == j
            and doc["key"] == row["key"] == ref["key"]
            and row["ids"] == [q["id"] for q in doc["questions"]]
            and [spans[z] for z in row["answers"]]
            == [q["sites"][0] for q in doc["questions"]]
        ):
            raise ValueError("Shifted teaching source or wrong answer")
        sheet = project.picture_page(doc, True)
        sig = ink.visual_hash(sheet.image)
        if sig != obj["rgb"] or list(sheet.image.size) != list(obj["size"]):
            raise ValueError("Different original page")
        hashes.append(sig)
        mats.append(boxes(sheet, spans, obj["grid"]))
        if (i + 1) % 500 == 0:
            print("intact", i + 1, flush=True)
    return mats, c.digest("".join(hashes))


@torch.inference_mode()
def gather(prefix, matrices, device):
    t = machine.now()
    (pages, old_queries, old_labels, valid), stats = project_once(prefix, device)
    stats["load_s"] = machine.now() - t
    del old_labels, old_queries
    n = len(pages)
    if [m.shape[-1] for m in matrices] != valid.sum(-1).tolist():
        raise ValueError("Grid mismatch")
    mat = (
        torch.nn.utils.rnn.pad_sequence([m.T for m in matrices], batch_first=True)
        .transpose(1, 2)
        .to(device)
    )
    nums = (mat.sum(-1) > 0).sum(-1)
    if int(nums.sum()) != 10403:
        raise ValueError("Missing original word")
    chunks = []
    for f in range(0, n, 16):
        z = v.center(pages[f : f + 16], valid[f : f + 16])
        chunks.append((mat[f : f + 16] @ z).cpu())
    target = torch.cat(chunks)
    if (
        not target.isfinite().all()
        or (target.square().sum(-1) > 0).sum().item() != 10403
    ):
        raise ValueError("Degenerate representation")
    stats["steps"] = ceil(n / 16)
    return target, stats


def save(path, items):
    if path.exists():
        raise FileExistsError(path)
    with TemporaryDirectory(dir=path.parent) as tmp:
        p = Path(tmp) / path.name
        save_file({k: x.contiguous() for k, x in items.items()}, p)
        data = load_file(p)
        if any(not torch.equal(data[k], x) for k, x in items.items()):
            raise ArithmeticError("Stored array drift")
        p.rename(path)
    return dict(
        digest=c.sha(path),
        bytes=path.stat().st_size,
        shapes={k: list(x.shape) for k, x in items.items()},
    )


def main(detector):
    clock = admission("teacher", 20)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if FILE.exists():
        raise FileExistsError(FILE)
    fixed = pins()
    d = receive("detector", detector)
    rows = serving(d["source"], "teaching")
    course_rows = course(
        base.receipt("sources", fixed["follow-ink/sources"]), "training"
    )
    prefix = base.receipt("prefix", fixed["follow-ink/prefix"])
    t = perf_counter()
    mat, sig = directions(rows, course_rows, prefix)
    draw_s = perf_counter() - t
    with job(0.78) as owner:
        assert len(owner.gpus) == 1
        before = machine.sample(owner.gpus[0])
        latent, stats = gather(prefix, mat, owner.device)
        peak = torch.cuda.max_memory_allocated()
        after = machine.sample(owner.gpus[0])
        if peak > 19 << 30:
            raise MemoryError("Allocation")
    output = save(FILE, {"teacher": latent})
    publish(
        "teacher",
        dict(
            detector=detector,
            source=d["source"],
            intact=sig,
            draw_s=draw_s,
            stats=stats,
            peak=peak,
            before=before,
            after=after,
            **output,
        ),
        clock,
        E / "detector.json",
        R / "compose.py",
        R / "teacher.py",
        M / "visual_quote.py",
        "research/stream_runtime.py",
        "research/follow_ink/project.py",
        "research/follow_ink/paper.py",
        "research/follow_ink/machine.py",
        "research/visual_quote/fit.py",
        "research/visual_dialogue/blocks.py",
        base.E / "sources.json",
        base.E / "prefix.json",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
