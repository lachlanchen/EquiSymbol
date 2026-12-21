"""Write the original packets for every question and the separate timing panel."""

from __future__ import annotations
from collections import Counter
import sys
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import torch
from research.visual_calibration import emit as previous
from research.stream_exam_kit import load_rows, save_rows
from . import scale as a
from .scale import c, f, u, train, emit as base

PUBLIC = a.ROOT / "emit.json"
PARTS = {"timed": 512, "all": 25078}
FOLDER = a.HOME / "records"


def binding(pin):
    rules = a.release(pin)
    return dict(
        scale=pin,
        inputs=rules["bindings"],
        sample=f.release(a.PROFILE)["sample"],
        code=c.ENGINE(a.HERE / "emit.py", f.HERE / "emit.py", f.HERE / "profile.py"),
    )


def incoming(part, bind, src):
    book = bind["inputs"]["old"]
    if part == "timed":
        roster = list(load_rows(f.PANEL, bind["sample"]))
        return previous.source(roster, book, src)
    if part != "all":
        raise ValueError(part)
    return base.entries(book, src, False)


def paths(folder, part):
    return folder / (part + ".gz"), folder / (part + ".zip")


@torch.inference_mode()
def single(eye, raw, question):
    attention = eye.net.attention
    attention.latest = None
    try:
        view, group = eye.observe(question, raw)
    except (ArithmeticError, ValueError) as exc:
        return dict(failure="camera/" + type(exc).__name__, detected=None), None
    n = len(view.field)
    if view.head is None:
        return dict(failure="width", detected=n), None
    decision = u.decide(view, attention, group, eye.limits)
    answer = decision.verdict.proposal
    name = answer.spelling()
    pixels = dict(
        original=base.serialize(answer.evidence), working=base.serialize(answer.visual)
    )
    return dict(
        failure=None,
        detected=n,
        left=answer.left,
        right=answer.right,
        boxes=answer.boxes,
        spelling=name.text,
        holes=list(name.holes),
        confidence=answer.probability,
        scores=decision.scores,
        group=group,
        choices=decision.choices,
    ), pixels


def timed(eye, raw, q):
    torch.cuda.synchronize()
    t = perf_counter()
    row, out = single(eye, raw, q)
    torch.cuda.synchronize()
    row["elapsed"] = perf_counter() - t
    return row, out


def run(d, part, model, items):
    rows, archive = paths(d, part)
    seen = set()
    counts = Counter()
    total = 0.0
    with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=2) as z:

        def generate():
            nonlocal total
            for n, (info, raw, prompt) in enumerate(items, 1):
                row, out = timed(model, raw, prompt)
                base.packet("reader", z, seen, raw, row, out)
                total += row["elapsed"]
                counts["total"] += 1
                counts[info["language"]] += 1
                if row["failure"]:
                    counts["failures"] += 1
                if n % (64 if part == "timed" else 1024) == 0:
                    print(part, n, round(total, 3), flush=True)
                yield info | row

        pin = save_rows(rows, generate())
    assert counts["total"] == PARTS[part] == sum(1 for r in load_rows(rows, pin))
    if part == "timed":
        assert counts["en"] == counts["zh"] == 256
    return dict(
        answers=pin,
        archive=f.sha(archive),
        members=len(seen),
        counts=dict(counts),
        elapsed=total,
    )


def main(pin):
    u.strict.prepare()
    t = perf_counter()
    cg = c.bounds(20, True)
    if PUBLIC.exists() or FOLDER.exists():
        raise FileExistsError(FOLDER)
    b = binding(pin)
    limits = c.admit(a.PUBLIC, pin)["limits"]
    src = f.source()
    with TemporaryDirectory(dir=a.HOME) as scratch, a.job(0.94) as owner:
        d = Path(scratch) / "packets"
        d.mkdir()
        previous.profile.setup()
        before = a.energy(owner.gpus)
        phase = perf_counter()
        eye, _ = a.open_eye(b["inputs"], owner.device, True, limits)
        torch.cuda.synchronize()
        restore = perf_counter() - phase
        row = next(c.project.rows("train", c.read(c.sources.OUT)))
        raw = c.encode(
            c.sources.printing.Print(row["language"]).print(row["passage"])[0], "clean"
        )
        check, _ = timed(eye, raw, row["question"])
        assert check["failure"] is None
        records = {p: run(d, p, eye, incoming(p, b, src)) for p in PARTS}
        cost = train.usage(cg, t, owner, before)
        assert b == binding(pin)
        d.rename(FOLDER)
    c.write(
        PUBLIC,
        dict(
            bindings=b,
            warmup=check["elapsed"],
            records=records,
            cost=cost,
            restore=restore,
        ),
    )
    print(f.sha(PUBLIC), records, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
