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
from research.unbound_ink import scale as a, seal as historical
from research.unbound_ink.scale import c, f, train, emit as base
from equisymbol import matched_quotation as u
from . import train as fits
from . import source as s
from equisymbol import read_matched as cli

PUBLIC = s.OUT / "emit.json"
PARTS = {"timed": 512, "all": 25078}
FOLDER = s.HOME / "records"


def binding(pin):
    trained = fits.release(pin)
    rules = a.release(fits.SCALE)
    assert trained["bindings"]["old"] == rules["bindings"]
    previous = c.admit(a.ROOT / "recount.json", s.RECOUNT)
    seal = c.admit(a.ROOT / "grade.json", previous["grade"])["seal"]
    historical.release(seal)
    return dict(
        fit=pin,
        previous=fits.SCALE,
        historical=seal,
        inputs=rules["bindings"],
        sample=f.release(a.PROFILE)["sample"],
        code=c.ENGINE(
            s.HERE / "emit.py",
            s.HERE / "train.py",
            "equisymbol/matched_quotation.py",
            "equisymbol/read_matched.py",
            "tests/test_parallel_vacancy_cli.py",
            "research/unbound_ink/seal.py",
            f.HERE / "emit.py",
            f.HERE / "profile.py",
        ),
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
    trained = c.admit(s.OUT / "fit.json", pin)
    src = f.source()
    with TemporaryDirectory(dir=s.HOME) as scratch, a.job(0.94) as owner:
        d = Path(scratch) / "packets"
        d.mkdir()
        previous.profile.setup()
        before = a.energy(owner.gpus)
        phase = perf_counter()
        eye = cli.load(pin, device=owner.device, capture=True)
        torch.cuda.synchronize()
        restore = perf_counter() - phase
        row = next(c.project.rows("train", c.read(c.sources.OUT)))
        raw = c.encode(
            c.sources.printing.Print(row["language"]).print(row["passage"])[0], "clean"
        )
        check, _ = timed(eye, raw, row["question"])
        assert check["failure"] is None
        inventory = eye.size()
        records = {"timed": run(d, "timed", eye, incoming("timed", b, src))}
        prep = perf_counter()
        heads = u.restore_heads(trained, fits.WEIGHTS, owner.device, True)
        other = u.copy(eye)
        other.net = u.copy(eye.net)
        att = eye.net.attention
        other.net.attention = u.MatchedExecution(
            att.net, att.lexicon, heads, capture=True
        )
        other.net.aux_bytes += other.net.attention.bytes - att.bytes
        torch.cuda.synchronize()
        ready = perf_counter() - prep
        records["all"] = run(d, "all", other, incoming("all", b, src))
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
            extra_prepare_s=ready,
            deployed=inventory,
        ),
    )
    print(f.sha(PUBLIC), records, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
