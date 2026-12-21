"""Two disjoint sets of single requests. Re-read and re-generate each answer."""

from __future__ import annotations

from collections import Counter
from time import perf_counter
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import sys

from equisymbol import visual_quotation as qv
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.stream_exam_kit import save_rows, load_rows
import torch

from . import probability as p, profile, fit as f
from .fit import c, train, emit as e

NAMES = ("reader", "general")


def bind(pin, prof, check):
    rec = f.release(pin)
    obj = c.admit(f.OUT / "probability.json", check)
    stream = p.validate(obj, pin, prof)
    return dict(
        fit=pin,
        profile=prof,
        qualification=check,
        sample=rec["sample"],
        stream=stream,
        old=e.bindings(f.PRIOR, f.SCALE),
        files=p.files() | c.ENGINE(f.HERE / "emit.py"),
    )


def source(rows, bound, src):
    which = {r["id"] for r in rows}
    assert len(rows) == len(which) == 512
    requests = {}
    for kind, lang, view, passage, raw, questions in e.documents(bound, src, which):
        key = e.pictures.rawsha(raw)
        for r in questions:
            ident = e.identity(kind, lang, view, passage, key, r)
            assert r["id"] not in requests and ident["view"] == "clean"
            requests[r["id"]] = (ident, raw, r["question"])
    for row in rows:
        ident, raw, prompt = requests.pop(row["id"])
        assert ident["language"] == row["language"] and ident["passage"] == row["page"]
        yield ident, raw, prompt
    assert not requests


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
    decision = qv.decide(view, attention, group, eye.rule.cuts)
    answer = decision.verdict.proposal
    name = answer.spelling()
    # Keep the original and the proposed pixels even if the service would
    # decline the question. The decision and both encodings are timed.
    pixels = dict(
        original=e.serialize(answer.evidence), working=e.serialize(answer.visual)
    )
    return dict(
        failure=None,
        detected=n,
        left=answer.left,
        right=answer.right,
        boxes=answer.boxes,
        spelling=name.text,
        holes=list(name.holes),
        scores=decision.scores,
        group=group,
        choices=decision.choices,
    ), pixels


def timed(name, model, raw, question, language):
    if name == "general":
        return e.timed("general", model, raw, question, language, {})
    torch.cuda.synchronize()
    start = perf_counter()
    row, out = single(model, raw, question)
    torch.cuda.synchronize()
    row["elapsed"] = perf_counter() - start
    return row, out


def ledger(name):
    return f.WORK / name / "ledger.gz"


def archive(name):
    return f.WORK / name / "pictures.zip"


def receipt(name):
    return f.OUT / (name + ".json")


def generate(name, model, calls):
    total = 0.0
    seen = set()
    counts = Counter()
    folder = f.WORK / name
    if folder.exists():
        raise FileExistsError(folder)
    with TemporaryDirectory(dir=f.WORK) as home:
        d = Path(home) / "records"
        d.mkdir()
        with ZipFile(
            d / archive(name).name, "x", compression=ZIP_DEFLATED, compresslevel=2
        ) as z:

            def run():
                nonlocal total
                for info, raw, prompt in calls:
                    row, answer = timed(name, model, raw, prompt, info["language"])
                    e.packet(name, z, seen, raw, row, answer)
                    total += row["elapsed"]
                    counts[info["language"]] += 1
                    if row["failure"]:
                        counts["failures"] += 1
                    if sum(counts[k] for k in ("en", "zh")) % 32 == 0:
                        print(name, counts, round(total, 4), flush=True)
                    yield info | row

            pin = save_rows(d / ledger(name).name, run())
        assert (
            counts["zh"] == counts["en"] == 256
            and len(list(load_rows(d / ledger(name).name, pin))) == 512
        )
        key = f.sha(d / archive(name).name)
        d.rename(folder)
    return dict(
        answers=pin, archive=key, members=len(seen), counts=dict(counts), elapsed=total
    )


def main(name, pin, prof, check):
    t = perf_counter()
    cg = c.bounds(20, True)
    if name not in NAMES or receipt(name).exists() or (f.WORK / name).exists():
        raise ValueError("New timing required")
    binding = bind(pin, prof, check)
    book = train.release(f.SCALE)
    original = f.source()
    roster = list(load_rows(f.PANEL, binding["sample"]))
    calls = list(source(roster, binding["old"], original))
    with job(0.94) as owner:
        opened = energy(owner.gpus)
        profile.setup()
        phase = perf_counter()
        net, meta = e.install(name, f.SCALE, book, owner.device)
        model = p.reader(net, pin, binding["stream"]) if name == "reader" else net
        torch.cuda.synchronize()
        restore = perf_counter() - phase
        row = next(c.project.rows("train", c.read(c.sources.OUT)))
        raw = c.encode(
            c.sources.printing.Print(row["language"]).print(row["passage"])[0], "clean"
        )
        pre, _ = timed(name, model, raw, row["question"], row["language"])
        assert pre["failure"] is None
        result = generate(name, model, calls)
        cost = train.usage(cg, t, owner, opened)
    assert binding == bind(pin, prof, check)
    c.write(
        receipt(name),
        dict(
            name=name,
            bindings=binding,
            warmup=pre["elapsed"],
            restore=restore,
            meta=meta,
            cost=cost,
            **result,
        ),
    )
    print(name, f.sha(receipt(name)), result)


if __name__ == "__main__":
    main(*sys.argv[1:])
