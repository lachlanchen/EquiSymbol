"""Freeze original ink, the answer packets and the learned numerical action masses."""

from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import gc
import os
import sys

import numpy as np
import torch

from equisymbol import paragraph_reader as live
from equisymbol import number_places as g
from equisymbol import turn_reader as optical
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio

from . import study as s, panel, learning as a
from .study import c

VIEWS = ("typed", "pictured", "displaced")


def dependencies():
    return [
        *panel.dependencies(),
        s.R / "emit.py",
        s.path("panel"),
        s.path("course"),
        *[s.path(x) for x in s.ARMS],
        "equisymbol/paragraph_reader.py",
        "equisymbol/turn_reader.py",
        "equisymbol/page_flow.py",
        "equisymbol/uncertain_page.py",
        "equisymbol/visual_runs.py",
        "equisymbol/window_system.py",
        "equisymbol/visible_reply.py",
        "equisymbol/page_reflow.py",
        "radial/ilm/tokens.py",
        "radial/stream_folio.py",
        "tests/test_paragraph_reader.py",
    ]


class Sheet:
    """A lazy view of the exact glyph alphabet used by the training compiler."""

    def __init__(self, paper, alphabet):
        self.paper = paper
        self.alphabet = alphabet

    def quote(self, i, j, p):
        if not (0 <= i < j <= len(self.paper)):
            raise ArithmeticError("Invalid quotation")
        ink = Folio(
            tuple(self.alphabet.spelling.cell(v) for v in self.paper[i:j])
        ).strip_labels()
        return Piece(ink)


class Piece:
    def __init__(self, ink):
        self.evidence = self.visual = ink
        self.boxes = None


def ink(images, folio, cache):
    # Avoid serializing the same physical bitmap twice. Always read the
    # spelling from the reversible packet, including numerical responses.
    k = folio.fingerprint
    if k not in cache:
        response = Carrier.make(lexicon(), folio)
        assert not response.corrections
        data = images.add(response.payload)
        png = images.add(response.ink.framed(columns=min(32, len(folio))))
        text = None if response.unidentified else "".join(response.characters)
        cache[k] = dict(
            packet=data, png=png, text=text, marks=len(folio), fingerprint=k
        )
    return cache[k]


def record(images, cache, answer):
    operands = []
    for z in answer.operands:
        operands.append(
            dict(
                start=z.start,
                stop=z.stop,
                units=z.units,
                boxes=z.boxes,
                source=ink(images, z.source, cache),
                read=ink(images, z.proposed, cache),
            )
        )
    return dict(
        **asdict(answer.decision),
        operation=answer.operation,
        operands=operands,
        stop="complete",
        output=ink(images, answer.ink, cache),
    )


def outcomes(kind, view, points, prediction, pen, images, cache):
    records = {}
    for key in live.PASS:
        choice = live.answer(view, points, prediction, pen, key)
        records[key] = record(images, cache, choice)
    values = np.concatenate([np.asarray(w).ravel() for w in prediction.weights])
    return dict(
        view=kind,
        points=[[x.start, x.stop, x.value] for x in points],
        weights=images.add(values.astype("<f8").tobytes()),
        answers=records,
        at=prediction.at,
        quote=prediction.quote_mass,
        branches=list(map(float, prediction.branches)),
    )


def typed(calc, lesson, rows, images, cache):
    order = lesson.plan(0)
    assert sum(len(step.documents) for step in order) == 9536
    results = [None] * len(rows)
    tic = perf_counter()
    for j, step in enumerate(order):
        args, (_, amounts, targets) = lesson.packet(step)
        assert bool((targets == a.course.LABEL).all())
        weights = live.forecasts(calc.model(*args), args[2])
        for i, values, raw in zip(
            step.documents, amounts.cpu().numpy(), weights, strict=True
        ):
            row = rows[i]
            assert results[i] is None
            page = row["passage"]
            points = list(g.scan(g.spelling(page)))[: g.MAXIMUM]
            assert [x.value for x in points] == values[: len(points)].tolist()
            assert len(raw[-1][1]) == len(points)
            prediction = live.distribution(len(row["question"]), len(page), raw)
            value = outcomes(
                "typed",
                Sheet(page, lexicon().alphabet),
                points,
                prediction,
                calc.pen,
                images,
                cache,
            )
            results[i] = dict(id=row["id"], key=row["key"], i=int(i), **value)
        if j % 100 == 0:
            print("typed", j, len(order), round(perf_counter() - tic, 2), flush=True)
    assert all(x for x in results)
    return results


def pictured(calc, pictures, incoming, images, cache):
    def read(sha):
        raw = incoming.read(sha)
        assert c.digest(raw) == sha
        return raw

    results = []
    tic = perf_counter()
    for j, row in enumerate(pictures):
        for kind in VIEWS[1:]:
            page_key = row["page" if kind == "pictured" else "donor"]
            meta = dict(
                id=row["id"],
                key=row["key"],
                i=row["i"],
                page=page_key,
                question=row["question"],
            )
            if page_key is None or row["question"] is None:
                results.append(dict(**meta, view=kind, error="typeface"))
                continue
            try:
                page = optical.Page(calc.eye.system, read(page_key))
                question = live.read_question(calc.eye, read(row["question"]))
                view = page.observe(question)
            except ValueError as err:
                results.append(
                    dict(**meta, view=kind, error="camera", message=str(err))
                )
                continue
            _, points, prediction = calc.inspect(view)
            r = outcomes(kind, view, points, prediction, calc.pen, images, cache)
            results.append(dict(**meta, **r, length=page.n, prompt=len(question)))
        if j % 48 == 0:
            print(
                "printed", j, len(pictures), round(perf_counter() - tic, 2), flush=True
            )
    return results


@torch.inference_mode()
def main(arm, pin, *earlier):
    assert arm in s.ARMS and __debug__
    stage = "read-" + arm
    clock, bind = s.begin(stage, *dependencies(), gpu=True)
    board = s.energy.energy()
    torch.set_float32_matmul_precision("highest")
    data = s.read("panel", pin)
    for k in data["files"]:
        s.file(data, k)
    for k, digest in zip(s.ARMS[: s.ARMS.index(arm)], earlier, strict=True):
        before = s.read("read-" + k, digest)
        assert before["verified"] and before["panel"] == pin
        for fn in before["files"]:
            s.file(before, fn)
    fit = s.read(arm, data["fits"][arm])
    state = arm + ".safetensors"
    start = perf_counter()
    calc = live.Calculator.load(
        s.file(fit, state), pin=fit["files"][state], arm=arm, device="cuda"
    )
    assert a.original.signature(calc.model) == fit["terminal"]
    lesson = a.Lesson(s.W / "dev")
    rows = list(s.rows(data, "dev/inputs.gz"))
    pictures = list(s.rows(data, "dev/pictures.gz"))
    mkdir = s.W / stage
    assert not mkdir.exists() and len(rows) == 9536
    with TemporaryDirectory(dir=s.W) as folder:
        root = Path(folder) / "responses"
        root.mkdir()
        with ZipFile(root / "drawings.zip", "x", allowZip64=True) as z:
            images = panel.Images(z)
            cache = {}
            torch.cuda.synchronize()
            loaded = perf_counter()
            fields = typed(calc, lesson, rows, images, cache)
            torch.cuda.synchronize()
            elapsed = perf_counter()
            c.rows(root / "typed.gz", fields)
            del lesson
            gc.collect()
            torch.cuda.empty_cache()
            with ZipFile(s.file(data, "dev/media.zip")) as faces:
                ready = perf_counter()
                photos = pictured(calc, pictures, faces, images, cache)
                torch.cuda.synchronize()
                photographed = perf_counter() - ready
            c.rows(root / "photos.gz", photos)
        os.rename(root, mkdir)
    files = {str(p.relative_to(s.W)): c.sha(p) for p in mkdir.iterdir()}
    assert len(photos) == 2 * data["pictures"]["n"]
    counts = Counter(str(x.get("error", "ok")) for x in photos)
    s.finish(
        stage,
        clock,
        bind,
        board=board,
        verified=True,
        panel=pin,
        fit=data["fits"][arm],
        weights=fit["files"][state],
        earlier=list(earlier),
        files=files,
        proposed=len(fields),
        pictures=len(photos),
        printed=dict(counts),
        drawings=len(cache),
        files_in_zip=len(images.stored),
        loaded=loaded - start,
        typed_seconds=elapsed - loaded,
        pictured_seconds=photographed,
        size=sum((s.W / f).stat().st_size for f in files),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
