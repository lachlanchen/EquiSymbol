"""Five answers per observation. This program has no access to the answer key."""

from collections import Counter
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
import os
import sys

import torch
from radial.ilm.tokens import lexicon
from equisymbol import quote_fit as fit, quote_lessons as lessons, long_quotes
from equisymbol.visible_reply import Carrier
from . import study as s
from .study import c

FILES = ("predictions.gz", "replies.zip")


class Ink:
    """Store the public bytes on each side of the quotation, with lossless reuse."""

    def __init__(self, disk):
        self.seen = set()
        self.joint = lexicon()
        self.zip = disk

    def add(self, out):
        data = out.payload
        key = c.digest(data)
        if key not in self.seen:
            self.zip.writestr(key + ".eqg", data)
            self.seen.add(key)
        return key

    def picture(self, marks):
        return self.add(Carrier.make(self.joint, marks))


def quote(ink, answer):
    return dict(
        action="quote",
        start=answer.start,
        stop=answer.stop,
        probability=answer.probability,
        source=ink.add(answer.source),
        answer=ink.add(answer.answer),
        boxes=answer.boxes,
    )


def initial(ink, reply):
    a = reply.answer
    if a is None:
        return dict(action="declined", probability=reply.decision.empty)
    r = dict(
        action=a.operation,
        answer=ink.add(a.packet()),
        probability=reply.decision.probability,
    )
    if a.operation == "quote":
        (part,) = a.operands
        r.update(
            start=part.start,
            stop=part.stop,
            source=ink.picture(part.source),
            boxes=part.boxes,
        )
    else:
        r["operands"] = [
            dict(
                start=v.start, stop=v.stop, source=ink.picture(v.source), boxes=v.boxes
            )
            for v in a.operands
        ]
    return r


def observe(view, lens, readers, ink):
    places, args = lens.fields(view)
    pos, n = lessons.locations(view, args[0], "cuda")
    arms = {"original": initial(ink, lens.inspect(view, (places, args)))}
    for k, model in readers.items():
        scores = model(args[0], pos, n)
        arms[k] = quote(ink, fit.choose(view, scores, limited=(k == "initial")))
        if k == "small":
            arms["limited"] = quote(ink, fit.choose(view, scores, True))
    assert tuple(arms) == s.ARMS
    for k, a in arms.items():
        if a["action"] != "quote":
            continue
        i, j = a["start"], a["stop"]
        assert a["boxes"] == view.original.region(i, j)
        if k in ("initial", "limited", "original"):
            assert j - i <= long_quotes.INTERVAL
    return arms


def inputs(case, files, key):
    if key == "typed":
        return case["page"], case["question"]
    assert key == "pictured"
    values = []
    for k in ("page", "question"):
        name = case["png"][k]
        if not name:
            return None
        blob = files.read(name + ".png")
        assert c.digest(blob) == name
        values.append(blob)
    return tuple(values)


def answer_all(held, files, lens, readers, ink, elapsed):
    start = perf_counter()
    for key in s.VIEWS:
        pages = lru_cache(4)(lens.open)

        @lru_cache(384)
        def question(raw):
            return lens.question(raw)[0]

        counts = Counter()
        tick = perf_counter()
        for idx, case in enumerate(held):
            if idx % 100 == 0:
                print(key, idx, round(perf_counter() - start, 3), flush=True)
            pos = dict(view=key, i=idx, id=case["id"])
            source = inputs(case, files, key)
            if source is None:
                counts["unprinted"] += 1
                yield dict(**pos, status="unprinted")
                continue
            page, q = source
            part = "question"
            try:
                prompt = question(q)
                part = "page"
                p = pages(page)
                part = "field"
                view = p.observe(prompt)
            except ValueError as exc:
                counts[part] += 1
                yield dict(**pos, status=part, failure=c.digest(str(exc)))
                continue
            labels = view.original.stream(0, len(view.original), proposed=True)
            arms = observe(view, lens, readers, ink)
            assert view.photographed == (key == "pictured")
            counts["ok"] += 1
            yield dict(
                **pos,
                status="ok",
                prompt=ink.picture(prompt),
                page=ink.picture(labels),
                length=len(labels),
                arms=arms,
            )
        elapsed[key] = dict(
            seconds=perf_counter() - tick,
            counts=dict(counts),
            page_cache=pages.cache_info()._asdict(),
            question_cache=question.cache_info()._asdict(),
        )
        pages.cache_clear()
        question.cache_clear()


@torch.inference_mode()
def main(small, full):
    tick, b = s.begin(
        "read",
        s.R / "emit.py",
        *s.code(),
        *[s.path(p) for p in ("selection", "course", "preflight", "small", "full")],
        gpu=True,
    )
    bindings = {
        p: b[str(s.path(p))]
        for p in ("selection", "course", "preflight", "small", "full")
    }
    assert (small, full) == (bindings["small"], bindings["full"])
    training = {k: s.read(k, v) for k, v in bindings.items()}
    for k in s.MODES:
        assert (
            training[k]["bindings"][str(s.path("preflight"))] == bindings["preflight"]
        )
        for name in training[k]["files"]:
            s.file(training[k], name)
    assert training["preflight"]["course"] == bindings["course"]
    assert (
        training["course"]["bindings"][str(s.path("selection"))]
        == bindings["selection"]
    )
    a = training["small"]["fit"]
    z = training["full"]["fit"]
    assert all(
        a[k] == z[k] for k in ("order", "seed", "steps", "passes", "examples", "parent")
    )
    selection = training["selection"]
    inputs_file = s.file(selection, "inputs.zip")
    held = list(s.rows(selection, "inputs.gz"))
    assert (
        len(held) == 3809
        and c.digest("".join(x["id"] for x in held)) == selection["source_order"]
    )
    assert all(
        r["i"] == i and set(r) == {"i", "id", "page", "question", "png"}
        for i, r in enumerate(held)
    )
    board = s.energy.energy()
    lens = lessons.live.Reader.load(
        lessons.SOURCE, pin=lessons.SOURCE_SHA, device="cuda"
    )
    readers = {"initial": long_quotes.Reader(lens, "initial").merge().to("cuda")}
    for k in s.MODES:
        readers[k] = fit.restore(lens, s.W / k, training[k]["release"], "cuda")
    files = {}
    elapsed = {}
    with TemporaryDirectory(dir=s.W) as tmp:
        root = Path(tmp)
        with ZipFile(inputs_file) as images, ZipFile(
            root / FILES[1], "x", compression=ZIP_DEFLATED, compresslevel=1
        ) as disk:
            ink = Ink(disk)
            files[FILES[0]] = c.rows(
                root / FILES[0], answer_all(held, images, lens, readers, ink, elapsed)
            )
        files[FILES[1]] = c.sha(root / FILES[1])
        for k in FILES:
            os.link(root / k, s.W / k)
    s.finish(
        "read",
        tick,
        b,
        board=board,
        selection=bindings["selection"],
        records=2 * len(held),
        packets=len(ink.seen),
        timing=elapsed,
        files=files,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
