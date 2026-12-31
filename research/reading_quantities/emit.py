"""Inference gets only the two observed streams. Reference joins follow the seal."""

from copy import deepcopy
from functools import lru_cache
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import torch
from equisymbol import responsive_page as live
from research.answer_address import emit as prev
from research.retained_answers import study as past
from . import study as s
from .study import c

INK = "replies.zip"
LOG = "predictions.gz"
EXAMPLE = past.A / "example"


def dependencies():
    return [
        *prev.dependencies(),
        prev.s.R / "seal.py",
        prev.s.calc.R / "seal.py",
        *[s.path(k) for k in (*s.ARMS, "course", "preflight")],
        *[k for k in EXAMPLE.glob("*/*") if k.is_file()],
    ]


def held(course):
    pages = list(s.rows(course, "exercise.gz"))
    with ZipFile(s.file(course, "paper.zip")) as bank:

        def get(k):
            if k is None:
                return None
            raw = bank.read(k)
            assert c.digest(raw) == k
            return raw

        for i, item in enumerate(pages):
            for view in ("pictured", "moved", "typed"):
                source = item if view != "moved" else pages[item["donor"]]
                if view == "typed":
                    p, q = source["passage"], item["question"]
                else:
                    p, q = get(source["photo"]), get(item["prompt"])
                yield (
                    dict(
                        i=i,
                        view=view,
                        id=item["id"],
                        corpus="ape",
                        group=item["key"],
                        page=None if p is None else c.digest(p),
                        prompt=None if q is None else c.digest(q),
                    ),
                    p,
                    q,
                )


def examples():
    for k in ("en", "zh"):
        folder = EXAMPLE / k
        card = c.read(folder / "input.json")
        for view in ("typed", "eqg", "pictured"):

            def source(name, words):
                if view == "typed":
                    return words
                return (
                    folder / (name + (".png" if view == "pictured" else ".eqg"))
                ).read_bytes()

            for i, request in enumerate(card["questions"]):
                p = source("page", card["page"])
                q = source(f"q{i+1}", request)
                yield (
                    dict(
                        i=i,
                        view=view,
                        id=f"{k}-{i}",
                        corpus="report",
                        group=k,
                        page=c.digest(p),
                        prompt=c.digest(q),
                    ),
                    p,
                    q,
                )


def cases(course):
    yield from held(course)
    a, b = prev.panels()
    for r, p, q in prev.photos(a, b):
        if r["view"] == "pictured":
            yield r, p, q
    yield from examples()


def manifest(arm, ref):
    index = deepcopy(c.read(s.PARENT, s.PIN))
    old = index["parts"]["state"]
    weights = s.file(ref, arm + ".safetensors")
    assert (
        c.check(old, index["files"][old]["sha256"]).stat().st_size
        == weights.stat().st_size
    )
    del index["files"][old]
    index["parts"]["state"] = str(weights)
    index["files"][str(weights)] = dict(
        bytes=weights.stat().st_size, sha256=c.sha(weights)
    )
    index["fit"] = c.sha(s.path(arm))
    return index


def infer(readers, stream, bank):
    first = readers[s.ALL[0]]

    @lru_cache(maxsize=4)
    def opened(p):
        return first.open(p)

    @lru_cache(maxsize=3)
    def question(q):
        return first.question(q)[0]

    start = perf_counter()
    for j, (meta, p, q) in enumerate(stream):
        if j % 64 == 0:
            print(
                "stream",
                j,
                meta["corpus"],
                round(perf_counter() - start, 3),
                flush=True,
            )
        if p is None or q is None:
            yield dict(meta, error="typeface")
            continue
        try:
            page = opened(p)
            sight = page.observe(question(q))
        except ValueError as exc:
            yield dict(meta, error="camera", reason=str(exc))
            continue
        physical = first.fields(sight)
        parts = {}
        for k, r in readers.items():
            y = r.inspect(sight, physical)
            parts[k] = bank.record(y.decision, y.conditional, y.answer)
        yield dict(
            meta,
            length=page.n,
            prompt_length=len(sight.question),
            points=bank.mark(physical[0]),
            parts=parts,
        )
    opened.cache_clear()
    question.cache_clear()


@torch.inference_mode()
def main(pin, *weights):
    tick, b = s.begin("read", *dependencies())
    course = s.read("course", pin)
    pilots = []
    readers = {"retained": live.Reader.load(s.PARENT, pin=s.PIN)}
    files = {}
    for j, (arm, ref) in enumerate(zip(s.ARMS, weights, strict=True)):
        doc = s.read(arm, ref)
        assert (
            doc["verified"]
            and doc["course"] == pin
            and doc["previous"] == list(weights[:j])
        )
        pilots.append(doc["preflight"])
        for k in doc["files"]:
            s.file(doc, k)
        dest = arm + ".json"
        index = manifest(arm, doc)
        if (s.W / dest).exists():
            assert c.read(s.W / dest) == index
            files[dest] = c.sha(s.W / dest)
        else:
            files[dest] = c.save(s.W / dest, index)
        readers[arm] = live.Reader.load(s.W / dest, pin=files[dest])
    assert len(set(pilots)) == 1 and s.read("preflight", pilots[0])["course"] == pin
    expected = 3 * course["coverage"]["validation"]["retained"] + 887 + 42
    with TemporaryDirectory(dir=s.W) as tmp:
        root = Path(tmp)
        begin = perf_counter()
        with ZipFile(root / INK, "x") as pictures:
            bank = prev.Recorder(pictures)
            ledger = list(infer(readers, cases(course), bank))
        elapsed = perf_counter() - begin
        assert len(ledger) == expected
        files[LOG] = c.rows(root / LOG, ledger)
        files[INK] = c.sha(root / INK)
        assert not any((s.W / k).exists() for k in (INK, LOG))
        for k in (INK, LOG):
            os.rename(root / k, s.W / k)
    s.finish(
        "read",
        tick,
        b,
        course=pin,
        weights=list(weights),
        verified=True,
        files=files,
        views=expected,
        outputs=expected * len(s.ALL),
        seconds=elapsed,
        cuts=list(readers["retained"].cuts),
        stored=len(bank.images.stored),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
