"""Inference gets only the two observed streams. Reference joins follow the seal."""

from copy import deepcopy
from research.variable_questions.emit import evidence
from research.reading_quantities import emit as old, study as cu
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
        *(cu.path(k) for k in ("check", "result", "freeze", "read")),
        prev.s.R / "seal.py",
        prev.s.calc.R / "seal.py",
        *[s.path(k) for k in (*s.ARMS, "course", "preflight")],
        *[k for k in EXAMPLE.glob("*/*") if k.is_file()],
    ]


def rotation(panel):
    start = 0
    for k in s.GROUPS:
        count = panel["coverage"]["test"]["selected"][k]
        assert count >= 2
        for j in range(count):
            yield start + 2 * ((j + 1) % count)
        start += 2 * count
    assert start == panel["details"]["rows"]


def pairs(panel):
    rows = list(s.rows(panel, "inputs.gz"))
    with ZipFile(s.file(panel, "pages.zip")) as z:

        def read(k):
            if k is None:
                return None
            v = z.read(k)
            assert c.digest(v) == k
            return v

        for i, addr in enumerate(rotation(panel)):
            donor = rows[addr]
            a, b = rows[i * 2 : i * 2 + 2]
            assert (
                a["page"] == b["page"]
                and a["passage"] == b["passage"]
                and a["group"] == b["group"]
            )
            assert donor["group"] != a["group"] and donor["passage"] != a["passage"]
            assert (a["mate"], b["mate"]) == (b["i"], a["i"])
            for r in (a, b):
                for view in ("typed", "pictured", "moved"):
                    original = donor if view == "moved" else r
                    p = (
                        original["passage"]
                        if view == "typed"
                        else read(original["page"])
                    )
                    q = r["question"] if view == "typed" else read(r["prompt"])
                    yield (
                        dict(
                            i=r["i"],
                            id=r["id"],
                            corpus="switch",
                            group=r["group"],
                            mate=r["mate"],
                            from_page=original["id"],
                            view=view,
                            page=c.digest(p) if p else None,
                            prompt=c.digest(q) if q else None,
                        ),
                        p,
                        q,
                    )


def retention():
    a, b = prev.panels()
    for row, p, q in prev.photos(a, b):
        if row["view"] == "pictured":
            yield row, p, q
    yield from old.examples()


def cases(panel):
    yield from pairs(panel)
    yield from retention()


def replay(new, bank):
    # Reuse the original single camera implementation. Its first reader
    # must be named "retained", even when scoring a single model.
    for v in old.infer({"retained": new}, retention(), bank):
        if "parts" in v:
            v["parts"] = {"cloze": v["parts"]["retained"]}
        yield v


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


@torch.inference_mode()
def main(pin, *weights):
    tick, b = s.begin("read", *dependencies())
    course = s.read("course", pin)
    pilots = []
    readers = {"retained": live.Reader.load(s.PARENT, pin=s.PIN)}
    past_read = evidence(s.CHECK)
    for arm in s.PILOTS[1:]:
        key = arm + ".json"
        readers[arm] = live.Reader.load(
            cu.file(past_read, key), pin=past_read["files"][key]
        )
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
    assert set(readers) == set(s.ALL) and len({r.cuts for r in readers.values()}) == 1
    expected = 3 * course["details"]["rows"] + 887 + 42
    with TemporaryDirectory(dir=s.W) as tmp:
        root = Path(tmp)
        begin = perf_counter()
        with ZipFile(root / INK, "x") as pictures:
            bank = prev.Recorder(pictures)
            ledger = list(old.infer(readers, pairs(course), bank))
            ledger.extend(replay(readers["cloze"], bank))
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
        outputs=(expected - 929) * len(s.ALL) + 929,
        previous=s.CHECK,
        seconds=elapsed,
        cuts=list(readers["retained"].cuts),
        stored=len(bank.images.stored),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
