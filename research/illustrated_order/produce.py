"""Question-only, conditional and multiset-preserving visual predictions."""

from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np
import torch
from radial.ilm.tokens import lexicon
from equisymbol import ordered_history as ui
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import library, ink

from . import compare, fit
from .compare import d, c, v, ledger, records

CARDS = d.E / "output.json"
FOLDER = d.W / "packets"
FILES = ("outputs.jsonl.gz", "ink.zip")
SEAL = d.E / "freeze.json"


def bindings(weights, baseline):
    state = fit.verify(weights)
    cohort = c.read(compare.OUT, baseline)
    assert state["source"] == cohort["source"]
    files = {
        **state["bindings"],
        **cohort["bindings"],
        str(fit.FIT): weights,
        str(compare.OUT): baseline,
        str(fit.UPDATES): state["updates"],
        **c.pins(
            [
                d.R / "produce.py",
                d.R / "fit.py",
                "equisymbol/ordered_history.py",
                c.M / "subject.py",
                c.M / "shape_names.py",
            ]
        ),
    }
    c.verify(files)
    return files


def groups(pin, *, verify):
    fresh, modes = (compare.verify if verify else compare.inputs)(pin)
    older, old, earlier, results = compare.old_outputs()
    assert len(earlier) == 224 and len(older) == 128
    assert len(set(r["family"] for z in (fresh, older, earlier) for r in z)) == len(
        fresh
    ) + len(older) + len(earlier)
    return (
        ("fresh", fresh, modes),
        ("reused", older, old),
        ("prior", earlier, {"original": results}),
    )


class Archive:
    def __init__(self, z, *, replay=False):
        self.z = z
        self.keys = set()
        self.replay = replay

    def put(self, packet):
        if packet.corrections:
            raise ValueError("Unexpected packet repair")
        key = c.digest(packet.payload)
        name = key + ".eqg"
        if key not in self.keys:
            if self.replay:
                if self.z.read(name) != packet.payload:
                    raise ValueError("Lost output")
            else:
                info = ZipInfo(name)
                info.compress_type = ZIP_DEFLATED
                self.z.writestr(info, packet.payload)
            self.keys.add(key)
        return key

    def finish(self):
        names = self.z.namelist()
        if len(names) != len(self.keys) or {k + ".eqg" for k in self.keys} != set(
            names
        ):
            raise ValueError("Unexpected packet inventory")
        return len(self.keys)


def answer(archive, original, addresses, packet, stop):
    received = Carrier.receive(lexicon(), packet.payload)
    assert received.ink.cells == packet.ink.cells and not received.corrections
    assert tuple(map(original.receive, received.ink.cells)) == addresses
    return dict(
        packet=archive.put(packet),
        actions=addresses,
        stop=stop,
        marks=[g.digest for g in received.ink.cells],
        anonymous=len(received.unidentified),
    )


def reissue(table, sheet, answer0, reverse, archive):
    slots = tuple(i for i in answer0["actions"] if i)
    assert [table.rows[i - 1].ink.digest for i in slots] == answer0["marks"]
    packet, seen = sheet.emit(table, reverse, slots)
    if sorted(seen) != sorted(slots):
        raise ArithmeticError("Changed reply inventory")
    return answer(archive, table, seen, packet, answer0["stop"])


def conditional(reader, book, decision, old, options, archive):
    record = old["title"]["record"]
    earlier = SimpleNamespace(complete=record["valid"], text=record["text"])
    actual, state = library.read_page(book, earlier)
    assert state == old["status"]
    result = {}
    for name, table in {"actual": actual, **options}.items():
        baseline = old["views"][name]
        if table is None:
            assert baseline is None and name == "actual"
            result[name] = None
            continue
        image, _, sheet = reader.order(table, hide=name == "blind")
        rgb = ink.visual_hash(image)
        assert baseline["input"]["rgb"] == rgb
        original = baseline["answer"]
        packet, seen = sheet.emit(table, decision.reverse)
        result[name] = dict(
            rgb=rgb,
            sheet=asdict(sheet),
            selected=answer(archive, table, seen, packet, "stop"),
            permuted=reissue(table, sheet, original, decision.reverse, archive),
        )
    return result


def request(reader, book, q, original, old, views, archive):
    photo = ledger.picture(q)
    read = reader.ask(book, photo, explicit=True)
    inputs = read.record()
    picked = None
    if read.table is not None:
        picked = dict(
            sheet=asdict(read.order),
            answer=answer(archive, read.table, read.locations, read.response, "stop"),
        )
    focus = read.question.point
    head = archive.put(Carrier.make(lexicon(), focus.stream)) if focus.crop else None
    assert original["question"] == q["question"]
    mixed = None
    if old is not None:
        assert old["question"] == q["question"]
        mixed = conditional(reader, book, read.question, old, views, archive)
    return dict(
        question=q["question"],
        heading=head,
        explicit=inputs,
        actual=picked,
        delegate=read.question.task == "other",
        conditional=mixed,
    )


def capture(weight, baseline):
    tick = c.start()
    if FOLDER.exists() or CARDS.exists() or SEAL.exists():
        raise FileExistsError(CARDS)
    files = bindings(weight, baseline)
    panels = groups(baseline, verify=False)
    torch.set_num_threads(1)
    t0 = perf_counter()
    reader = ui.Reader.load(weight)
    seconds = perf_counter() - t0
    outputs = []
    aggregate = {}
    with TemporaryDirectory(dir=d.W) as root, v.library() as book:
        location = Path(root) / "data"
        location.mkdir()
        with ZipFile(location / FILES[1], "x") as z:
            archive = Archive(z)
            for key, rows, arms in panels:
                begin = perf_counter()
                costs = []
                for j, row in enumerate(rows):
                    if key == "prior":
                        views = {}
                        old = [None] * 4
                    else:
                        views = records.supplied(book, row)
                        old = arms["remove"][j]["turns"]
                    current = arms["original"][j]["turns"]
                    values = [
                        request(reader, book, q, ref, previous, views, archive)
                        for q, ref, previous in zip(
                            row["questions"], current, old, strict=True
                        )
                    ]
                    costs.extend(x["explicit"]["seconds"] for x in values)
                    outputs.append(
                        dict(group=key, source=records.identity(row), turns=values)
                    )
                    if (j + 1) % 16 == 0 or j == 0:
                        print(
                            key,
                            j + 1,
                            len(archive.keys),
                            round(perf_counter() - begin, 2),
                            flush=True,
                        )
                aggregate[key] = dict(
                    rows=len(rows),
                    questions=len(costs),
                    auto_delegated=sum(
                        t["delegate"]
                        for r in outputs
                        if r["group"] == key
                        for t in r["turns"]
                    ),
                    elapsed=perf_counter() - begin,
                    latency={
                        name: dict(
                            median=float(np.median([v[name] for v in costs])),
                            p95=float(np.quantile([v[name] for v in costs], 0.95)),
                            total=float(sum(v[name] for v in costs)),
                        )
                        for name in costs[0]
                    },
                )
            n = archive.finish()
        c.rows(location / FILES[0], outputs)
        hashes = c.pins([location / f for f in FILES])
        c.verify(files)
        location.rename(FOLDER)
    record = dict(
        weights=weight,
        controls=baseline,
        bindings=files,
        panels=aggregate,
        packets=n,
        files={Path(p).name: v for p, v in hashes.items()},
        reader=reader.details,
        restore_s=seconds,
        cost=c.cost(tick),
    )
    print(
        "closed", c.save(CARDS, record), aggregate, seconds, record["cost"], flush=True
    )


if __name__ == "__main__":
    capture(*sys.argv[1:])
