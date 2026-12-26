"""Decide every view before seeing the answers of the language model."""

from collections import Counter
from functools import lru_cache
from tempfile import TemporaryDirectory
from time import perf_counter
from pathlib import Path
import os
import sys

from PIL import Image
from research.visual_dialogue import common as c, prepare, responses
from research.question_contrast.project import processor
from research.reading_field import fetch
from equisymbol.visual_dialogue import page_rhythm as layout, ink, prompt
from . import select, study as s

TURNS = "turns.jsonl.gz"


def model(meta):
    fit = s.read("fit", meta["fit"])
    return layout.Model.load(s.MODEL, fit["layout"])


def batches(turns):
    grouped = []
    pending = []
    calls = []
    for i, r in enumerate(turns):
        assert i == r["row"]
        for v in sorted(r["variants"]):
            size = len(r["variants"][v]["ids"])
            if not 0 < size <= prompt.MAX_PREFIX:
                raise ValueError("Cannot truncate printed material")
            calls.append(responses.Call(i, v, s.CAP, size))
    for q in sorted(calls, key=lambda r: r.n):
        if len(pending) == 8 or (len(pending) + 1) * q.n > 4096:
            grouped.append(tuple(pending))
            pending = []
        pending.append(q)
    if pending:
        grouped.append(tuple(pending))
    return grouped


def variant(plate, bank):
    return bank.turn([None, prompt.SINGLE], [bank.plane(plate, 1536)])


def layout_plan(page, detector, bank, name, variants):
    t = perf_counter()
    chosen, inv, decision = detector.read(page)
    elapsed = perf_counter() - t
    raw = name + "/raw"
    variants[raw] = variant(page, bank)
    w, where = layout.analyse(page)
    moved, _, style = layout.change(page, where)
    assert detector.score(w) == decision["margin"]
    force = raw
    if ink.visual_hash(moved) != ink.visual_hash(page):
        force = name + "/forced"
        variants[force] = variant(moved, bank)
    auto = force if decision["positive"] else raw
    assert variants[auto]["planes"][0]["rgb"] == ink.visual_hash(chosen)
    if inv is not None:
        assert inv.recover(chosen).tobytes() == page.tobytes()
    swapped, _ = layout.analyse(page.transpose(Image.Transpose.TRANSPOSE))
    return dict(
        paths=dict(raw=raw, forced=force, automatic=auto),
        decision=decision,
        force=style,
        rotated=detector.score(swapped),
        seconds=elapsed,
        source_area=page.width * page.height,
        force_area=moved.width * moved.height,
    )


def construct(plan, detector, bank):
    for i, r in enumerate(plan):
        for reverse in (0, 1):
            text = select.content(r, reverse)
            versions = {"text": bank.turn([text], [])}
            views = {
                name: layout_plan(
                    select.image(text, name), detector, bank, name, versions
                )
                for name in s.FACES
            }
            yield dict(
                id=c.digest(r["id"] + f"/{reverse}"),
                source=r["id"],
                subject=r["subject"],
                ordinal=r["ordinal"],
                task="cmmlu",
                row=2 * i + reverse,
                reverse=reverse,
                variants=versions,
                views=views,
            )


def main(pin):
    t = s.begin("data")
    table = s.read("selection", pin)
    assert table["available"]
    model_ = model(table)
    bound = table["bindings"] | s.bind(
        s.path("selection"),
        s.R / "project.py",
        *prepare.CODE,
        fetch.PATH,
        "research/reading_field/fetch.py",
        "research/question_contrast/project.py",
        c.R / "responses.py",
    )
    with TemporaryDirectory(dir=s.W) as tmp:
        to = Path(tmp) / "inputs"
        to.mkdir()
        with (to / "surfaces").open("xb") as fp:
            bank = prepare.Store(processor(), fp)
            turns = list(construct(c.consume(s.PLANS, table["plans"]), model_, bank))
        assert len(turns) == len({r["id"] for r in turns}) == 2 * table["n"]
        seq = batches(turns)
        files = {TURNS: c.rows(to / TURNS, turns), "surfaces": c.sha(to / "surfaces")}
        c.verify(bound)
        to.rename(s.STORE)
    poses = [d for r in turns for d in r["views"].values()]
    s.publish(
        "data",
        t,
        bound,
        selection=pin,
        files=files,
        groups=len(seq),
        schedule=responses.order(seq),
        questions=table["n"],
        logical=len(turns) * 10,
        cases=sum(map(len, seq)),
        positions=sum(q.n for batch in seq for q in batch),
        reads=len(poses),
        detector_s=sum(d["seconds"] for d in poses),
        lengths=Counter(len(b) for b in seq),
        images=len(bank.catalog),
        surface_bytes=(s.STORE / "surfaces").stat().st_size,
    )


class Cache(prepare.Planes):
    def __init__(self, record):
        self.turns = list(c.consume(s.STORE / TURNS, record["files"][TURNS]))
        self.path = c.check(s.STORE / "surfaces", record["files"]["surfaces"])
        self.seq = batches(self.turns)
        assert (
            responses.order(self.seq) == record["schedule"]
            and sum(map(len, self.seq)) == record["cases"]
        )
        self.fd = os.open(self.path, os.O_RDONLY)
        self._load = lru_cache(maxsize=12)(self._uncached)


if __name__ == "__main__":
    main(*sys.argv[1:])
