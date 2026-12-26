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
from equisymbol.visual_dialogue import ordered_axes as axes
from research.page_rhythm import select, study as previous
from . import study as s

TURNS = "turns.jsonl.gz"


def model(meta):
    fit = s.read("fit", meta["fit"])
    return axes.Model.load(s.MODEL, fit["state"])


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


def layout_plan(page, detector, ridge, bank, name, variants):
    t = perf_counter()
    chosen, inv, decision = detector.read(page)
    elapsed = perf_counter() - t
    t = perf_counter()
    comparison, undo, prior = ridge.read(page)
    ridge_s = perf_counter() - t
    raw = name + "/raw"
    variants[raw] = variant(page, bank)
    _, where = layout.analyse(page)
    moved, _, style = layout.change(page, where)
    force = raw
    if ink.visual_hash(moved) != ink.visual_hash(page):
        force = name + "/forced"
        variants[force] = variant(moved, bank)
    auto = force if decision["positive"] else raw
    early = force if prior["positive"] else raw
    for k, im, back in ((auto, chosen, inv), (early, comparison, undo)):
        assert variants[k]["planes"][0]["rgb"] == ink.visual_hash(im)
        assert (back.recover(im) if back else im).tobytes() == page.tobytes()
    flipped = page.transpose(Image.Transpose.TRANSPOSE)
    swapped, _ = axes.features(flipped)
    g, d = detector.predict(swapped)
    assert g == decision["paper"] and d == -decision["direction"]
    assert not (min(g, d) > 0 and decision["positive"])
    old, _ = layout.analyse(flipped)
    return dict(
        paths=dict(raw=raw, forced=force, automatic=auto, ridge=early),
        decision=decision,
        force=style,
        rotated=min(g, d),
        prior=prior,
        previous_rotation=ridge.score(old),
        seconds=elapsed,
        ridge_s=ridge_s,
        source_area=page.width * page.height,
        force_area=moved.width * moved.height,
    )


def construct(plan, detector, bank):
    ridge = layout.Model.load(previous.MODEL, previous.read("fit", s.EARLY)["layout"])
    for i, r in enumerate(plan):
        for reverse in (0, 1):
            text = select.content(r, reverse)
            versions = {"text": bank.turn([text], [])}
            views = {
                name: layout_plan(
                    select.image(text, name), detector, ridge, bank, name, versions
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
        logical=len(turns) * 13,
        cases=sum(map(len, seq)),
        positions=sum(q.n for batch in seq for q in batch),
        reads=len(poses),
        ridge_s=sum(d["ridge_s"] for d in poses),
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
