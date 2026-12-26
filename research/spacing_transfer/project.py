"""Visit only unlabelled images. Keep the two original plate orders identical."""

from functools import lru_cache
import os
import sys
from tempfile import TemporaryDirectory

from equisymbol.visual_dialogue import page_phase as layer, ink
from research.visual_dialogue import common as c, prepare, responses
from research.question_contrast.project import processor
from research.twin_print import draw, pairs, project as twin
from research.page_phase import study as phase
from . import study as s

TURNS = "requests.jsonl.gz"


def source_rows(meta):
    check = s.base.read("pairs", meta["pairs"])
    items = c.consume(pairs.RESERVED, check["files"][pairs.RESERVED.name])
    for i, article in enumerate(items):
        assert i == article["ordinal"]
        for j, q in enumerate(article["examples"]):
            assert "answer" not in q and "labels" not in q
            for face in draw.LAYOUTS:
                yield (
                    i,
                    j,
                    face,
                    article["id"],
                    draw.page(article["passage"], q["question"], face),
                )


def moved(page):
    image, route = layer.project(page, "flow")
    assert route.recover(image).tobytes() == page.tobytes()
    if image.width * image.height > 2560 * 1024:
        raise ValueError(f"Flow exceeds the patch limit {image.size}")
    return image, route


def construct(data, bank):
    totals = {}
    with twin.Pages(data, False) as original:
        for r, (i, j, face, doc, page) in zip(
            original.turns, source_rows(data), strict=True
        ):
            assert (i, j, face, doc) == (r["ordinal"], r["i"], r["layout"], r["id"])
            assert ink.visual_hash(page) == r["source"]
            image, route = moved(page)
            plane = bank.plane(image, 2560)
            assert plane["n"] * 1024 == image.width * image.height
            assert plane["rgb"] == ink.visual_hash(image)
            states = totals.setdefault(
                face, dict(before=0, after=0, largest=0, images=0)
            )
            states["before"] += r["variants"]["intact"]["planes"][0]["n"]
            states["after"] += plane["n"]
            states["largest"] = max(plane["n"], states["largest"])
            states["images"] += 1
            yield (
                dict(
                    r,
                    source=plane["rgb"],
                    raw=r["source"],
                    origin=route.source,
                    displayed=route.rendered,
                    variants={"intact": bank.turn([None, s.base.QA], [plane])},
                ),
                totals,
            )


def main(closure, prior):
    tick = s.begin("data")
    closed = s.base.read("sealed", closure)
    pilot = phase.read("recount", prior)
    assert closed["prior_exact"] == 576 and not closed["labels_read"]
    data = s.base.read("data", closed["data"])
    assert pilot["passed"] and data["test"] == s.N
    b = closed["bindings"] | s.bind(
        s.base.path("sealed"),
        phase.path("recount"),
        s.R / "project.py",
        c.M / "page_phase.py",
        c.M / "ink.py",
        "research/page_phase/study.py",
    )
    with TemporaryDirectory(dir=s.W) as tmp:
        folder = s.FOLDER
        if folder.exists():
            raise FileExistsError(folder)
        dest = folder.parent / os.path.basename(tmp) / "input"
        dest.mkdir()
        turns = []
        with (dest / "surfaces").open("xb") as f:
            bank = prepare.Store(processor(), f)
            for item, totals in construct(data, bank):
                turns.append(item)
        assert len(turns) == s.N
        files = {
            TURNS: c.rows(dest / TURNS, turns),
            "surfaces": c.sha(dest / "surfaces"),
        }
        schedule = responses.order(twin.pilot.schedule(turns))
        c.verify(b)
        dest.rename(folder)
    s.publish(
        "data",
        tick,
        b,
        twin=closure,
        experiment=closed["data"],
        fit=closed["fit"],
        pilot=prior,
        views=totals,
        turns=len(turns),
        files=files,
        schedule=schedule,
    )


class Cache(prepare.Planes):
    def __init__(self, data):
        self.turns = list(c.consume(s.FOLDER / TURNS, data["files"][TURNS]))
        self.seq = twin.pilot.schedule(self.turns)
        assert len(self.turns) == s.N and responses.order(self.seq) == data["schedule"]
        self.path = c.check(s.FOLDER / "surfaces", data["files"]["surfaces"])
        self.fd = os.open(self.path, os.O_RDONLY)
        self._load = lru_cache(maxsize=3)(self._uncached)


def inputs(data, name):
    if name not in s.PLANS:
        raise ValueError(name)
    return (
        twin.Pages(s.base.read("data", data["experiment"]), False)
        if name == "original-raw"
        else Cache(data)
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
