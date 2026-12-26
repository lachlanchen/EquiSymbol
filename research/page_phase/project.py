"""Derive the evaluation schedule from original image bytes only."""

from pathlib import Path
from collections import Counter
from functools import lru_cache
import sys
from tempfile import TemporaryDirectory
import os
from equisymbol.visual_dialogue import page_phase as layer
from research.printed_language import project as prior, study as old
from research.question_contrast.project import processor
from research.reading_field import fetch
from research.visual_dialogue import common as c, prepare, responses
from . import study as s

FOLDER = s.W / "inputs"
TURNS = "turns.jsonl.gz"

LAYER = c.M / "page_phase.py"
N = 192 * len(s.VIEWS)
schedule = prior.schedule


def construct(inputs, bank):
    assert s.QA == old.QA and layer.VIEWS == s.VIEWS
    row = 0
    for view in s.VIEWS:
        for item in inputs:
            if not item["original_case"].startswith("qa_"):
                continue
            page = prior.image(item)
            result, mapping = layer.project(page, view)
            assert mapping.recover(result).tobytes() == page.tobytes()
            assert result.width * result.height <= 2560 * 1024
            plane = bank.plane(result, 2560)
            assert plane["n"] * 1024 == result.width * result.height
            yield dict(
                row=row,
                id=view + "/" + item["id"],
                task="qa",
                layout=item["layout"],
                version=view,
                view=item["condition"],
                source=item["sha256"],
                size=result.size,
                original=page.size,
                projected=plane["n"],
                map_sha=c.digest(c.orjson.dumps(mapping)),
                variants={"intact": bank.turn([None, s.QA], [plane])},
            )
            row += 1
    assert row == N


def main(cert):
    t = s.begin("data")
    checked = old.read("recount", cert)
    assert checked["passed"] and checked["responses"] == 864
    bound = s.bind(
        *prepare.CODE,
        fetch.PATH,
        c.R / "responses.py",
        "research/question_contrast/project.py",
        "research/reading_field/fetch.py",
        s.R / "project.py",
        old.R / "project.py",
        old.R / "study.py",
        old.path("recount"),
        LAYER,
    )
    rows = prior.source_records()
    if FOLDER.exists():
        raise FileExistsError(FOLDER)
    with TemporaryDirectory(dir=s.W) as tmp:
        out = Path(tmp) / "inputs"
        out.mkdir()
        with (out / "surfaces").open("xb") as f:
            bank = prepare.Store(processor(), f)
            data = list(construct(rows, bank))
        assert len(data) == N
        seq = schedule(data)
        files = {TURNS: c.rows(out / TURNS, data), "surfaces": c.sha(out / "surfaces")}
        c.verify(bound)
        out.rename(FOLDER)
    s.publish(
        "data",
        t,
        bound,
        registry=s.REGISTRY,
        baseline=cert,
        preparation=prior.PREP,
        schedule=responses.order(seq),
        counts=Counter(
            q["layout"] + "/" + q["version"] + "/" + q["view"] for q in data
        ),
        sources=[
            dict(
                id=r["id"],
                source=r["source"],
                size=r["size"],
                n=g[0].n,
                plane=r["variants"]["intact"]["planes"][0]["rgb"],
            )
            for r, g in zip(data, seq, strict=True)
        ],
        distinct=len(bank.catalog),
        files=files,
    )


class Cache(prepare.Planes):
    def __init__(self, record):
        self.turns = list(c.consume(FOLDER / TURNS, record["files"][TURNS]))
        self.path = c.check(FOLDER / "surfaces", record["files"]["surfaces"])
        self.seq = schedule(self.turns)
        assert responses.order(self.seq) == record["schedule"]
        assert len(self.turns) == N
        self.fd = os.open(self.path, os.O_RDONLY)
        self._load = lru_cache(maxsize=3)(self._uncached)


if __name__ == "__main__":
    main(*sys.argv[1:])
