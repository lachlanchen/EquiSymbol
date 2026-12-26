"""Derive the evaluation schedule from original image bytes only."""

from collections import Counter
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import os
from io import BytesIO
from PIL import Image
from research.question_contrast.project import processor
from research.reading_field import fetch
from research.visual_dialogue import common as c, prepare, responses
from . import study as s

FOLDER = s.W / "inputs"
TURNS = "turns.jsonl.gz"
SOURCES = dict(
    fixed_cells="compact_visual_span_evaluation_v1",
    proportional="glyph_tail_input_presentation_v1/evaluation",
)
PREP = dict(
    fixed_cells="cfa18a7c351f1751fa654cf062acd722509a34e606f36a6e8fc5c6beca92229b",
    proportional="82a25c7e1c682af764c4ed9b808124c2f6cf5fdb3e76466bc91e7d6a59e1ce8f",
)


def source_records():
    inputs = c.read(
        s.PARENT / "artifacts/balanced_writer_matched_v1/registration.json", s.REGISTRY
    )["inputs"]
    expected = set()
    for layout in SOURCES:
        root = s.PARENT / "artifacts" / SOURCES[layout]
        p = c.read(root / "preparation.json", PREP[layout])
        c.check(root / "inputs" / "manifest.json", p["input_manifest_sha256"])
        for i in range(1, 17):
            for letter in ("a", "b"):
                for case in ("normal", "question_blank", "passage_blank"):
                    expected.add(f"{layout}__qa_{i:02d}_{letter}_{case}")
    for i in range(1, 13):
        for case in ("normal", "prefix_blank"):
            expected.add(f"fixed_cells__book_{i:02d}_{case}")
    assert len(inputs) == 216 == len(expected) and {r["id"] for r in inputs} == expected
    for row in inputs:
        layout, original = row["layout"], row["original_case"]
        assert row["id"] == layout + "__" + original and original.endswith(
            "_" + row["condition"]
        )
        file = Path("artifacts") / SOURCES[layout] / "inputs" / (original + ".png")
        assert str(file) == row["image"]
        c.check(s.PARENT / file, row["sha256"])
    return inputs


def image(row):
    raw = (s.PARENT / row["image"]).read_bytes()
    assert c.digest(raw) == row["sha256"]
    with Image.open(BytesIO(raw)) as f:
        assert f.format == "PNG" and f.width * f.height < 16_000_000
        return f.convert("RGB")


def schedule(turns):
    return [
        (
            responses.Call(
                i,
                "intact",
                128 if row["task"] == "qa" else 640,
                len(row["variants"]["intact"]["ids"]),
            ),
        )
        for i, row in enumerate(turns)
    ]


def construct(inputs, bank):
    for i, item in enumerate(inputs):
        task = item["original_case"].split("_")[0]
        assert task in ("qa", "book")
        page = image(item)
        plane = bank.plane(page, 2560)
        request = bank.turn([None, s.QA if task == "qa" else s.BOOK], [plane])
        yield dict(
            row=i,
            id=item["id"],
            task=task,
            layout=item["layout"],
            view=item["condition"],
            source=item["sha256"],
            size=list(page.size),
            variants={"intact": request},
        )


def main():
    t = s.begin("data")
    bound = s.bind(
        *prepare.CODE,
        fetch.PATH,
        c.R / "responses.py",
        "research/question_contrast/project.py",
        "research/reading_field/fetch.py",
        s.R / "project.py",
    )
    rows = source_records()
    if FOLDER.exists():
        raise FileExistsError(FOLDER)
    with TemporaryDirectory(dir=s.W) as tmp:
        out = Path(tmp) / "inputs"
        out.mkdir()
        with (out / "surfaces").open("xb") as f:
            bank = prepare.Store(processor(), f)
            data = list(construct(rows, bank))
        assert len(data) == 216
        seq = schedule(data)
        files = {TURNS: c.rows(out / TURNS, data), "surfaces": c.sha(out / "surfaces")}
        c.verify(bound)
        out.rename(FOLDER)
    s.publish(
        "data",
        t,
        bound,
        registry=s.REGISTRY,
        preparation=PREP,
        schedule=responses.order(seq),
        counts=Counter(q["layout"] + "/" + q["task"] + "/" + q["view"] for q in data),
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
        assert len(self.turns) == 216
        self.fd = os.open(self.path, os.O_RDONLY)
        self._load = lru_cache(maxsize=3)(self._uncached)


if __name__ == "__main__":
    main()
