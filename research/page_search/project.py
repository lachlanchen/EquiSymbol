"""One RGB page, two independent question pictures, no answer fields."""

from collections import Counter
import os
from pathlib import Path
import zlib
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import torch

from equisymbol.visual_dialogue import ink, page_search as p, prompt
from research.visual_dialogue import common as c, corpus, prepare
from research.question_contrast.project import processor
from . import study as s

SOURCE = s.W / "source"
FILES = ("pixels", "spec.jsonl.gz")


def training():
    rows = corpus.training(s.old.TRAIN)
    for i in range(0, len(rows), 2):
        a, b = rows[i : i + 2]
        if a["task"] not in ("book", "reading"):
            continue
        assert a["pair"] == b["pair"] == i // 2
        assert a["task"] == b["task"] and a["page"] == b["page"]
        assert (a["slot"], b["slot"]) == (0, 1)
        if a["task"] == "book":
            family = "book"
        else:
            (family,) = [k for k, x in c.COPY.items() if a["question"].startswith(x)]
            assert b["question"].startswith(c.COPY[family])

        def paint(text, serif, damage):
            return ink.snapshot(prompt.drawable(text), serif=serif, damage=damage)

        page = paint(a["page"], a["serif"], a["damage"])
        qs = [paint(r["question"], not r["serif"], r["damage"]) for r in (a, b)]
        yield dict(split="fit", library=family, pair=i // 2), page, qs


def panel():
    data = c.roster(s.old.CASES)
    rows = [(i, d) for i, d in enumerate(data) if d["task"] in ("book", "reading")]
    assert len(rows) == 640
    with ZipFile(c.frames(s.old.CASES)) as z:

        def get(digest):
            image = ink.photo(z.read(digest + ".png"))
            assert ink.visual_hash(image) == digest
            return image

        for i in range(0, len(rows), 2):
            (j, a), (k, b) = rows[i : i + 2]
            assert (a["slot"], b["slot"]) == (0, 1)
            assert a["family"] == b["family"] and a["task"] == b["task"]
            lib = "book" if a["task"] == "book" else a["language"]
            yield (
                dict(
                    split="panel",
                    library=lib,
                    ids=[a["id"], b["id"]],
                    cases=[j, k],
                    pair=i // 2,
                    same=a["page_rgb"] == b["page_rgb"],
                ),
                (get(a["page_rgb"])),
                [get(d["question_rgb"]) for d in (a, b)],
            )


def collect(store, history):
    for rows in (training, panel):
        for i, (obj, page, asks) in enumerate(rows()):
            assert obj["library"] in s.FAMILIES and len(asks) == 2
            result = dict(
                obj,
                entry=store.plane(page, p.BOOK),
                asks=[store.plane(q, p.REQUEST) for q in asks],
            )
            history.append(result)
            yield result
            if (i + 1) % 512 == 0:
                print(obj["split"], i + 1, "pages", flush=True)


def planes(record):
    spec, files = record["cases"], record["files"]
    items = list(c.consume(SOURCE / FILES[1], files[FILES[1]]))
    assert len(items) == sum(spec.values())
    fd = os.open(c.check(SOURCE / FILES[0], files[FILES[0]]), os.O_RDONLY)
    try:
        for idx, row in enumerate(items):
            parts = [row["entry"], *row["asks"]]
            pics = []
            for item in parts:
                data = zlib.decompress(os.pread(fd, item["size"], item["offset"]))
                vals = prepare.unpack(
                    torch.frombuffer(bytearray(data), dtype=torch.uint8).view(-1, 1536)
                )
                f = prompt.Plane(vals, tuple(item["grid"]))
                assert f.length == item["n"] and vals.shape == (4 * f.length, 1536)
                pics.append(f)
            yield idx, row, pics
    finally:
        os.close(fd)


def main():
    start = s.begin("data")
    torch.set_num_threads(1)
    assert not SOURCE.exists()
    bindings = s.bind(
        s.R / "project.py",
        c.R / "corpus.py",
        "research/question_contrast/project.py",
        "research/reading_field/fetch.py",
        c.E / "training.json",
        c.E / "panel.json",
    )
    log = []
    with TemporaryDirectory(dir=s.W) as outer:
        area = Path(outer) / "source"
        area.mkdir()
        with (area / FILES[0]).open("xb") as stream:
            store = prepare.Store(processor(), stream)
            c.rows(area / FILES[1], collect(store, log))
        count = Counter(x["split"] + "/" + x["library"] for x in log)
        assert count == {
            "fit/en": 2048,
            "fit/zh": 2048,
            "fit/book": 1536,
            "panel/en": 128,
            "panel/zh": 128,
            "panel/book": 64,
        }, count
        duplicate = {}
        ids = []
        for part in ("fit", "panel"):
            rows = [x for x in log if x["split"] == part]
            a = [x["entry"]["rgb"] for x in rows]
            b = [u["rgb"] for x in rows for u in x["asks"]]
            ids.append(set(a + b))
            duplicate[part] = dict(
                page=len(a) - len(set(a)), question=len(b) - len(set(b))
            )
        assert max(x["entry"]["n"] for x in log) <= p.BOOK
        assert max(u["n"] for x in log for u in x["asks"]) <= p.REQUEST
        positions = sum(x["entry"]["n"] + sum(a["n"] for a in x["asks"]) for x in log)
        area.rename(SOURCE)
    s.publish(
        "data",
        start,
        bindings,
        files={k: c.sha(SOURCE / k) for k in FILES},
        cases=dict(count),
        positions=positions,
        duplicates=duplicate,
        repeated_pixels=len(ids[0] & ids[1]),
        page_shift=sum(not x["same"] for x in log if x["split"] == "panel"),
    )


if __name__ == "__main__":
    main()
