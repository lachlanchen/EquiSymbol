"""Print every original choice in seven layouts. The answer column is never read."""

from collections import Counter
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import re
import sys

from radial.stream_folio import png
from equisymbol.visual_dialogue import diagram_coupling as mode, ink, reading
from research.visual_dialogue import common as c, corpus
from research.ink_prediction import sources as prior
from . import study as s, edition

FIELDS = ["image", "question", "options"]
LAYOUTS = (*mode.CROSSED, *mode.TOGETHER[1:])


def records():
    import pyarrow.parquet as pq

    n = 0
    for path in edition.verified():
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=32, columns=FIELDS, use_threads=False
        ):
            assert set(batch.schema.names) == set(FIELDS)
            for row in batch.to_pylist():
                assert (
                    list(
                        map(
                            bool,
                            [
                                row["question"].strip(),
                                *[option.strip() for option in row["options"]],
                            ],
                        )
                    )
                    == [True] * 5
                )
                n += 1
                yield row
    assert n == s.N


def signature(options):
    return tuple(map(c.identity, options))


def training():
    keys, summary = prior.fit_check()
    requests = corpus.training(s.h.TRAIN)
    keys["stems"] = set()
    keys["menu"] = set()
    keys["unordered"] = set()
    keys["alternatives"] = set()
    for r in requests:
        if r["task"] != "science":
            continue
        raw = r["question"]
        a = re.split(r"\n[A-E]\. ", raw.removesuffix("\nAnswer with the letter only."))
        if len(a) < 3:
            raise ValueError("Science prompt has no list of alternatives")
        keys["stems"].add(c.identity(a[0]))
        group = signature(a[1:])
        keys["menu"].add(group)
        keys["unordered"].add(tuple(sorted(group)))
        keys["alternatives"].update(group)
    summary["science"] = {
        key: len(keys[key]) for key in ("stems", "menu", "unordered", "alternatives")
    }
    return keys, summary


def collisions(keys, question, options, rgb):
    group = signature(options)
    matches = dict(
        raw=question in keys["raw"],
        normalized=c.identity(question) in keys["normalized"],
        stem=c.identity(question) in keys["stems"],
        menu=group in keys["menu"],
        unordered=tuple(sorted(group)) in keys["unordered"],
        picture=rgb in keys["images"],
    )
    loose = dict(
        single_option=any(i in keys["alternatives"] for i in group),
        old_picture=rgb in keys["older_images"],
    )
    return matches, loose


def pack(item):
    raw = item.assets()["glyphs.eqg"]
    if reading.restore({"glyphs.eqg": raw}).glyphs != item.glyphs:
        raise ValueError("Altered glyph stream")
    return raw


def assemble(row, i, keys, write):
    rgb = ink.visual_hash(ink.photo(row["image"]["bytes"]))
    q, options = row["question"], row["options"]
    choices = mode.Choices(q, options)
    packets = []
    for k in mode.ORDER:
        marks = choices.answer(k)
        payload = pack(marks)
        tile = choices.plates[k]
        raw = png(tile)
        if ink.snapshot(marks.glyphs).tobytes() != tile.tobytes():
            raise ValueError("Source appearance")
        write(f"{i}/{k}.eqg", payload)
        write(f"{i}/{k}.png", raw)
        packets.append(
            dict(
                glyphs=marks.glyphs.fingerprint,
                letters=len(marks.glyphs),
                stream=c.digest(payload),
                png=c.digest(raw),
                pixels=ink.visual_hash(tile),
            )
        )
    displays = []
    for layout in LAYOUTS:
        v = choices.sheet(layout)
        assert all(
            ink.visual_hash(v.return_crop(j)) == packets[j]["pixels"]
            for j in mode.ORDER
        )
        displays.append(
            dict(shape=v.image.size, pixels=ink.visual_hash(v.image), boxes=v.boxes)
        )
    matches, loose = collisions(keys, q, options, rgb)
    return dict(
        row=i,
        question=c.digest(q),
        source=c.digest(row["image"]["bytes"]),
        options=list(map(c.digest, options)),
        rgb=rgb,
        panels=displays,
        packets=packets,
        duplicates=len(set(options)) != 4,
        duplicate_pixels=len({t["pixels"] for t in packets}) != 4,
        overlap=matches,
        secondary=loose,
        clean=not any(matches.values()),
        strict=not any(matches.values()) and not any(loose.values()),
    )


def donors(pictures):
    if len(set(pictures)) < 2:
        raise ValueError("At least two different diagrams required")
    n = len(pictures)
    for i, g in enumerate(pictures):
        j = (i + 1) % n
        while pictures[j] == g:
            j = (j + 1) % n
        yield j


def link(turns):
    for j, t in zip(donors([x["rgb"] for x in turns]), turns, strict=True):
        t["donor"] = j
        assert t["rgb"] != turns[j]["rgb"]
    return turns


def counts(turns):
    return dict(
        n=len(turns),
        pictures=len({x["rgb"] for x in turns}),
        stems=len({x["question"] for x in turns}),
        packets=len(turns) * 4,
        sheets=len(turns) * len(LAYOUTS),
        **{
            k: sum(int(x[k]) for x in turns)
            for k in ("duplicates", "duplicate_pixels", "clean", "strict")
        },
        **{
            k: dict(Counter(key for x in turns for key, hit in x[k].items() if hit))
            for k in ("overlap", "secondary")
        },
    )


def checked_rows(path, pin):
    t = list(c.consume(path, pin))
    assert len(t) == s.N and all(x["row"] == i for i, x in enumerate(t))
    assert list(donors([x["rgb"] for x in t])) == [x["donor"] for x in t]
    return t


def roster(pin):
    meta = s.read("sources", pin)
    turns = checked_rows(s.ROSTER, meta["roster"])
    assert counts(turns) == meta["counts"]
    c.check(s.PANEL, meta["packets"])
    return turns


def main(plan, eight, document):
    stage = "sources"
    start = s.begin(stage)
    if (plan, eight, document) != (s.PLAN, s.THREE, edition.PIN):
        raise ValueError("Protocol or data changed")
    s.PRIVATE.mkdir(parents=True, mode=0o700, exist_ok=False)
    bound = s.bind(
        s.CODE / "deck.py",
        s.h.R / "sources.py",
        s.h.R / "edition.py",
        c.R / "prepare.py",
        c.R / "corpus.py",
        *(
            c.E / (f + ".json")
            for f in ("training", "planes-fit", "panel", "planes-panel")
        ),
    )
    keys, summary = training()
    with TemporaryDirectory(dir=s.PRIVATE) as tmp:
        cases = []
        target = Path(tmp) / "inputs.zip"
        with ZipFile(target, "x", compression=ZIP_DEFLATED, compresslevel=1) as file:
            for i, r in enumerate(records()):
                cases.append(assemble(r, i, keys, file.writestr))
                if i % 128 == 0:
                    print(
                        "sheet",
                        i,
                        "seconds",
                        round(c.cost(start)["wall_s"], 2),
                        flush=True,
                    )
        with ZipFile(target) as panel:
            assert len(panel.namelist()) == 8 * s.N and panel.testzip() is None
        link(cases)
        wire = c.rows(s.ROSTER, cases)
        digest = c.sha(target)
        target.rename(s.PANEL)
    what = counts(cases)
    assert counts(checked_rows(s.ROSTER, wire)) == what
    s.publish(
        stage,
        start,
        bound,
        training=summary,
        counts=what,
        roster=wire,
        packets=digest,
        layout=[dict(slot=layout.slot, tag=layout.tag) for layout in LAYOUTS],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
