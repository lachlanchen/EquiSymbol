"""Check every free answer, prompt address, visual map and original image cut.

No reference requests. All four previous reports were fixed independently.
"""

from collections import Counter
from zipfile import ZipFile
import sys
import subprocess

import numpy as np

from equisymbol.visual_dialogue import ink, paper_view as pv, visual_quote as v
from radial.stream_folio import png
from research.follow_ink import project, serve, closure
from research.visual_quote import closure as first
from research.asked_to_copy import study as asked
from research.visual_dialogue import responses
from research.paper_view import study as paper, verify as original
from . import emit
from .study import ARMS, E, R, W, c, f, old, start, seal, receipt

INDIVIDUAL = "f5af5debc6004761084877d33affd7f812885f2a945d15d094f46fa85c79f24c"
FURTHER = "52ba1a62083a5d21ad3a9dc23c35c61eb2fbecc5325f868de789e3d6494789d9"
PLACE = "b1bb7be090a994133a3749ded96d260bd72f12cf548e55b2b5a7bced2bf8cebd"


OLD_CLI = "09e7bdaf18b33a31a1245b885a11473c97b025da"
CURRENT_CLI = "624a3ce58a9faa54f6d46107310c30aa07afd2068ce014667060a827798f9109"


def previous_run():
    """Bind the historical command to its original blob and the new run to its own."""
    prior = c.read(f.E / "individual.json", INDIVIDUAL)
    bindings = dict(prior["bindings"])
    path = "equisymbol/reading.py"
    old = bindings.pop(path)
    data = subprocess.check_output(["git", "show", OLD_CLI + ":" + path])
    if c.digest(data) != old:
        raise ValueError("Different historical command")
    c.verify(bindings)
    c.check(path, CURRENT_CLI)
    return prior


def old_answers():
    prior = previous_run()
    further = asked.read("emit", FURTHER)
    book = old.receipt("read", PLACE)
    table = {}
    for name, path, pin in (
        (
            "earlier",
            serve.OUTPUT / "write" / "answers.jsonl.gz",
            prior["runs"]["write"]["files"]["answers.jsonl.gz"],
        ),
        ("further", asked.D / asked.FILES[0], further["files"][asked.FILES[0]]),
    ):
        for r in c.consume(path, pin):
            if r["view"] != "photo" or r.get("arm", "write") != "write":
                continue
            key = (name, r["key"], r["id"])
            if key in table:
                raise ValueError("Multiple earlier answers")
            table[key] = r
    q = [r for r in first.records(book) if r["view"] == "photo"]
    if len(q) != 878 or len(table) != 622:
        raise ArithmeticError("Earlier arms are incomplete")
    return book, table, q


def paragraph_sources():
    book, table, q = old_answers()
    panels = emit.earlier.roster(old.receipt("fit", book["fit"]))
    j = 0
    for panel, docs in panels.items():
        for i, d in enumerate(docs):
            page = project.picture_page(d, False).image.convert("RGB")
            source = ink.visual_hash(page)
            for item in d["questions"]:
                prev = q[j]
                j += 1
                key = panel, d["key"], item["id"]
                wanted = dict(
                    panel=panel,
                    lang=d["lang"],
                    key=d["key"],
                    id=item["id"],
                    i=i,
                    question=ink.visual_hash(
                        project.picture_question(d, item, False).image
                    ),
                    tokens=prev["tokens"],
                    ids=prev["ids"],
                    grid=prev["grid"],
                    size=list(page.size),
                    source=source,
                    visual=source,
                )
                if (
                    any(
                        wanted[k] != prev[k]
                        for k in ("panel", "lang", "key", "id", "question", "size")
                    )
                    or prev["page"] != source
                ):
                    raise ValueError("Wrong article address")
                yield wanted, table.get(key), page, None
    if j != len(q):
        raise ValueError("Missing photographed paragraph")


def scan_sources(pin):
    freeze = paper.obtain("freeze", pin)
    info = paper.obtain("emit", freeze["emit"])
    for i, ((meta, raw), prior) in enumerate(
        zip(paper.originals(), original.records(info), strict=True)
    ):
        if prior["i"] != i or prior["scan"] != meta:
            raise ValueError("Receipt roster mismatch")
        src = original.logical(prior, "full")
        im = pv.decode(raw)
        if (
            tuple(src["field"]["box"]) != (0, 0, *im.size)
            or src["source"] != meta["blob"]
        ):
            raise ValueError("Not the complete page")
        for k, t in paper.QUESTIONS.items():
            a = src["answers"][k]
            yield (
                dict(
                    panel="scans",
                    lang="en",
                    i=i,
                    key=meta["key"],
                    id=k,
                    source=meta["blob"],
                    question=c.digest(t),
                    visual=src["visual"],
                    tokens=a["active"],
                ),
                a,
                im,
                src["positions"],
            )


def every(info):
    phase = info["phase"]
    if set(info["files"]) != set(emit.FILES):
        raise ValueError("Array files are incomplete")
    for k, p in info["files"].items():
        c.check(W / phase / k, p)
    return c.consume(W / phase / emit.FILES[0], info["files"][emit.FILES[0]])


def check_crop(item, fd, images, pixels, grid, size, seen):
    rec = item["matrix"]
    h, w = grid
    if rec["offset"] != fd.tell() or rec["shape"] != [1, h * w]:
        raise ValueError("Grid size differs")
    mat = closure.attention(fd, rec).reshape(h, w)
    rect, score = v.window(mat)
    box = v.bounds(size, grid, rect)
    projected = pv.project(box, size, (0, 0, *pixels.size))
    if (
        list(box) != item["box"]
        or item["mass"] != score
        or list(projected) != item["full"]
        or list(pixels.size) != item["size"]
    ):
        raise ValueError("Changed visual window")
    expected = png(pixels.crop(projected))
    digest = c.digest(expected)
    if item["png"] != digest or images.read(digest + ".png") != expected:
        raise ValueError("The returned pixels do not come from the original")
    seen.add(digest)


def validate(info, pin):
    section = info["phase"]
    sources = paragraph_sources() if section == "paragraphs" else scan_sources(pin)
    counts = Counter()
    packets = set()
    seen = set()
    root = W / section
    samples = []
    with (root / emit.FILES[1]).open("rb") as fd, ZipFile(
        root / emit.FILES[2]
    ) as answers, ZipFile(root / emit.FILES[3]) as crops:
        for (want, prior, im, n), row in zip(sources, every(info), strict=True):
            if any(row[k] != v for k, v in want.items()):
                raise ValueError(f'Wrong request {section} {counts["questions"]}')
            h, w = row["grid"]
            if n is not None and h * w != n:
                raise ValueError("Wrong resolution")
            output = responses.replay(answers, row, packets)
            steps = len(output.feedback)
            counts.update(
                dict(questions=1, decisions=steps, complete=int(output.complete))
            )
            if prior is not None:
                counts["earlier"] += 1
                if not all(row[k] == prior[k] for k in ("record", "marks", "packet")):
                    counts["changed"] += 1
                if row["trace"] != prior["trace"]["sha256"]:
                    counts["changed_attention"] += 1
            if set(row["regions"]) != set(ARMS):
                raise ValueError("Missing arm")
            for k in ARMS:
                crop = row["regions"][k]
                if (crop is None) != (steps == 1):
                    raise ValueError("Missing visual projection")
                if crop is not None:
                    check_crop(crop, fd, crops, im, row["grid"], row["size"], seen)
                    counts["cuts"] += 1
            if steps == 1:
                counts["unplaced"] += 1
            samples.append([row["writer_s"], row["align_s"]])
        if (
            fd.read(1)
            or sorted(crops.namelist()) != sorted(p + ".png" for p in seen)
            or sorted(answers.namelist()) != sorted(p + ".eqg" for p in packets)
        ):
            raise ValueError("Unexpected tail or duplicate entry")
    counts.update(dict(packets=len(packets), patches=len(seen)))
    if (
        not info["counts"].items() <= counts.items()
        or counts["questions"] != emit.SIZES[section]
        or counts["earlier"] != dict(paragraphs=622, scans=716)[section]
    ):
        raise ValueError("Unexpected totals")
    data = np.asarray(samples)
    return dict(
        counts=counts,
        writer_median_s=float(np.median(data[:, 0])),
        three_maps_median_s=float(np.median(data[:, 1])),
        total_s=data.sum(0).tolist(),
        writer_intact=counts["changed"] == counts["changed_attention"] == 0,
    )


def run(a, b, sheet):
    tick = start("freeze")
    first_part = receipt("paragraphs", a)
    last_part = receipt("scans", b)
    if (
        first_part["fit"] != last_part["fit"]
        or first_part["release"] != last_part["release"]
    ):
        raise ValueError("Different readers")
    checked = {
        piece["phase"]: validate(piece, sheet) for piece in (first_part, last_part)
    }
    seal(
        "freeze",
        tick,
        [
            R / "close.py",
            R / "emit.py",
            "equisymbol/reading.py",
            E / "paragraphs.json",
            E / "scans.json",
            old.E / "read.json",
            f.E / "individual.json",
            asked.E / "emit.json",
            paper.E / "freeze.json",
            paper.R / "verify.py",
            f.R / "closure.py",
            old.R / "closure.py",
        ],
        previous_cli_commit=OLD_CLI,
        paragraphs=a,
        scans=b,
        full_view=sheet,
        results=checked,
        passed=all(v["writer_intact"] for v in checked.values()),
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
