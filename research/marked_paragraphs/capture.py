"""Read whole photographs, then bind requests. Test labels stay separate."""

from collections import Counter
from dataclasses import asdict
from time import perf_counter
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np
import torch

from equisymbol.marked_paragraphs import page, sight
from equisymbol.letter_parts import camera, desk, marks
from equisymbol.unified_ink import optics
from equisymbol.paired_stream import PairedStrip
from equisymbol.open_quote.pages import Book
from equisymbol.studio_ink.typeset import literal
from equisymbol.visual_dialogue import ink_slots
from research.ink_in_context import compose, press, study as old
from research.answer_runs import course as first
from research.visual_dialogue import common as c
from . import study as s

DOC = "readings.jsonl.gz"
BOOK = "views.zip"


def inputs():
    rows = compose.serving(s.SOURCE, "questions")
    public = s.cases()
    assert len(rows) == len(public) == 594
    for r, known in zip(rows, public, strict=True):
        assert set(r) <= {
            "source",
            "lang",
            "collection",
            "key",
            "asks",
            "views",
            "article",
            "style",
        }
        assert set(r["views"]) == set(old.MODES) and len(r["asks"]) == 2
        assert known == dict(
            source=r["source"],
            lang=r["lang"],
            collection=r["collection"],
            style=r["style"],
            article=r.get("article"),
            key=c.digest(r["key"]),
            images=r["views"],
            ask=list(map(c.digest, r["asks"])),
        )
    return rows


def teach_locations(roi, targets, roles):
    assert len(roles) == len(set(roles)) == 2
    valid = [roi.index(targets[i]) if targets[i] in roi else None for i in roles]
    return valid if None not in valid and len(roi) >= 2 else None


def decode(d):
    return sight.Request(
        **{k: tuple(x) if isinstance(x, list) else x for k, x in d.items()}
    )


def block(box, glyph):
    original = 255 - np.asarray(glyph.original().convert("L"))
    return dict(rect=list(box), key=press.signature(original))


def get(z, key):
    data = z.read(key + ".eqr")
    assert c.digest(data) == key
    return PairedStrip.loads(data)


def save(z, raw):
    key = c.digest(raw)
    if z is not None and key + ".eqr" not in z.NameToInfo:
        z.writestr(
            ZipInfo(key + ".eqr"), raw, compress_type=ZIP_DEFLATED, compresslevel=1
        )
    return key


def capture(row, role, number, raw, eyes, book, archive, verify=False):
    course = role == "fit"
    name = row["image"] if course else row["views"][role]
    photo = camera.picture(raw)
    slots = ink_slots.locate(page.detector(), photo)
    d = dict(
        role=role,
        n=number,
        png=name,
        lang=row["lang"],
        proposals=[list(a.box) for a in slots],
        group=c.digest(row["key"]),
        status="none",
        queries=[None, None],
        targets=None,
    )
    if not slots or role == "plain":
        return d
    reader = eyes["zh" if row["lang"] == "zh" else "latin"]
    try:
        combined = page.recognize(photo, slots, reader.sensor, reader.model)
    except ValueError as error:
        # Treat explicitly bounded camera failures as misses. Integrity errors abort.
        if not isinstance(error, camera.Unreadable) and str(error) not in (
            "No readable line",
            "Use fewer text lines",
            "Expected one to 4096 located marks",
        ):
            raise
        return dict(d, status="camera", reason=str(error))
    tape = combined.stream
    packet = tape.eqr
    loc = list(combined.entries)
    boxes = [block(combined.cuts[j], tape.original.cells[j]) for j in loc]
    assert [x["rect"] for x in boxes] == d["proposals"]
    if verify or not course:
        reopened = PairedStrip.loads(packet)
        assert reopened == tape
        camera.witness(photo, reopened, combined.cuts)
    d.update(
        positions=loc,
        fields=len(tape),
        camera=combined.camera,
        source=save(archive, packet),
        boxes=boxes,
    )
    if course:
        d["targets"] = teach_locations(boxes, row["locations"], row["answers"])
        if d["targets"] is None:
            return dict(d, status="no_pair")
    else:
        d["cuts"] = combined.cuts
    d.update(status="usable", asked=[], failures=[])
    for k, q in enumerate(row["asks"]):
        question = literal(q)
        d["asked"].append(save(archive, question.eqr))
        try:
            request = sight.Request.from_packet(book, tape, question, loc)
        except sight.Outside as exc:
            d["failures"].append([k, str(exc)])
            continue
        if verify:
            request.verify(book, tape, question, loc)
        d["queries"][k] = asdict(request)
    if d["failures"]:
        d["status"] = "outside"
        if course:
            d["queries"] = [None, None]
    return d


def main():
    t, b = s.begin(
        "capture",
        s.R / "capture.py",
        old.R / "compose.py",
        old.R / "press.py",
        c.check(old.E / "sources.json", s.SOURCE),
        c.check(old.E / "detector.json", s.PRIOR_DETECTOR),
        c.check(old.E / "cases.jsonl.gz", s.CASES),
        s.M / "visual_dialogue/ink_slots.py",
        s.M / "open_quote/pages.py",
        s.M / "studio_ink/typeset.py",
        s.M / "letter_parts/marks.py",
        s.M / "letter_parts/camera.py",
        s.M / "letter_parts/desk.py",
        s.M / "unified_ink/optics.py",
        s.M / "paired_stream.py",
        s.M / "stream_camera.py",
        ink_slots.DEFAULT / "detector.json",
        ink_slots.DEFAULT / "lines.safetensors",
    )
    import cv2

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    train = compose.serving(s.SOURCE, "teaching")
    panel = inputs()
    assert len(train) == 3472 and Counter(r["source"] for r in panel) == {
        "two": 256,
        "four": 338,
    }
    assert all(r["lang"] in old.LANGS for r in train + panel)
    eyes = dict(latin=desk.sensor(), zh=optics.sensor())
    book = Book(marks.extend(first.tapes()))
    stored = []
    timers = {}
    verified = Counter()

    def one(row, idx, view, z, archive=None):
        key = row.get("source", "train") + "-" + row["lang"]
        raw = compose.get(
            z,
            row["image"] if view == "fit" else row["views"][view],
            old=row.get("source") == "two",
        )
        check = verified[key] < 5
        item = capture(row, view, idx, raw, eyes, book, archive, check)
        if item["status"] == "usable" and check:
            verified[key] += 1
        stored.append(item)

    def progress(n, role):
        if n % 125 == 0:
            print(role, n, round(perf_counter() - now, 2), flush=True)

    now = perf_counter()
    with compose.archive(s.SOURCE, "course.zip") as train_zip:
        for i, r in enumerate(train):
            one(r, i, "fit", train_zip)
            progress(i + 1, "course")
    timers["course"] = perf_counter() - now
    n = sum(r["status"] == "usable" for r in stored)
    print("Complete training pairs", n, "of", len(stored), flush=True)
    assert n >= 1600
    now = perf_counter()

    def write(f):
        with compose.archive(s.SOURCE, "two") as first, compose.archive(
            s.SOURCE, "four.zip"
        ) as second, ZipFile(f, "w") as archive:
            for i, r in enumerate(panel):
                for view in ("plain", *s.VIEWS):
                    one(r, i, view, first if r["source"] == "two" else second, archive)
                progress(i + 1, "articles")

    files = {BOOK: c.install(s.W / BOOK, write), DOC: c.rows(s.W / DOC, stored)}
    timers["articles"] = perf_counter() - now
    report = {}
    for name in ("fit", "plain", *s.VIEWS):
        part = [r for r in stored if r["role"] == name]
        report[name] = dict(
            rows=len(part),
            status=Counter(r["status"] for r in part),
            queries=sum(q is not None for r in part for q in r["queries"]),
            proposed=Counter(len(r["proposals"]) for r in part),
        )
    assert len(stored) == 3472 + 594 * 3 and report["fit"]["queries"] == 2 * n
    s.finish(
        "capture",
        t,
        b,
        source=s.SOURCE,
        detector=page.DETECTOR,
        earlier=s.PRIOR_DETECTOR,
        cameras={k: v.model for k, v in eyes.items()},
        timers=timers,
        rows=len(stored),
        pairs=n,
        documents=len(panel),
        files=files,
        by_view=report,
        independent_prompts=verified,
    )


if __name__ == "__main__":
    main()
