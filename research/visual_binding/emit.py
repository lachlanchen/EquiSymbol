"""Choose all locations from the original pictures before opening answer keys."""

from dataclasses import asdict
from time import perf_counter_ns
from zipfile import ZipFile, ZIP_DEFLATED
import sys
from equisymbol import quote_visually as api
from equisymbol.visual_dialogue import (
    atlas_book,
    volume,
    ink,
    visual_binding as v,
    unavailable_forms,
)
from research.visual_quotation import emit as base
from research.unavailable_forms import study as forms, source
from . import study as s
from .study import old, c

ROWS = s.W / "responses.jsonl.gz"
PUBLIC = s.W / "forms.jsonl.gz"
IMAGES = s.W / "answers.zip"


def open_model(fit, *, book=None):
    optics = api.load(full=book is None, names=None if book is None else book.entries)
    return v.Reader.load(optics, s.OUT, fit["weights"])


def history(doc, pin):
    previous, x = old.read("service", doc)
    external, y = forms.read("service", pin)
    b = x | y
    assert previous["warm"]["all-all"]["n"] == 1024
    assert external["checks"]["strongest"] > 0
    return b


def sources(b):
    panel = c.read(old.path("panel"), b[str(old.path("panel"))])
    lists, _ = base.access(panel)
    for k, items in lists.items():
        for i, row in enumerate(items):
            for view in base.old.PRESENTATIONS:
                for j, item in enumerate(row["questions"]):
                    yield (
                        dict(
                            cohort=k,
                            rank=row["rank"],
                            pool=row["pool"],
                            ordinal=i,
                            index=j,
                            view=view,
                            language=item["language"],
                        ),
                        base.panel.pictured(item, view),
                    )


def census(b):
    prior = c.read(forms.file("source"), b[str(forms.file("source"))])
    for q in c.consume(forms.REQUESTS, prior["files"]["questions"]):
        if q["damage"]:
            pic = source.picture(q)
            assert ink.visual_hash(pic) == q["image"]
            yield source.keys(q), pic


def choice(model, book, img, opening, data, guard):
    page = v.output.table_for(book, opening.title)
    sheet = v.output.Sheet.print(page) if page is not None else None
    pick = (
        v.output.Decision()
        if not sheet
        else v.output.find(model.selector, img, sheet.picture)
    )
    result = v.output.Answer(
        opening, sheet, pick, pick.emit(sheet.channel) if sheet else None
    )
    saved = result.assets()
    files = {k: c.digest(raw) for k, raw in saved.items()}
    for k, h in files.items():
        if h not in data.added:
            data.added.add(h)
            data.file.writestr(h, saved[k], compress_type=ZIP_DEFLATED)
    got = result.reply
    rec = (
        dict(stop="no_page")
        if sheet is None
        else dict(stop="layout", page=ink.visual_hash(sheet.picture))
    )
    if got is not None:
        j = pick.address
        assert page.rows[j].ink == got
        rec.update(
            stop="complete",
            position=j,
            box=sheet.boxes[j],
            scores=pick.scores,
            title=page.title,
            ink=got.digest,
            files=files,
        )
    veto = guard.inspect(model.selector, img, result).record() if guard else None
    return dict(opening=asdict(opening), status=result.status, answer=rec, guard=veto)


def query(model, book, img, data, guard):
    start = perf_counter_ns()
    openings, scan = v.inspect(
        model.optics.subject, model.optics.alphabet, model.head, img
    )
    locate = perf_counter_ns() - start
    arms = {}
    cache = {}
    for k, op in openings.items():
        key = op.selected
        if key not in cache:
            cache[key] = choice(model, book, img, op, data, guard)
        arms[k] = cache[key]
    return dict(
        question=ink.visual_hash(img),
        audit=scan,
        arms=arms,
        locations_ns=locate,
        time_ns=perf_counter_ns() - start,
        unique=len(cache),
    )


def record(stream, model, book, data, guard=None):
    for i, (key, pic) in enumerate(stream, 1):
        yield dict(**key, **query(model, book, pic, data, guard))
        if not i % 128:
            print("written", i, flush=True)


def main(fitted, original, independent):
    t = s.begin("emit")
    model, b = s.read("fit", fitted)
    assert not model["discarded"]
    b |= history(original, independent)
    b |= s.bind(
        s.R / "emit.py",
        old.R / "emit.py",
        old.R / "panel.py",
        forms.R / "source.py",
        forms.R / "issue.py",
        c.M / "unavailable_forms.py",
        s.OUT,
        "equisymbol/quote_visually.py",
    )
    c.check(s.OUT, model["weights"])
    with ZipFile(IMAGES, "x") as packet:
        data = base.Archive(packet)
        internal = open_model(model)
        with volume.library() as book:
            first = list(record(sources(b), internal, book, data))
        with atlas_book.open_book() as book:
            other = open_model(model, book=book)
            extra = list(
                record(census(b), other, book, data, unavailable_forms.reference())
            )
    assert len(first) == 1024 and len(extra) == 768
    files = dict(
        private=c.rows(ROWS, first), forms=c.rows(PUBLIC, extra), archive=c.sha(IMAGES)
    )
    s.end(
        "emit",
        t,
        b,
        fit=fitted,
        original=original,
        external=independent,
        files=files,
        rows=len(first),
        forms=len(extra),
        decisions=(len(first) + len(extra)) * len(v.MODES),
        packets=len(data.added),
        unique_selections=sum(r["unique"] for r in first + extra),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
