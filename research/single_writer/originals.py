"""Replay fixed source addresses in application order, with no target join."""

from collections import Counter, defaultdict
from itertools import islice
from zipfile import ZipFile

from research.shared_courses import study as s, emit
from research.shared_courses.emit import a, t, d
from research.written_numbers import panel
from research.ink_translation import read
from research.glyph_studio.examples import picture
from .compare import packet, totals, compare, batch, measured


class Bank:
    def __init__(self, app):
        self.app = app
        self.ledger = []
        self.tests = defaultdict(list)
        self.verified = Counter()

    def miss(self, part, i):
        self.tests[part].append(None)
        self.ledger.append(dict(part=part, i=i, missing=True))

    def issue(self, part, i, expected, page, mode, question=None, reopen=False):
        item = self.app.submit(page, mode, question)
        seen = measured(item)
        same = compare(expected, seen)
        if reopen:
            retry = self.app.submit(item.source.eqr, mode)
            check = measured(retry)
            assert seen == check
            self.verified[part] += 1
        self.tests[part].append(same)
        self.ledger.append(
            dict(
                part=part,
                i=i,
                input=expected["source"],
                received=seen,
                expected=expected,
                comparison=same,
            )
        )


def pages(bank, doc):
    photos = a.s.read("camera", emit.CAMERA)
    count = Counter()
    with ZipFile(a.s.file(photos, a.camera.INK)) as pages:
        for r in s.rows(doc, emit.A + ".gz"):
            z = r["case"]
            if z["part"] != "upright" or count[z["lang"]] >= 4:
                continue
            k = "read-" + z["lang"]
            i = r["index"]
            count[z["lang"]] += 1
            if r["missing"]:
                bank.miss(k, i)
                continue
            p, q = r["page"], r["question"]
            expect = batch("answer", r["answer"], p, q)
            bank.issue(k, i, expect, packet(pages, p), "answer", packet(pages, q))
    assert count == {"en": 4, "zh": 4}


def phrases(bank, doc):
    old = t.s.old.prior("inputs")
    pictures = t.s.initial.read("photos", old["photos"])
    roster = t.s.initial.read("reservation", pictures["reservation"])
    name, collection, images, rows = read.offered(pictures, roster)[0]
    assert name == "typeset"
    _, _, keys, requests = t.questions()
    offered = {(r["view"], r["id"]): r for r in requests if r["panel"] == name}
    results = {}
    for r in s.rows(doc, emit.T + ".gz"):
        assert r["runs"] == list(keys[r["index"]])
        results[r["index"]] = r["answer"]
    assert len(results) == len(keys)
    with ZipFile(t.s.initial.file(collection, images)) as media:
        for z in islice(t.s.initial.rows(collection, rows), 4):
            picture_bytes = media.read(z["photo"] + ".png")
            assert s.c.digest(picture_bytes) == z["photo"]
            for view in ("typed", "picture"):
                part = "translate-" + view
                i = z["order"]
                entry = offered[view, i]
                loc = entry["location"]
                if loc is None:
                    bank.miss(part, i)
                    continue
                page = z["prompt"] if view == "typed" else picture(picture_bytes)
                bank.issue(
                    part,
                    i,
                    batch("translate", results[loc], entry["packet"]),
                    page,
                    "translate",
                    reopen=True,
                )


def problems(bank, doc):
    obs = emit.number_sources()
    data = d.s.read("panel", obs["panel"])
    items = [r for r in d.s.rows(data, panel.QUESTIONS) if r["corpus"] == "symbolic"][
        :4
    ]
    assert len(items) == 4
    index = {(r["key"], r["view"]): r for r in s.rows(doc, emit.D + ".gz")}
    assert len(index) == 1800
    with ZipFile(d.s.file(data, panel.PIXELS)) as media:
        for z in items:
            i = z["key"]
            assert s.c.digest(z["text"]) == z["source"]
            raw = panel.contents(media, z["picture"], "png")
            for mode in ("work", "number"):
                for view in ("typed", "picture"):
                    part = mode + "-" + view
                    r = index[i, view]
                    if r["status"] != "ready":
                        bank.miss(part, i)
                        continue
                    page = z["text"] if view == "typed" else picture(raw)
                    bank.issue(
                        part,
                        i,
                        batch(mode, r["answers"][mode], r["packet"]),
                        page,
                        mode,
                        reopen=True,
                    )


def exercise(app, doc):
    bank = Bank(app)
    for stage in (pages, phrases, problems):
        stage(bank, doc)
        print(stage.__name__, len(bank.ledger), flush=True)
    assert len(bank.tests) == 8 and all(len(x) == 4 for x in bank.tests.values())
    return bank.ledger, dict(
        groups={k: totals(v) for k, v in bank.tests.items()},
        reopened=bank.verified,
        all=totals(x for v in bank.tests.values() for x in v),
    )
