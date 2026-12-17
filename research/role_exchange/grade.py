"""Grade each original crop or textual evidence span after all models' returns are signed."""

from contextlib import ExitStack
from itertools import product
import os
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from research.question_change import paths as d
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, write
from research.glyph_law.inputs import bounds
from research.emit_stream_inline import receipt
from research.inline_reading import grade as g, sources as s
from research.visual_boundaries import grade as prior, emit as original
from . import emit as e, release as r, course as c, panel as m

TABLE = m.HOME / "grades.jsonl.gz"
OUT = m.PUBLIC / "result.json"
SEED = {"en": 617701, "zh": 617702}
FACES = s.rr.VIEWS
ROUTES = ("asked", "erased")


def mixed(pages, fonts):
    meta = m.verify(c.MIXED)
    roster, feed, _ = m.selection()
    sources = load_rows(m.INPUTS, meta["files"]["examples"])
    locations = load_rows(m.LABELS, meta["files"]["placements"])
    for q, pose, (snapshot, doc, tiles, gold) in zip(
        sources, locations, m.v.placed(roster, feed), strict=True
    ):
        assert (
            q["id"] == doc["id"] == snapshot["id"] and q["key"] == doc["key"] and q["i"] == snapshot["i"]
        )
        assert q["questions"] == doc["questions"]
        for face in FACES:
            z = fonts[doc["key"][:2], face]
            for mode, photo, layers, note in m.before.layouts(doc, snapshot, z, tiles):
                h = q["views"][face][mode]
                raw = pages.read(h)
                assert s.png(photo) == raw and s.h(raw) == h
                snapshot["views"].setdefault(face, {})[mode] = note
                adjusted = [[k] for k in note["address"]]
                yield (
                    dict(q, passage=doc["passage"], valid=gold),
                    face,
                    mode,
                    h,
                    photo,
                    g.Marks(layers, photo.size),
                    note,
                    adjusted,
                )
        assert snapshot == pose


def replay(pages, fonts, panel):
    if panel == "mixed":
        yield from mixed(pages, fonts)
    elif panel == "earlier":
        yield from m.grade.mixed(pages, fonts)
    elif panel == "ordinary":
        yield from prior.regular(pages, fonts)
    else:
        raise ValueError(panel)


def collect(doc):
    paths = {
        "mixed": m.PHOTOS,
        "earlier": m.before.PHOTOS,
        "ordinary": original.original.previous.PAGES,
    }
    fonts = s.fonts()
    for panel in e.PANELS:
        with ExitStack() as active:
            pages = active.enter_context(ZipFile(paths[panel]))
            seen, raw, pixels, decoder = {}, {}, {}, {}
            for arm in r.ALL:
                folder = e.DEST / panel / arm
                record = doc["panels"][panel][arm]["files"]
                raw[arm] = load_rows(folder / original.NAMES[0], record[original.NAMES[0]])
                pixels[arm] = active.enter_context(ZipFile(folder / original.NAMES[1]))
                seen[arm] = set()
                decoder[arm] = g.blobs(pixels[arm], seen[arm])
            count = 0
            for request, face, mode, h, photo, marks, loc, gold in replay(pages, fonts, panel):
                count += 1
                for arm in r.ALL:
                    scene = next(raw[arm])
                    assert (scene["i"], scene["face"], scene["mode"], scene["page"]) == (
                        request["i"],
                        face,
                        mode,
                        h,
                    )
                    if arm == "base":
                        registered = (scene["camera"], scene["proposals"])
                    else:
                        assert (scene["camera"], scene["proposals"]) == registered
                    for row in m.grade.grade_article(
                        request,
                        scene,
                        "ordinary" if panel == "ordinary" else "mixed",
                        arm,
                        marks,
                        photo,
                        loc,
                        gold,
                        h,
                        decoder[arm],
                    ):
                        row["panel"] = panel
                        yield row
                if count % 256 == 0:
                    print(panel, count, flush=True)
            assert count == doc["counts"][panel]
            for arm in r.ALL:
                assert next(raw[arm], None) is None and set(pixels[arm].namelist()) == seen[arm]


def rates(group, route):
    keys = ("hit", "spelling", "located", "exact", "irrelevant", "other_mark", "failed")
    return dict(
        n=len(group),
        available=sum(x["capture"] for x in group),
        **{k: sum(x[route][k] for x in group) for k in keys},
    )


def grouped(rows, ids, modes, route):
    index = {(x["i"], x["face"], x["mode"], x["slot"]): x for x in rows if x["mode"] in modes}
    listed = [index[item] for item in product(ids, FACES, modes, range(2))]
    assert len(listed) == len(index)
    return listed, np.asarray([x[route]["hit"] for x in listed], bool).reshape(
        len(ids), len(FACES), len(modes), 2
    )


def primary(ledger, lang, panel="mixed"):
    shown = [r for r in ledger if r["panel"] == panel and r["key"][:2] == lang]
    ids = sorted({r["i"] for r in shown})
    assert len(ids) == (64 if panel == "mixed" else {"en": 49, "zh": 31}[lang])
    reports, measures = {}, {}
    for model in r.ALL:
        subset = [v for v in shown if v["arm"] == model]
        result = reports[model] = {}
        for route in ROUTES:
            rows, cells = grouped(subset, ids, m.MODES[-4:], route)
            both = cells.all(3)
            correct = both.reshape(len(ids), len(FACES), 2, 2).all(3)
            measures[model, route] = correct.mean((1, 2))
            sign = [x for x in rows if x["sign"]]
            text = [x for x in rows if not x["sign"]]
            assert len(sign) == len(text) == len(ids) * 8
            plain = [x for x in subset if x["mode"] == "plain"]
            distract = [x for x in subset if x["mode"] == "distractors"]
            assert len(plain) == len(distract) == 4 * len(ids)
            dual, symbols = grouped(subset, ids, ("both", "exchange"), route)
            result[route] = dict(
                sign=rates(sign, route),
                text=rates(text, route),
                plain=rates(plain, route),
                distractors=rates(distract, route),
                both=rates(dual, route),
                both_signs_four=int(symbols.all((2, 3)).sum()),
                two=int(both.sum()),
                layouts=both.size,
                four=int(correct.sum()),
                groups=correct.size,
                all_conditions=int(correct.all((1, 2)).sum()),
                four_by_font=dict(zip(FACES, correct.sum((0, 2)).tolist(), strict=True)),
            )
    sample = np.random.Generator(np.random.PCG64(SEED[lang])).integers(
        0, len(ids), size=(10000, len(ids))
    )
    comparisons = {}
    for arm in r.t.learn.ARMS:
        pos = measures[arm, "asked"]
        contrasts = comparisons[arm] = {}
        for other in ("base", "predict", "erased", *(x for x in r.t.learn.ARMS if x != arm)):
            key = (arm, "erased") if other == "erased" else (other, "asked")
            contrasts[other] = prior.difference(pos, measures[key], sample)
    return dict(pages=len(ids), seed=SEED[lang], results=reports, contrasts=comparisons)


def ordinary(ledger, face):
    field = [r for r in ledger if r["panel"] == "ordinary" and r["face"] == face]
    assert len(field) == 385 * 2 * len(r.ALL)
    measures = {}
    for name in r.ALL:
        totals = measures[name] = {}
        for route in ROUTES:
            by = {}
            for k in prior.prior.NAMES:
                sel = [r for r in field if r["key"] == k and r["arm"] == name]
                assert sel
                by[k] = rates(sel, route)
            values = {
                f: float(np.mean([x[f] / x["n"] for x in by.values()]))
                for f in ("spelling", "located", "hit")
            }
            totals[route] = dict(by=by, averages=values)
    return measures


def retained(a, b, k):
    assert a["n"] == b["n"] > 0
    return 100 * (a[k] - b[k]) >= -3 * a["n"]


def decision(scores, regular, models):
    def wins(a, b):
        return all(z["contrasts"][a][b]["interval"][0] > 0 for z in scores.values())

    eligibility = {}
    for name in r.t.learn.ARMS:

        def keep(field, metric, control):
            return all(
                retained(
                    z["results"][name]["asked"][field], z["results"][control]["asked"][field], metric
                )
                for z in scores.values()
            )

        conditions = {
            "budget": models[name]["entries"] <= r.BUDGET,
            "sign": keep("sign", "hit", "predict"),
            "text": keep("text", "hit", "base"),
            "distractors": keep("distractors", "spelling", "base"),
            "ordinary": all(
                x[name]["asked"]["averages"][k] - x["base"]["asked"]["averages"][k] >= -0.03 - 1.0e-13
                for x in regular.values()
                for k in ("spelling", "located")
            ),
            **{f"over_{method}": wins(name, method) for method in ("base", "predict", "erased")},
        }
        eligibility[name] = dict(**conditions, passes=all(conditions.values()))
    coupling = wins("coupled", "mapped")
    transfer = wins("mapped", "balanced")
    order = ("coupled", "balanced", "mapped") if coupling else ("balanced", "mapped", "coupled")
    choice = next((key for key in order if eligibility[key]["passes"]), None)
    return dict(choice=choice, conditions=eligibility, transfer=transfer, coupling=coupling)


def summarize(rows, models):
    role = {lang: primary(rows, lang) for lang in s.LANGS}
    ordinary_results = {face: ordinary(rows, face) for face in FACES}
    earlier = {lang: primary(rows, lang, "earlier") for lang in s.LANGS}
    return dict(
        mixed=role,
        ordinary=ordinary_results,
        earlier=earlier,
        decision=decision(role, ordinary_results, models),
    )


def run(pin):
    root = bounds(8, False)
    start = perf_counter()
    if OUT.exists() or TABLE.exists():
        raise FileExistsError("Preserve existing evaluation")
    release = e.verify(pin)
    sizes = d.read(r.OUT, release["bindings"]["release"])["sizes"]
    n = save_rows(TABLE, collect(release))
    rows = list(load_rows(TABLE, n))
    assert len(rows) == 2 * len(r.ALL) * sum(release["counts"].values())
    ans = summarize(rows, sizes)
    write(
        OUT,
        dict(
            freeze=pin,
            program=sha(__file__),
            ledger=n,
            grades=len(rows) * 2,
            **ans,
            cost=receipt(root, start),
        ),
    )
    print(ans["decision"], sha(OUT), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    run(*sys.argv[1:])
