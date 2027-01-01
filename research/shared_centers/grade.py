"""Review a fixed set of physical choices. Reconstruct each answer before scoring."""

from collections import defaultdict
from functools import lru_cache
from io import BytesIO
from itertools import product
import math
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image

from equisymbol.open_reading.observations import display_order
from equisymbol.paired_stream import PairedStrip
from equisymbol.visual_grid import Grid
from radial.ilm.tokens import lexicon
from research.open_reading import check, emit, grade, reserve as r, study as root

from . import choices, study as s
from .study import c

LOG = "grades.jsonl.gz"
MODES = (*choices.ARMS, "browser")
MEASURES = (*s.FORMS, "companion")


def rebuild(pan, requests, pages, saved, opened, images, pairs):
    grid = Grid.load(root.file(pan, r.GRID), pan["files"][r.GRID])
    index = display_order(grid)[0]
    table = lexicon()
    cell = table.alphabet.spelling.cell

    @lru_cache(maxsize=4)
    def source(name):
        buf = images.read(name + ".png")
        assert c.digest(buf) == name
        with Image.open(BytesIO(buf)) as image:
            return image.convert("RGBA")

    checked = set()
    answers = {}
    count = sensitive = 0
    for record, trial, expected in zip(opened, saved, requests, strict=True):
        assert all(record[k] == trial[k] == v for k, v in expected.items())
        loc = (record["pid"], record["side"], record["arm"])
        assert loc not in answers and record["status"] == trial["status"]
        if trial["status"] == "unavailable":
            assert not trial["choices"]
            answers[loc] = {k: dict(text="", bounds=None) for k in MODES}
            continue
        answers[loc] = {
            "browser": dict(
                text=record["answer"], bounds=[record["first"], record["end"]]
            )
        }
        question = record["q"]["count"]
        assert question + record["p"]["count"] <= 960
        assert set(trial["choices"]) == set(choices.ARMS)
        text = record["p"]["text"]
        page = pages[record["seen"]]
        for key, item in trial["choices"].items():
            i, j = item["first"], item["end"]
            assert (
                0 <= i < j <= len(text)
                and j - i <= 96
                and math.isfinite(item["log_mass"])
            )
            data = pairs.read(item["packet"] + ".eqr")
            assert c.digest(data) == item["packet"]
            pair = PairedStrip.loads(data)
            assert (
                pair.original.fingerprint == item["observed"]
                and pair.reading.fingerprint == item["reading"]
            )
            checked.add(item["packet"])
            chosen = "".join(table.known(x) or "\ufffc" for x in pair.reading.cells)
            assert (
                j - i == len(pair)
                and text[i:j] == chosen
                and item["text"] == c.digest(chosen)
            )
            for at, (original, reading) in enumerate(
                zip(pair.original.cells, pair.reading.cells, strict=True), i
            ):
                if loc[2] == "typed":
                    assert (
                        cell(page["passage"][at]).digest
                        == original.digest
                        == reading.digest
                    )
                else:
                    left, top, right, bottom, k, _ = record["p"]["cuts"][at]
                    crop = source(page["photo"]).crop((left, top, right, bottom))
                    assert (
                        crop.size == (original.width, original.height)
                        and crop.tobytes() == original.rgba
                    )
                    expected_glyph = original if k == 95 else cell(grid.keys[index[k]])
                    assert expected_glyph.digest == reading.digest
                    sensitive += int(k == 95)
            answers[loc][key] = dict(text=chosen, bounds=[i, j])
            count += j - i
    assert len(checked) == len(pairs.namelist())
    return answers, dict(unique=len(checked), cells=count, unclassified=sensitive)


def report(group):
    group = sorted(group, key=lambda r: (r["group"], r["pid"], r["side"]))
    allg = sorted({x["group"] for x in group})
    n = len(allg)
    total = len(group)
    ix = np.asarray([allg.index(x["group"]) for x in group])
    draw = np.random.Generator(np.random.PCG64(s.SEED)).integers(n, size=(10000, n))
    weight = np.vstack([np.bincount(r, minlength=n) for r in draw])
    denominator = weight @ np.bincount(ix)
    counts = {}
    exact = {}
    for mode, measure in product(MODES, MEASURES):
        v = [a["scores"][mode][measure] for a in group]
        hit = np.asarray([y["exact"] for y in v], np.int64)
        exact[mode, measure] = hit
        counts.setdefault(mode, {})[measure] = dict(
            exact=int(hit.sum()),
            rate=float(hit.mean()),
            f1=math.fsum(y["f1"] for y in v) / total,
            both=int(hit.reshape(-1, 2).prod(axis=1).sum()),
            missing=sum(y["missing"] for y in v),
        )
    paired = {}
    for positive, other in (
        ("shared", "dense"),
        ("shared", "blind"),
        ("shared", "published"),
        ("published", "browser"),
    ):
        sides = {}
        for measure in MEASURES:
            d = exact[positive, measure] - exact[other, measure]
            changes = sum(
                x["scores"][positive][measure]["bounds"]
                != x["scores"][other][measure]["bounds"]
                for x in group
            )
            grouped = np.bincount(ix, d, minlength=n).astype("i8")
            ci = np.quantile((weight @ grouped) / denominator, [0.025, 0.975])
            independent = grouped[draw].sum(1) / np.bincount(ix)[draw].sum(1)
            assert np.array_equal(np.quantile(independent, [0.025, 0.975]), ci)
            sides[measure] = dict(
                gains=int((d == 1).sum()),
                losses=int((d == -1).sum()),
                different_intervals=changes,
                mean=float(d.mean()),
                ci=ci.tolist(),
            )
        paired[positive + "_minus_" + other] = sides
    return dict(
        titles=n, questions=total, paragraphs=total // 2, arms=counts, paired=paired
    )


def evaluation(panel, items, answers):
    for page, target in zip(items, root.rows(panel, r.REFERENCES), strict=True):
        assert all(page[k] == target[k] for k in ("pid", "group", "lang", "donor"))
        pid = page["pid"]
        lang = page["lang"]
        for side, item in enumerate(target["values"]):
            assert page["items"][side]["id"] == item["id"]
            cases = defaultdict(dict)
            for k, form in product(MODES, MEASURES):
                row = (
                    answers[pid, 1 - side, "print"][k]
                    if form == "companion"
                    else answers[pid, side, form][k]
                )
                answer = row["text"]
                alt = item["gold"]
                data = grade.judge(answer, alt, lang)
                correct, f1 = check.score(answer, alt, lang)
                assert data["exact"] == correct and abs(data["f1"] - f1) < 1e-13
                cases[k][form] = dict(
                    **data, missing=row["bounds"] is None, bounds=row["bounds"]
                )
            yield dict(
                lang=lang, pid=pid, group=target["group"], side=side, scores=dict(cases)
            )


def main(pin, ref):
    t, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "choices.py",
        root.R / "grade.py",
        root.R / "check.py",
        c.check(s.path("choices"), pin),
        c.check(root.path("score"), ref),
        *s.TILES,
    )
    doc = s.read("choices", pin)
    prior = root.read("score", ref)
    assert prior["outputs"] == doc["outputs"]
    opened = root.read("outputs", doc["outputs"])
    model = root.read("export", opened["export"])
    panel, items, pages = emit.plan(model)
    roster = [emit.address(p, i, k) for p in items for k in s.FORMS for i in (0, 1)]
    assert len(roster) == doc["total"]
    with ZipFile(root.file(panel, r.PAGES)) as photos, ZipFile(
        s.file(doc, choices.INK)
    ) as packets:
        records, recovery = rebuild(
            panel,
            roster,
            pages,
            s.rows(doc, choices.RAW),
            root.rows(opened, emit.LOG),
            photos,
            packets,
        )
    assert doc["packets"] == recovery["unique"] and len(records) == doc["total"]
    gradebook = list(evaluation(panel, items, records))
    estimates = {
        lang: report([x for x in gradebook if x["lang"] == lang]) for lang in s.LANG
    }
    for lang, x in estimates.items():
        for k, y in x["arms"]["browser"].items():
            base = prior["estimates"][lang]["arms"][k]
            assert (
                all(base[j] == y[j] for j in ("both", "exact"))
                and abs(base["f1"] - y["f1"]) < 1e-13
            )
        print(lang, {k: m["print"]["exact"] for k, m in x["arms"].items()}, flush=True)
    fits = {k: s.read(k, f) for k, f in doc["fitted"].items()}
    assert fits["shared"]["inventory"] == fits["blind"]["inventory"]
    ratio = (
        fits["shared"]["inventory"]["fixed_bytes"]
        / fits["dense"]["inventory"]["fixed_bytes"]
    )
    checks = dict(
        reduction=1 - ratio,
        memory=ratio <= 0.80,
        vocabulary=all(
            a["paired"]["shared_minus_dense"]["print"]["ci"][0] > -0.05
            for a in estimates.values()
        ),
        stroke=all(
            a["paired"]["shared_minus_blind"]["print"]["ci"][0] > 0
            for a in estimates.values()
        ),
    )
    s.finish(
        "result",
        t,
        b,
        choices=pin,
        score=ref,
        estimates=estimates,
        checks=checks,
        verification=recovery,
        files={LOG: c.rows(s.W / LOG, gradebook)},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
