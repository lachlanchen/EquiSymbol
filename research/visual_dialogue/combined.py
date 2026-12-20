"""Select from frozen measurements, then exercise the shared visual trunk."""

from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
import sys
from time import perf_counter

from equisymbol import visual_reader as reader
from research.sight import examples
from research.inline_glyphs import visit
from . import common as c, device, desk, interact

BOOK = c.BASE / "visual-library"
MIX = c.BASE / "inline-glyphs"
DEST = c.W / "combined"


def choose(decision, pools, criteria):
    def passes(name):
        status = decision[name]
        if not status["tests"] or status["passed"] != all(
            t["pass"] for t in status["tests"].values()
        ):
            raise ValueError("Incomplete visual comparison")
        return status["passed"]

    ordinary = passes("answers-untouched")
    predictive = passes("predict-untouched")
    effect = passes("predict-answers")
    if predictive and (effect or not ordinary):
        model = "predict"
    else:
        model = "answers" if ordinary else "untouched"
    if set(pools) != {"word", "sign"} or set(criteria) != {"split", "flat"}:
        raise ValueError("Missing paired conditions")
    actual = {}
    for name, study in pools.items():
        n = study["families"]
        hits = study["counts"]["adapted"]["all"]["actual"]["paired"]
        if not 64 <= n or not 0 <= hits <= 2 * n:
            raise ValueError("Unexpected paired trial count")
        actual[name] = dict(
            correct=hits,
            trials=2 * n,
            qualified=study["gain"] and study["binding"] and hits >= n,
        )
    books = all(x["qualified"] for x in actual.values())
    for r in criteria.values():
        if r["eligible"] != (r["practical"] and r["controls"]):
            raise ValueError("Incomplete mixed reply controls")
    mixed = (
        "flat"
        if not criteria["split"]["eligible"] and criteria["flat"]["eligible"]
        else "split"
    )
    return model, books, mixed, criteria[mixed]["eligible"], actual


def edition(
    plan, dialogue, book, inline, original, primary, library, mixed, characters
):
    files = {str(c.E / "combined.md"): plan}

    def get(file, pin):
        files[str(file)] = pin
        return c.read(file, pin)

    free = get(c.E / "result.json", dialogue)
    page = get(BOOK / "result.json", book)
    parts = get(MIX / "result.json", inline)
    seal = get(MIX / "freeze.json", parts["freeze"])
    for arm, pin in zip(
        ("untouched", "predict", "books"), (original, primary, library), strict=True
    ):
        trial = get(c.E / "desk" / (arm + ".json"), pin)
        if (
            trial["arm"] != arm
            or trial["bindings"][str(c.E / "result.json")] != dialogue
        ):
            raise ValueError("Different dialogue interface")
        if arm == "books" and trial["bindings"][str(BOOK / "result.json")] != book:
            raise ValueError("Different page reader")
    local = get(MIX / "local.json", mixed)
    if (
        local["bindings"][str(MIX / "result.json")] != inline
        or local["reader"]["characters"] != characters
    ):
        raise ValueError("Different illustrated edition")
    writer, books, law, eligible, rates = choose(
        free["decision"], page["pools"], parts["criteria"]
    )
    delta = None
    if writer != "untouched":
        weight = c.E / (writer + ".json")
        delta = get(weight, free["bindings"][str(weight)])["weights"]
    parent = page["bindings"][str(BOOK / "fit.json")]
    title = get(BOOK / "fit.json", parent)["weights"]
    both = get(MIX / (law + ".json"), seal[law])
    if (
        both["parent"] != parent
        or both["arm"] != law
        or local["reader"]["weights"] != title
    ):
        raise ValueError("Incompatible reference weights")
    files.update(
        c.pins(
            [
                "equisymbol/visual_reader.py",
                c.R / "combined.py",
                c.R / "desk.py",
                c.R / "interact.py",
                "research/inline_glyphs/visit.py",
                *c.M.glob("*.py"),
                *(c.M / "studio").glob("*.*"),
            ]
        )
    )
    c.verify(files)
    return (
        reader.Edition(
            writer, delta, title, characters, law, both["weights"], books, eligible
        ),
        rates,
        files,
    )


def hooks(model):
    return tuple(
        (name, tuple(m._forward_pre_hooks), tuple(m._forward_hooks))
        for name, m in model.trunk.named_modules()
        if m._forward_hooks or m._forward_pre_hooks
    )


def ordinary(tab, key, version=0):
    page, q, _, answer = examples.sources("train", version, 0)
    row, assets = tab.submit(key, page, q)
    if row["reused"] <= 0 or row["direct"]:
        raise ValueError("Missing visual page prefix")
    return {
        **row,
        **{k: c.digest(assets[k]) for k in ("marks.eqg", "answer.eqg", "answer.png")},
        "exact": row["closed"] and row["text"] == answer,
    }


def isolation(rows):
    if len(rows) != 4:
        raise ValueError("Missing interaction")
    keys = (
        "ink",
        "text",
        "stop",
        "steps",
        "closed",
        "page",
        "question",
        "marks.eqg",
        "answer.eqg",
        "answer.png",
        "reused",
    )
    repeats = {k: rows[0][k] == rows[1][k] == rows[2][k] for k in keys}
    swap = (
        rows[0]["page"] != rows[3]["page"]
        and rows[0]["question"] == rows[3]["question"]
    )
    return dict(
        passed=all(repeats.values()) and swap,
        equal=repeats,
        source_changed=swap,
        output_changed=rows[0]["ink"] != rows[3]["ink"],
    )


def exercise(model, lib, folder):
    if lib.model is not model:
        raise ValueError("Readers must share one model")
    baseline = hooks(model)

    def idle():
        if hooks(model) != baseline or any(
            u.in_use
            for u in (model.delta, lib.update, lib.writer.update)
            if u is not None
        ):
            raise RuntimeError("An update is still attached")

    lang = examples.NOTES["train"][0]
    with desk.open_tab(model, folder, lib) as first:
        first.visit("train", lang)
        before = ordinary(first, "before")
        idle()
        other = interact.Browser(
            first.page.context.browser, urlsplit(first.base).port, folder, first.events
        )
        mixed = visit.read(other, lib.book, *visit.CASES[0])
        idle()
        books = other.books()
        idle()
        assert not other.errors
        after = ordinary(first, "resumed")
        first.visit("train", lang)
        fresh = ordinary(first, "fresh")
        first.tap("flip")
        swapped = ordinary(first, "swapped", 1)
        idle()
    rows = [before, after, fresh, swapped]
    files = {**first.files, **other.files}
    assert len(files) == len(first.files) + len(other.files)
    assert files == {p.name: c.sha(p) for p in folder.iterdir()}
    return dict(
        files=files, rail=rows, mixed=mixed, books=books, isolation=isolation(rows)
    )


def run(*pins):
    import torch

    start = c.start()
    if reader.RECEIPT.exists() or DEST.exists():
        raise FileExistsError(DEST)
    examples.reproduce()
    selected, rates, files = edition(*pins)
    with TemporaryDirectory(dir=c.W) as tmp:
        folder = Path(tmp) / "session"
        folder.mkdir()
        start_load = perf_counter()
        with reader.open_reader("0", books=True, edition=selected) as (model, lib):
            loaded = device.tick() - start_load
            result = exercise(model, lib, folder)
            peak = torch.cuda.max_memory_allocated()
            assert peak <= 19 * device.GIB
        c.verify(files)
        folder.rename(DEST)
    edition_record = dict(
        format=reader.FORMAT,
        edition=asdict(selected),
        book_trials=rates,
        bindings=files,
        model=model.about,
        reader=lib.about,
        parameters=model.about["parameters"] + lib.about["extra_parameters"],
        load_s=loaded,
        peak=peak,
        cost=c.cost(start),
        **result,
    )
    print(
        "reader",
        c.save(reader.RECEIPT, edition_record),
        selected.describe(True),
        result["isolation"],
        flush=True,
    )
    assert reader.Edition.checked() == selected


if __name__ == "__main__":
    run(*sys.argv[1:])
