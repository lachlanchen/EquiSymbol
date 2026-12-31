"""Build only the physical fields and supervision used during learning."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys
import os

import numpy as np

from equisymbol import number_places as g, responsive_page as live
from research.answer_address import course as history
from research.paragraph_arithmetic import course, panel
from research.reading_confirmation import reserve
from research.reading_windows import build
from research.two_questions.emit import printq
from . import data, study as s
from .study import c


def compile_training(rows, dest):
    parent, paths = live.assets(s.PARENT, s.PIN)
    assert parent["policy"] == "page"
    files, _ = build.dependency()
    assert c.sha(files["phrases"]) == c.sha(paths["phrases"])
    assert c.sha(build.cache.PATH) == c.sha(paths["table"])
    records = [r for r, _, _ in rows]
    annotations = [(p, t[-1]) for _, p, t in rows]
    chars = set(g.KNOWN)
    for r in records:
        chars.update(r["question"])
        chars.update(r["passage"])
    ids, inventory, lex, keys = build.table(chars, dest)
    numerals = course.cells(records, annotations, ids, keys, dest)
    lut = build.geometry()
    np.save(dest / "geometry.npy", lut, allow_pickle=False)
    encoded = build.encode(records, dest / "fields", ids, lex, keys, lut)
    expr = np.asarray([t for _, _, t in rows], "<i8")
    np.save(dest / "expressions.npy", expr, allow_pickle=False)
    assert len(records) == encoded["views"] and encoded["sites"] == 0
    return dict(characters=inventory, numerals=numerals, geometry=encoded)


def photograph(rows, folder):
    font = reserve.printer("zh", "serif")

    def content(r, key):
        line = r[key]
        return store.add(printq(font, line)) if font.supports(line) else None

    with ZipFile(folder / "paper.zip", "x") as archive:
        store = panel.Images(archive)
        items = [
            dict(**r, photo=content(r, "passage"), prompt=content(r, "question"))
            for r, _, _ in rows
        ]
    for i, r in enumerate(items):
        r["donor"] = (i + 1) % len(items)
        assert r["key"] != items[r["donor"]]["key"]
    c.rows(folder / "exercise.gz", items)
    c.rows(
        folder / "reference.gz",
        (
            dict(
                id=r["id"],
                index=r["index"],
                key=r["key"],
                label=t,
                values=[j.value for j in p],
                routes=data.options(p, t),
            )
            for r, p, t in rows
        ),
    )
    return dict(
        font=c.sha(font.path),
        stored=len(store.stored),
        missing=sum(a["photo"] is None or a["prompt"] is None for a in items),
    )


def main(plan):
    assert plan == s.PLAN
    tick, b = s.begin(
        "course",
        *history.dependencies(),
        *panel.dependencies(),
        c.check(history.s.path("course"), s.REPLAY),
        c.check(s.PARENT, s.PIN),
        reserve.printer("zh", "serif").path,
    )
    assets = data.files()
    training, dev, counts = data.inventory()
    print("counts", counts, flush=True)
    n = counts["validation"]
    qualified = (
        n["retained"] >= 64
        and min(n["properties"].get(k, 0) for k in ("sum", "difference")) >= 12
    )
    majority = (
        "difference"
        if counts["train"]["properties"]["difference"]
        > counts["train"]["properties"]["sum"]
        else "sum"
    )
    with TemporaryDirectory(dir=s.W) as tmp:
        root = Path(tmp)
        folder = root / "train"
        folder.mkdir()
        inventory = compile_training(training, folder)
        c.rows(folder / "train.gz", (dict(**r, label=t) for r, _, t in training))
        check = photograph(dev, root)
        print("camera", check, flush=True)
        assert all(not (s.W / k.name).exists() for k in root.iterdir())
        for k in list(root.iterdir()):
            os.rename(k, s.W / k.name)
    digest = {
        str(z.relative_to(s.W)): c.sha(z)
        for z in (s.W / "train").rglob("*")
        if z.is_file()
    }
    for k in ("exercise.gz", "reference.gz", "paper.zip"):
        digest[k] = c.sha(s.W / k)
    s.finish(
        "course",
        tick,
        b,
        files=digest,
        raw=assets,
        coverage=counts,
        compiled=inventory,
        pictures=check,
        majority=majority,
        qualified=qualified,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
