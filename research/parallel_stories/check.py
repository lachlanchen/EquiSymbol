"""Recount from physical PNGs, labels and film clusters without the grade helper."""

from collections import defaultdict
from io import BytesIO
from math import fsum
from zipfile import ZipFile
import re
import string
import sys

import numpy as np
from PIL import Image
from radial.ilm.tokens import lexicon
from equisymbol.visual_dialogue import print_run
from . import study as s, emit as e, grade
from .study import c


def tokens(value):
    t = "".join(ch for ch in value.lower() if ch not in string.punctuation)
    return re.sub(r"\b(?:the|an|a)\b", " ", t).split()


def recover(archive, record, name, aliases, code):
    if record.get("problem") is not None:
        return (0, 0, 0, 0.0, 0)
    r = record["artifacts"]
    entry = r["record"]["answer"] if name == "answer" else r["record"]["controls"][name]
    stopped = int(entry["stop"] == code)
    text = None
    if entry["proposed"]:
        png = archive.read(r["files"][name + ".png"])
        w = entry["proposed"]
        assert c.digest(png) == w["png"]
        with Image.open(BytesIO(png)) as picture:
            symbols = print_run.recover(picture, w["boxes"])
        words = [lexicon().known(cell) for cell in symbols.cells]
        if None not in words:
            text = "".join(words)
        assert text == w["text"]
    if not (text and text.strip() and stopped):
        return (0, 0, 0, 0.0, stopped)
    response = tokens(text)
    keys = [tokens(q) for q in aliases]

    def f1(x):
        missing = x.copy()
        for token in response:
            if token in missing:
                missing.remove(token)
        if not response:
            return 0.0
        return (len(x) - len(missing)) * 2 / (len(x) + len(response))

    return (1, int(text in aliases), int(response in keys), max(map(f1, keys)), stopped)


def main(pin):
    start = s.start(
        "check",
        s.path("result"),
        s.path("reserve"),
        s.path("seal"),
        s.path("read"),
        s.R / "check.py",
        s.R / "emit.py",
        s.R / "grade.py",
        "equisymbol/visual_dialogue/print_run.py",
    )
    doc = s.read("result", pin)
    guard = s.read("seal", doc["seal"])
    packets = s.read("read", guard["read"])
    d = s.read("reserve", guard["reserve"], gold=True)
    assert guard["verified"] and doc["mode"] == packets["mode"]
    n = doc["questions"]
    ids = []
    groups = defaultdict(list)
    matrix = defaultdict(list)
    sequence = iter(c.consume(s.W / e.ROWS, packets["files"][e.ROWS]))
    fields = ["valid", "literal", "exact", "f1", "stopped"]
    same = 0
    with ZipFile(s.W / e.GALLERY) as archive:
        for j, (label, row, item) in enumerate(
            zip(
                c.consume(s.W / s.GOLD, d["files"][s.GOLD]),
                c.consume(s.W / grade.SCORES, doc["files"][grade.SCORES]),
                d["roster"],
                strict=True,
            )
        ):
            assert (
                label["id"] == row["id"] == item["id"]
                and label["movie"] == row["movie"] == item["movie"]
            )
            ids.append(item["id"])
            groups[item["movie"]].append(j)
            same += any(
                tokens(x) == tokens(y)
                for x in label["first"]["answers"]
                for y in label["second"]["answers"]
            )
            for view in ("first", "second", "displaced"):
                p = next(sequence)
                assert p["kind"] == view and p["id"] == label["id"] and p["i"] == j
                aliases = label["second" if view != "first" else "first"]["answers"]
                for name in ("root", "continue", "author"):
                    out = recover(
                        archive,
                        p,
                        "answer" if name == "author" else name,
                        aliases,
                        "complete" if name == "root" else "eos",
                    )
                    k = view + "_" + name
                    assert dict(zip(fields, out, strict=True)) == row["scores"][k]
                    matrix[k].append(out)
    assert next(sequence, None) is None and len(ids) == len(set(ids)) == n
    assert same == doc["matching_aliases"] and len(groups) == doc["films"]
    rates = {}
    for k, m in matrix.items():
        totals = dict(zip(fields, np.array(m).sum(0), strict=True))
        totals["f1"] = fsum(q[3] for q in m) / n
        assert all(
            abs(v - doc["methods"][k][name]) < 1e-12 for name, v in totals.items()
        )
        rates[k] = totals
    for model in ("root", "continue", "author"):
        for j, k in enumerate(fields[:3]):
            both = sum(
                bool(a[j] and b[j])
                for a, b in zip(
                    matrix["first_" + model], matrix["second_" + model], strict=True
                )
            )
            assert doc["both"][model][k] == both
    keys = list(groups.values())
    nf = len(keys)
    runs = np.random.default_rng(30270145).choice(nf, size=(10000, nf))
    counts = np.stack([np.bincount(r, minlength=nf) for r in runs])
    weights = counts @ np.stack([np.isin(np.arange(n), v) for v in keys]).astype(float)
    ok = True
    maxerr = 0
    assert len(doc["paired"]) == 5
    for tag, t in doc["paired"].items():
        left, right = tag.split("-")
        a = matrix[left + "_author"]
        b = matrix["displaced_author" if right == "displaced" else left + "_" + right]
        d = np.subtract(a, b)
        assert (d[:, 2] > 0).sum() == t["exact_gains"] and (d[:, 2] < 0).sum() == t[
            "exact_losses"
        ]
        assert abs(d[:, 3].mean() - t["mean"]) < 1e-13
        assert (
            abs(np.mean([d[idx, 3].mean() for idx in keys]) - t["film_macro"]) < 1e-13
        )
        limits = np.percentile(weights @ d[:, 3] / weights.sum(1), [2.5, 97.5])
        ok = ok and bool(limits[0] > 0)
        maxerr = max(maxerr, max(abs(limits - t["limits"])))
    assert maxerr < 1e-12 and ok == doc["gates"]["paired"]
    ok = (
        ok
        and nf >= 24
        and all(
            rates[k]["f1"] >= 0.5 and rates[k]["valid"] / n >= 0.95
            for k in ("first_author", "second_author")
        )
    )
    assert ok == doc["qualifies"]
    s.finish(
        "check",
        start,
        result=pin,
        questions=n,
        films=nf,
        comparisons=5,
        responses=n * 9,
        verified=True,
        intervals_max_drift=maxerr,
        application=doc["mode"],
        qualified=bool(ok),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
