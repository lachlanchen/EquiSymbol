"""Audit the two-layer comparison using the frozen 2B answers and their packet bytes."""

from collections import defaultdict
import sys
from zipfile import ZipFile
import numpy as np
from research.visual_dialogue import common as c, responses
from research.positioned import write, source
from . import study as s, recount


def verify(data, result):
    groups = defaultdict(dict)
    for item in data:
        groups[item["family"]][item["slot"]] = item
    n = len(groups)
    assert n == result["families"] and 2 * n == result["n"] == len(data)
    mask = {}
    for view in ("complete", "words", "paper"):
        row = result["layers"][view]
        pairs = np.array(
            [int(d[0][view]["exact"] and d[1][view]["exact"]) for d in groups.values()]
        )
        assert row["both"] == pairs.sum()
        assert row["exact"] == sum(d[view]["exact"] for d in data)
        assert row["clean"] == sum(d[view]["clean"] for d in data)
        assert row["cap"] == sum(d[view]["stop"] == "cap" for d in data)
        assert row["different_from_intact"] == sum(
            d[view]["output"] != d["complete"]["output"] for d in data
        )
        mask[view] = pairs
    draws = np.random.Generator(np.random.PCG64(1200357)).choice(n, size=(10000, n))
    limits = {}
    errors = []
    for key in ("words-complete", "paper-complete", "words-paper"):
        a, b = key.split("-")
        d = result["contrasts"][key]
        x, y = mask[a], mask[b]
        assert (
            d["gains"] == sum(x > y)
            and d["losses"] == sum(x < y)
            and d["ties"] == sum(x == y)
        )
        lo, hi = np.quantile(
            (x[draws].sum(axis=1) - y[draws].sum(axis=1)) / n, [0.025, 0.975]
        )
        errors.extend(
            [
                abs(d["mean"] - (x.sum() - y.sum()) / n),
                abs(d["lower"] - lo),
                abs(d["upper"] - hi),
            ]
        )
        limits[key] = lo
    assert (
        bool(limits["words-complete"] > -0.05 and limits["words-paper"] > 0)
        == result["passed"]
    )
    return float(max(errors))


def main(pin):
    t = s.begin("position")
    result = c.read(source.E / "result.json", pin)
    c.verify(result["bindings"])
    assert result["seed"] == 1200357
    release = c.read(source.E / "freeze.json", result["freeze"])
    assert release["original"] == s.HISTORY and release["panel"] == s.PANEL
    c.verify(release["bindings"])
    answers = {}
    for arm in ("predict", "untouched"):
        info, folder = write.verify(arm, release["arms"][arm])
        with ZipFile(folder / write.FILES[1]) as archive:
            seen = set()
            for row in write.read(info, folder):
                responses.replay(archive, row, seen)
                k = (arm, row["id"], row["layer"])
                assert k not in answers
                answers[k] = row["record"]
            assert len(seen) == len(archive.infolist())
    assert len(answers) == 3840
    roster = {d["id"]: d for d in c.roster(s.PANEL) if d["task"] in ("reading", "book")}
    files = c.closed("panel.json", s.PANEL)["private"]
    truth = {
        r["id"]: r["answers"]
        for r in c.consume(c.W / "references.jsonl.gz", files["references.jsonl.gz"])
    }
    groups = defaultdict(lambda: defaultdict(list))
    seen = set()
    for d in c.consume(source.W / "scores.jsonl.gz", result["scores"]):
        a, k = d["arm"], d["id"]
        assert (a, k) not in seen
        seen.add((a, k))
        assert all(
            d[h] == roster[k][h]
            for h in ("id", "family", "slot", "language", "task", "subset")
        )
        for v in ("complete", "words", "paper"):
            r = answers[a, k, v]
            assert d[v]["output"] == r["visible"] and d[v]["stop"] == r["stop"]
            assert d[v]["clean"] == (
                r["text"] is not None and r["stop"] in ("stop", "close")
            )
            assert d[v]["exact"] == recount.exact(
                d["task"], r["text"], r["stop"], truth[k]
            )
        for u in (
            d["task"],
            d["task"] + "/" + d["language"],
            d["task"] + "/" + d["subset"],
        ):
            groups[a][u].append(d)
    assert len(seen) == 1280 and set(result["metrics"]) == set(groups)
    residual = []
    for arm, pages in groups.items():
        assert set(result["metrics"][arm]) == set(pages)
        for key, rows in pages.items():
            residual.append(verify(rows, result["metrics"][arm][key]))
    assert max(residual) < 1e-12
    bound = s.bind(
        source.E / "result.json",
        s.R / "position_audit.py",
        s.R / "recount.py",
        source.R / "grade.py",
        source.R / "write.py",
    )
    s.publish(
        "position",
        t,
        bound,
        result=pin,
        passed=True,
        replies=len(answers),
        contrasts=3 * len(residual),
        max_residual=max(residual),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
