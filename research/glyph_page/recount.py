"""Independent endpoint construction from the public bindings and private packets."""

import sys
import unicodedata
from zipfile import ZipFile

import numpy as np

from research.visual_dialogue import common as c, responses
from research.ink_prediction import emit
from . import study as s

VIEWS = ("words", "strip", "remainder", "complete")
SEED = 1200361


def exact(task, text, stop, answers):
    if stop not in ("stop", "close") or not isinstance(text, str):
        return False

    def norm(w):
        if task == "reading":
            return "".join(w.split())
        return " ".join(unicodedata.normalize("NFKC", w).casefold().split())

    q = norm(text)
    return bool(q and q in set(map(norm, answers)))


def endpoints(records, meta):
    grouped = {}
    for row in records:
        pair = grouped.setdefault(row["family"], {})
        assert row["slot"] not in pair
        pair[row["slot"]] = row
    n = len(grouped)
    assert n == meta["families"] and 2 * n == meta["requests"]
    counts = {}
    for name in VIEWS:
        yes = []
        for a in grouped.values():
            yes.append(int(a[0][name]["exact"] and a[1][name]["exact"]))
        counts[name] = np.array(yes)
        t = meta["counts"][name]
        assert t["both"] == sum(yes)
        assert t["exact"] == sum(int(r[name]["exact"]) for r in records)
        assert t["stopped"] == sum(int(r[name]["clean"]) for r in records)
        assert t["caps"] == sum(int(r[name]["stop"] == "cap") for r in records)
        assert t["different"] == sum(
            r[name]["output"] != r["complete"]["output"] for r in records
        )
    random = np.random.Generator(np.random.PCG64(SEED))
    samples = random.choice(n, size=(10000, n), replace=True)
    # Score each arm independently, then compare their resampled totals.
    boot = {k: v[samples].sum(axis=1) for k, v in counts.items()}
    errors = []
    lower = {}
    assert len(meta["deltas"]) == 6
    for key, entry in meta["deltas"].items():
        a, b = key.split("-")
        assert entry["gains"] == sum(counts[a] > counts[b]) and entry["losses"] == sum(
            counts[b] > counts[a]
        )
        low, high = np.quantile((boot[a] - boot[b]) / n, [0.025, 0.975])
        lower[key] = float(low)
        errors.extend(
            [
                abs(float(low) - entry["low"]),
                abs(float(high) - entry["high"]),
                abs(float(counts[a].mean() - counts[b].mean()) - entry["change"]),
            ]
        )
    assert meta["sufficient"] == (
        lower["words-complete"] > -0.05 and lower["words-remainder"] > 0
    )
    assert meta["placement"] == (lower["words-strip"] > 0)
    return max(errors)


def main(pin):
    tick = s.begin("recount")
    measures = s.read("result", pin)
    closed = s.read("sealed", measures["sealed"])
    written = s.read("write", closed["write"])
    assert (
        closed["passed"]
        and closed["cases"] == 2560
        and measures["seed"] == SEED
        and measures["draws"] == 10000
    )
    inputs = c.roster(s.PANEL)
    answers = {}
    archive = {}
    for v in VIEWS:
        folder = s.WRITING / v
        keys = written["replies"][v]["files"]
        replies = {}
        seen = set()
        with ZipFile(c.check(folder / emit.PACKETS, keys[emit.PACKETS])) as z:
            for row in c.consume(folder / emit.ITEMS, keys[emit.ITEMS]):
                responses.replay(z, row, seen)
                key = row["id"]
                assert key not in replies
                replies[key] = row["record"]
            assert len(z.infolist()) == len(seen)
        assert len(replies) == 640
        archive[v] = replies
    assert closed["answers"] == c.digest(
        c.orjson.dumps(archive, option=c.orjson.OPT_SORT_KEYS)
    )
    orig = c.closed("panel.json", s.PANEL)
    for q in c.consume(
        c.W / "references.jsonl.gz", orig["private"]["references.jsonl.gz"]
    ):
        answers[q["id"]] = q["answers"]
    rows = list(c.consume(s.GRADES, measures["ledger"]))
    selected = [x for x in inputs if x["task"] in {"reading", "book"}]
    assert len(rows) == 640
    for item, row in zip(selected, rows, strict=True):
        key = row["id"]
        assert all(
            row[k] == item[k] for k in ("id", "family", "task", "slot", "language")
        )
        for v in VIEWS:
            response = archive[v][key]
            assert row[v]["exact"] == exact(
                row["task"], response["text"], response["stop"], answers[key]
            )
            assert (
                row[v]["output"] == response["visible"]
                and row[v]["stop"] == response["stop"]
            )
            assert row[v]["clean"] == (
                response["text"] is not None and response["stop"] in ("close", "stop")
            )
    stats = measures["estimates"]
    assert len(stats) == 4
    errors = []
    for k, rec in stats.items():
        task, _, lang = k.partition("/")
        sub = [
            r for r in rows if r["task"] == task and (not lang or r["language"] == lang)
        ]
        errors.append(endpoints(sub, rec))
    assert max(errors) < 1e-12
    for k in ("placement", "sufficient"):
        assert measures["decision"][k] == (stats["reading"][k] and stats["book"][k])
    b = measures["bindings"] | s.bind(s.path("result"), s.R / "recount.py")
    s.publish(
        "recount",
        tick,
        b,
        result=pin,
        passed=True,
        replies=2560,
        contrasts=24,
        decision=measures["decision"],
        max_residual=max(errors),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
