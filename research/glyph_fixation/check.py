"""Independent per-case score and paired interval recount."""

from collections import defaultdict
import sys
import numpy as np
from research.book_history import directory, score
from . import study as s
from .study import c, h


def check_flags(frozen, actual):
    rec = s.read("emit", frozen["emit"])
    _, idx = directory.get(s.PRIOR["directory"])
    gold, q = score.references(s.PRIOR["review"])
    votes = list(c.consume(s.ROWS, rec["records"]))
    assert len(votes) == len(actual) * 2 and len(actual) == 960
    for vote in votes:
        i = vote["i"]
        ref = gold[q[i]["target"]]
        match = (ref["book"], ref["page"])
        page = idx.by_id[match]["record"]
        observed = [e["box"] for e in page["items"]]
        same = len(observed) == len(ref["boxes"]) > 0
        for a, b in zip(observed, ref["boxes"]):

            def width(x, y):
                return max(0, min(a[y], b[y]) - max(a[x], b[x]))

            intersect = width(0, 2) * width(1, 3)
            area = sum((box[2] - box[0]) * (box[3] - box[1]) for box in (a, b))
            same = same and 3 * intersect >= area
        record = actual[i]
        assert (
            record["subject"] == ref["ordinal"]
            and record["language"] == q[i]["language"]
        )
        assert record["edition"] == match[0] and record["kind"] == q[i]["kind"]
        for kind in ("both_all", "own_all"):
            item = record["values"][vote["name"]][kind]
            a = vote["selections"][kind]["answer"]
            correct = a is not None and match == (a["edition"], a["page"])
            labeled = [e["label"] for e in page["items"]] == ref["labels"]
            assert item == dict(
                page=correct,
                issued=a is not None,
                pointer=vote["question"]["nominated"] == ref["head"],
                complete=correct and same,
                caption=correct and same and labeled,
            )


def recount(rows, ledger):
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    samples = np.concatenate(
        [rng.integers(0, 24, (10_000, 24)), 24 + rng.integers(0, 24, (10_000, 24))],
        axis=1,
    )
    count = 0
    weights = np.stack([np.bincount(row, minlength=48) for row in samples])
    for mode, report in ledger.items():
        for key, info in report.items():
            per = defaultdict(list)
            for r in rows:
                lang = r["language"]
                if key == "reversal":
                    if r["kind"] != "pair":
                        continue
                    slot = lang
                else:
                    if r["kind"] != "direct":
                        continue
                    if key == "direct":
                        if lang not in ("zh", "en"):
                            continue
                    elif lang != ("glyph" if key == "isolated" else key):
                        continue
                    slot = r["i"]
                per[(h.BOOKS.index(r["edition"]) * 24 + r["pair"], slot)].append(
                    [r["values"][m][mode]["complete"] for m in s.MODELS]
                )
            block = np.array([a[0] for a in per])
            z = np.array([np.all(choices, axis=0) for choices in per.values()], int)
            assert len(z) == info["n"]
            assert dict(zip(s.MODELS, z.sum(axis=0).tolist())) == info["correct"]
            for name, record in info["differences"].items():
                i, j = (s.MODELS.index(m) for m in name.split("_"))
                diff = z[:, i] - z[:, j]
                assert record["gain"] == sum(diff == 1) and record["loss"] == sum(
                    diff == -1
                )
                delta = weights @ np.bincount(block, weights=diff, minlength=48)
                assert (
                    np.max(
                        np.abs(
                            np.percentile(100 * delta / len(z), [2.5, 97.5])
                            - record["ci"]
                        )
                    )
                    < 1e-10
                )
                assert abs(record["points"] - 100 * sum(diff) / len(z)) < 1e-10
                count += 1
    return count


def main(pin):
    t, b = s.start(
        "verification",
        s.file("result"),
        s.file("freeze"),
        s.file("emit"),
        s.R / "check.py",
        h.R / "score.py",
    )
    result = s.read("result", pin)
    frozen = s.read("freeze", result["freeze"])
    actual = list(c.consume(s.GRADES, result["answers"]))
    check_flags(frozen, actual)
    n = recount(actual, result["estimates"])
    assert n == 50
    m = result["estimates"]["both_all"]
    approved = []
    for k in s.NEW:
        limits = [
            m[name]["differences"][k + "_" + parent]["ci"][0]
            for name, parent in (
                ("direct", "single"),
                ("en", "single"),
                ("zh", "single"),
                ("isolated", "single"),
                ("reversal", "pair"),
            )
        ]
        if (
            limits[0] > 0
            and min(limits[1:]) > -5
            and m["direct"]["correct"][k] * 4 >= m["direct"]["n"] * 3
        ):
            approved.append(k)
    passed = m["direct"]["differences"]["marginal_fixed"]["ci"][0] > 0
    selected = "single"
    if approved:
        selected = approved[-1] if passed else approved[0]
    choice = result["decision"]
    assert (
        approved == choice["eligible"]
        and selected == choice["selected"]
        and passed == choice["advantage"]
    )
    s.end(
        "verification",
        t,
        b,
        result=pin,
        verified=True,
        intervals=n,
        queries=len(actual),
        responses=2 * len(actual),
        decision=choice,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
