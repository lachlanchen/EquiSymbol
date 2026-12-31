"""Independent arithmetic and pairing checks on the observed replies and visible marks."""

from collections import Counter
import math
import sys
import unicodedata
import numpy as np
from rapidfuzz.distance import Levenshtein
from . import grade, study as s
from .study import c


def norm(x):
    return "".join(
        c for c in unicodedata.normalize("NFKC", x or "").casefold() if not c.isspace()
    )


def check_camera(x, gold, cap):
    got = cap["draft"]
    reading = got["text"] if got is not None else ""
    for prefix, actual, source in (
        ("", reading, gold),
        ("normal_", norm(reading), norm(gold)),
    ):
        assert x[prefix + "edits"] == len(Levenshtein.editops(actual, source))
        assert x[prefix + "exact"] == int(actual == source)
        assert x[prefix + "length"] == len(source)
    assert x["seen"] == int(got is not None)
    assert x["unknown"] == (0 if got is None else got["proposal"]["unidentified"])
    assert x["ns"] == cap["ns"]


def check_subset(values, totals):
    n = len(values)
    assert n == totals["n"]
    keys = sorted(totals["readers"])
    success = np.zeros((n, len(keys)), dtype=np.int16)
    for j, k in enumerate(keys):
        got = [v["arms"][k] for v in values]
        all_ = totals["readers"][k]
        success[:, j] = [r["exact"] for r in got]
        for field in ("exact", "native", "ns", "total_ns", "available"):
            assert all_[field] == sum(r[field] for r in got)
        for field in ("decision", "stop"):
            assert Counter(r[field] for r in got) == all_[field]
        assert math.isclose(
            math.fsum(r["similarity"] for r in got) / n,
            all_["similarity"],
            abs_tol=1e-12,
        )
    rng = np.random.Generator(np.random.PCG64(20270101))
    draws = np.zeros((10000, len(keys)), dtype=np.int32)
    for group in sorted(set(v["group"] for v in values)):
        subset = [i for i, r in enumerate(values) if r["group"] == group]
        ix = rng.choice(subset, size=(10000, len(subset)), replace=True)
        draws += success[ix].sum(1, dtype=np.int32)
    for pair, diff in totals["pairs"].items():
        a, b = map(keys.index, pair.split("-"))
        d = success[:, a] - success[:, b]
        assert diff["gains"] == int((d == 1).sum()) and diff["losses"] == int(
            (d == -1).sum()
        )
        assert diff["change"] == d.sum() / n
        intervals = np.percentile(draws[:, a] - draws[:, b], [2.5, 97.5]) / n
        assert np.allclose(intervals, diff["ci"], atol=1e-14, rtol=0)
    if "camera" in totals:
        for side, features in totals["camera"].items():
            names = set.union(*(set(v["camera"][side]) for v in values))
            for name in names:
                assert features.get(name, 0) == sum(
                    v["camera"][side][name] for v in values
                )
        for writer, decision in totals["qualified"].items():

            def lower(a, b):
                return totals["pairs"][f"{writer}/{a}-{writer}/{b}"]["ci"][0]

            assert decision["both"] == (
                min(lower("both", "general"), lower("both", "displaced")) > 0
            )
            t = totals["readers"]
            faster = (
                t[writer + "/marks"]["total_ns"] < t[writer + "/general"]["total_ns"]
            )
            assert decision["marks"] == (faster and lower("marks", "general") >= -0.02)
    return len(totals["pairs"])


def main(pin):
    t, b = s.begin(
        "check", s.ROOT / "verify.py", s.file("result"), s.BASE / "scores.jsonl.gz"
    )
    doc = s.read("result", pin)
    drafts, rows, refs, labels, answers = grade.inputs(doc["closure"])
    scores = list(c.consume(s.BASE / "scores.jsonl.gz", doc["records"]))
    assert len(scores) == 392
    checked = 0
    for i, (rec, raw, targets) in enumerate(zip(scores, rows, refs, strict=True)):
        assert (rec["index"], rec["group"], rec["screen"]) == (
            i,
            raw["group"],
            raw["screen"],
        )
        gold = {norm(k) for k in targets}
        if raw["screen"]:
            item = labels[raw["id"]]
            check_camera(rec["camera"]["q"], item["questions"][0], drafts[i, "q"])
            check_camera(rec["camera"]["page"], item["passage"], drafts[i, "page"])
        for method, val in rec["arms"].items():
            given = answers[i, method]
            reply = given["reply"]
            observed = norm(reply["text"])
            available = (
                reply["answer"] is not None
                and bool(observed)
                and reply["stop"] in ("complete", "eos")
            )
            assert int(available) == val["available"]
            assert val["exact"] == int(available and observed in gold)
            assert (
                val["native"] == int(reply["engine"] == "native")
                and val["stop"] == reply["stop"]
            )
            assert val["ns"] == given["ns"]
            extra = 0
            if method.split("/")[1] in s.TYPES:
                extra = drafts[i, "q"]["ns"] + drafts[given["draft_page"], "page"]["ns"]
            assert val["total_ns"] == extra + given["ns"]
            checked += 1
    assert checked == len(answers) == 2960
    n = 0
    for group, agg in doc["groups"].items():
        if group == "all":
            block = scores
        elif group in ("zh", "en"):
            block = [
                v for v in scores if v["group"] in (group + "-reviews", group + "-news")
            ]
        elif group == "images":
            block = [v for v in scores if not v["screen"]]
        else:
            block = [v for v in scores if v["group"] == group]
        n += check_subset(block, agg)
    assert n == 96
    s.end(
        "check", t, b, result=pin, n=checked, pictures=464, intervals=n, reproduced=True
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
