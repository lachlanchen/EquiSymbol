"""Reopen the physical responses and recompute intervals through count matrices."""

from collections import Counter
import re
import sys
import numpy as np
from research.twin_print import grade as twin
from research.visual_dialogue import common as c
from . import grade, seal, study as s


def verify(report, rows, grades, targets):
    n = len(targets)
    assert len(rows) == len(grades) == n * 32
    answers = {(r["arm"], r["version"], r["row"]): r for r in rows}
    flags = {(r["arm"], r["view"], r["article"], r["q"], r["face"]): r for r in grades}
    assert len(answers) == len(flags) == len(rows)

    def normalize(x):
        return re.sub(r"\s+", "", x or "")

    def measure(a, kind):
        tally = Counter()
        hits = []
        for i, (doc, keys) in enumerate(targets):
            counts = []
            for j in (0, 1):
                paired = []
                for offset, face in enumerate(["fixed_cells", "proportional"]):
                    r = answers[a, kind, i * 4 + j * 2 + offset]
                    g = flags[a, kind, i, j, face]
                    assert (
                        r["case"] == doc["id"]
                        and r["packet"] == g["packet"]
                        and g["ink"] == r["visible"]
                    )
                    ended = r["stop"] in c.STOP
                    clear = bool(r["clear"])
                    valid = ended and clear and r["size"] <= 128
                    hit = valid and normalize(r["answer"]) == normalize(keys[j])
                    miss = valid and normalize(r["answer"]) == normalize(keys[1 - j])
                    for key, x in zip(
                        (
                            "exact",
                            "companion",
                            "limit",
                            "stop",
                            "eligible",
                            "clear",
                            "steps",
                        ),
                        (hit, miss, r["size"] > 128, ended, valid, clear, r["steps"]),
                        strict=True,
                    ):
                        assert g[key] == x
                        tally[face, key] += int(x)
                    paired.append(int(hit))
                counts.append(paired)
            hits.append(counts)
        result = report["scores"][a][kind]
        assert all(tally[f, k] == result[f][k] for f, k in tally)
        m = np.array(hits, dtype=int)
        for col, h in enumerate(("fixed_cells", "proportional")):
            assert result[h]["paired"] == m[:, :, col].prod(1).sum()
        both = m.prod(2)
        assert result["both"] == both.sum() and result["article"] == both.prod(1).sum()
        return {
            "fixed_cells": m[:, :, 0],
            "proportional": m[:, :, 1],
            "both": both,
            "article": both.prod(1)[:, None],
        }

    draws = np.random.default_rng(1200795).integers(n, size=(10000, n))
    hist = np.array([np.bincount(line, minlength=n) for line in draws])
    checks = 0
    for a in ("original", "mean", "plane", "affinity"):
        raw = measure(a, "raw")
        flow = measure(a, "flow")
        if a == "original":
            baseline = {k: flow[k] - raw[k] for k in raw}
        for k, x in flow.items():
            difference = x - raw[k]
            rec = report["contrasts"][a][k]
            assert rec["gain"] == int((difference == 1).sum()) and rec["loss"] == int(
                (difference == -1).sum()
            )
            for v, f in [
                (difference, rec),
                (difference - baseline[k], rec["interaction"]),
            ]:
                sample = (hist @ v.sum(1)) / v.size
                actual = np.percentile(sample, [2.5, 97.5])
                np.testing.assert_allclose(
                    [v.mean(), *actual],
                    [f["delta"], f["lower"], f["upper"]],
                    rtol=0,
                    atol=2e-14,
                )
                checks += 1
        for z, face in enumerate(["fixed_cells", "proportional"]):
            for field, count in report["movement"][a][face].items():
                key = "visible" if field == "ink" else field
                assert count == sum(
                    answers[a, "flow", i][key] != answers[a, "raw", i][key]
                    for i in range(z, n * 4, 2)
                )
    assert report["replicated"] == (
        report["contrasts"]["original"]["fixed_cells"]["lower"] > 0
    )
    return checks


def main(pin):
    t = s.begin("recount")
    report = s.read("result", pin)
    meta, raw = seal.restore(report["sealed"], True)
    _, _, targets, *_ = twin.inputs(meta["twin"])
    outcomes = list(c.consume(grade.LEDGER, report["ledger"]))
    checks = verify(report, raw, outcomes, targets)
    assert checks == 32 and len(raw) == 3072 and len(targets) == 96
    b = report["bindings"] | s.bind(s.R / "recount.py", s.path("result"))
    s.publish(
        "recount",
        t,
        b,
        result=pin,
        passed=True,
        replies=len(raw),
        intervals=checks,
        articles=len(targets),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
