"""Replay admission from the publisher, archived blocks and paired decisions."""

from collections import Counter
from math import isclose
import re
import sys

import numpy as np
from . import study as s, source
from .study import c


def plain(t):
    return re.sub(r"\s+", "", t or "")


def raw_blocks(closed):
    read = s.read("reading", closed["reading"])
    assert read["chosen"] == closed["chosen"]
    compact = iter(c.consume(s.LEDGER, closed["ledger"]))
    rows = []
    for part in read["parts"]:
        p = s.W / "chunks" / f"{len(rows):05d}"
        assert part["start"] == len(rows) and part == c.read(p / "ready.json")
        c.check(p / "pictures.zip", part["pictures"])
        block = list(c.consume(p / "calls.gz", part["rows"]))
        assert len(block) == part["count"]
        for x in block:
            y = next(compact)
            assert all(x[k] == val for k, val in y.items())
            if y["arm"] == "text":
                assert (x["ids"][-1] in read["decoder"]) == (y["stop"] == "eos")
            else:
                assert x["report"]["text"] == y["answer"]
                assert x["report"]["stop"] == y["stop"]
            rows.append(y)
    assert next(compact, None) is None and len(rows) == closed["calls"]
    return rows


def verify_sources(pages):
    sets = {k: source.corpus(k + "-test") for k in s.GENRES}
    labels = {}
    for pos, p in enumerate(pages):
        para, qa, key = sets[p["genre"]][p["ordinal"]]
        assert c.digest(key) == p["key"] and " ".join(para) == p["passage"]
        for j, q in enumerate(p["prompts"]):
            ref = qa[q["index"]]
            assert q["question"] == ref["question"] and ref["answer"] in p["passage"]
            labels[pos, j] = plain(ref["answer"])
        assert labels[pos, 0] != labels[pos, 1]
    return labels


def stats(A, B, indices, norm, ref):
    gap = np.subtract(A, B, dtype=np.int64)
    assert (
        int((gap > 0).sum()) == ref["gains"] and int((gap < 0).sum()) == ref["losses"]
    )
    scaled = gap[indices].sum(axis=1)
    lo, hi = np.quantile(scaled, (0.025, 0.975)) / (len(A) * norm)
    for k, v in zip(("lo", "hi", "delta"), (lo, hi, sum(gap) / (len(A) * norm))):
        assert abs(ref[k] - v) < 1e-12
    return lo > 0


def inspect(data, labels, who, report, subset):
    n = len(subset)
    assert report["documents"] == n
    if not n:
        return 0
    idx = np.random.Generator(np.random.PCG64(1261229)).choice(
        n, size=(10000, n), replace=True
    )
    ref = report["paired"]

    def answers(name, face, meta, kind="normal"):
        right = []
        counts = Counter()
        warm = []
        for i in subset:
            picks = []
            ok = []
            for j in (0, 1):
                r = data[i, j, name, face, kind]
                word = plain(r["answer"])
                stopped = r["stop"] in (
                    {"close", "stop"} if face != "typed" else {"eos"}
                )
                picks.append(word)
                ok.append(int(bool(stopped and r["clear"] and word == labels[i, j])))
                warm.append(r["seconds"])
                counts.update(
                    dict(
                        incomplete=int(not stopped),
                        cap=int(r["stop"] == "cap"),
                        unclear_or_blank=int(not r["clear"]),
                        questions=1,
                        positions=r["positions"],
                        steps=r["steps"],
                    )
                )
            counts["repeated"] += bool(picks[0]) and picks[0] == picks[1]
            right.append(ok)
        m = np.asarray(right)
        assert meta["hit"] == m.sum() and meta["both"] == np.all(m, axis=1).sum()
        assert all(meta[k] == v for k, v in counts.items())
        assert isclose(meta["seconds"], sum(warm)) and meta["first_s"] == warm[0]
        assert isclose(meta["median_after_first_s"], np.quantile(warm[1:], 0.5))
        return m

    typed = answers("text", "typed", report["typed"]).min(axis=1)
    joint = {}
    per_print = {}
    for arm in {"original", "plane", who}:
        entry = report["visual"][arm]
        for face in ("fixed_cells", "proportional"):
            per_print[arm, face] = answers(arm, face, entry[face])
        both = np.minimum(per_print[arm, "fixed_cells"], per_print[arm, "proportional"])
        assert both.sum() == entry["same_question_both_prints"]
        joint[arm] = both.min(axis=1)
        assert joint[arm].sum() == entry["all_four"]
    check = dict(
        size=n >= 32,
        proportional_pairs=bool(
            per_print[who, "proportional"].min(axis=1).sum() * 4 >= n
        ),
    )
    for arm in ("plane", "original"):
        positive = stats(joint[who], joint[arm], idx, 1, ref["all_four_vs_" + arm])
        if arm == "original":
            check["gain"] = bool(positive)
    for face in ("fixed_cells", "proportional"):
        y = per_print[who, face]
        stats(y.min(axis=1), typed, idx, 1, ref["both_vs_text_" + face])
        for erased in ("no_question", "no_passage"):
            k = erased + "_" + face
            z = answers(who, face, report["erased"][k], erased)
            check[k + "_hits"] = bool(z.sum() * 4 <= n)
            check[k + "_lower"] = bool(
                stats(y.sum(axis=1), z.sum(axis=1), idx, 2, ref[k])
            )
    assert report["checks"] == check
    assert report["passes_all"] == all(check.values()) and len(ref) == 8
    return len(ref)


def main(pin):
    started = s.begin("recount")
    result = s.read("result", pin)
    close = s.read("sealed", result["sealed"])
    assert (
        not close["labels_read"]
        and close["verified"]
        and close["ledger"] == result["ledger"]
    )
    spec = s.read("reservation", close["reservation"])
    pages = list(c.consume(s.PAGES, spec["files"][s.PAGES.name]))
    n = len(pages)
    assert n == result["documents"] == close["documents"]
    rows = raw_blocks(close)
    labels = verify_sources(pages)
    data = {(r["i"], r["q"], r["arm"], r["face"], r["view"]): r for r in rows}
    who = close["chosen"]
    assert result["chosen"] == who and who in ("plane", "mean", "tilt")
    assert len(data) == len(rows) == n * (18 if who == "plane" else 22)
    assert result["seed"] == 1261229 and result["draws"] == 10000
    intervals = inspect(data, labels, who, result["total"], list(range(n)))
    for g in ("d", "m"):
        intervals += inspect(
            data,
            labels,
            who,
            result["genres"][g],
            [i for i, p in enumerate(pages) if p["genre"] == g],
        )
    assert (
        result["primary"] == (n >= 32)
        and result["passed"] == result["total"]["passes_all"]
    )
    s.publish(
        "recount",
        started,
        result["bindings"] | s.bind(s.path("result"), s.R / "recount.py"),
        verified=True,
        passed=result["passed"],
        reader=who,
        questions=len(labels),
        documents=n,
        outputs=len(rows),
        intervals=intervals,
        result=pin,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
