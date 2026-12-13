"""Independently compute development quantiles, decision blocks and matched precision."""

from collections import Counter, defaultdict
import sys
import time
import numpy as np

from research import score_stream_nom_confidence as grade
from research import recount_stream_nom_reader as reference
from research.calibrate_stream_nom_confidence import DATA, DEV, read, write, sha, load_rows
from research.score_stream_nom_confidence import cal, parent, cpu, receipt

OUT = cal.PUBLIC / "verification.json"


def limits(public, alphabet):
    assert sha(DEV) == public["material"]
    raw = list(load_rows(DATA, read(DEV)["source"]))
    score = []
    marks = []
    for page in raw:
        for s, g, j, x in zip(page["first"], page["margin"], page["rows"], page["gold"], strict=True):
            h = len(x or "") == 1 and ord(x) > 0xFFFF
            y = x == alphabet[j]
            marks.append((x is not None, y, h, y and h))
            score.append(s + g + g)
    score = np.array(score, dtype=np.float64)
    ranks = np.argsort(-score, kind="stable")
    last = np.append(np.diff(score[ranks]) != 0, True)
    n, y, h, z = np.asarray(marks, dtype=np.int64)[ranks, :].cumsum(axis=0).T
    assert y[-1] == 3661 and n[-1] == 4580
    observed = {}
    for target in range(95, 100):
        k = "primary" if target == 97 else f"aligned{target}"
        valid = last & (n > 0) & (100 * y >= target * n)
        if target == 97:
            valid &= (h > 0) & (z * 100 >= h * 91) & (2 * z >= z[-1])
        idx = np.flatnonzero(valid)
        observed[k] = None if not len(idx) else float(score[ranks[idx[-1]]])
        if len(idx):
            a = idx[-1]
            t = public["dev"][k]
            assert (a + 1, a + 1 - n[a], y[a], h[a], z[a]) == tuple(
                t[key]
                for key in (
                    "named",
                    "unmatched_named",
                    "right",
                    "supplementary_named",
                    "supplementary_right",
                )
            )
    assert observed == public["choices"]
    return observed


def verify(pin):
    then = time.perf_counter()
    group = cpu()
    if not __debug__ or sha(grade.RESULT) != pin or OUT.exists():
        raise ValueError("need actual result")
    r = read(grade.RESULT)
    assert (
        r["script"] == sha(grade.__file__)
        and sha(cal.SEAL) == r["freeze"]
        and sha(parent.REPLAY) == r["prior"]
    )
    d = read(cal.SEAL)
    assert sha(cal.CHOSEN) == d["choice"] and sha(cal.prev.SEAL) == d["source"]
    old = read(cal.prev.SEAL)
    alphabet = cal.prev.data.inventory(old["bindings"]["bank"])[1]
    policy = read(cal.CHOSEN)
    thresholds = limits(policy, alphabet)
    assert policy["validation"] == old["validation"] and d["observations"] == old["emissions"]
    prediction = load_rows(cal.prev.LEDGER, d["observations"])
    output = load_rows(cal.DISPLAY, d["decisions"])
    archive = read(parent.report.RESULT)
    assert (
        sha(parent.report.RESULT) == read(parent.REPLAY)["result"] and archive["freeze"] == d["source"]
    )
    before = load_rows(parent.report.LEDGER, archive["ledger"])
    corpus = parent.fixed.corpus
    roster = corpus.certify(parent.fixed.INVENTORY)["assignment"]
    records = [
        (meta, p["chars"])
        for meta, p in zip(roster, corpus.rows(["chars"]), strict=True)
        if meta["split"] == "test" and meta["row"] == meta["original"]
    ]
    groups = defaultdict(lambda: defaultdict(Counter))
    totals = defaultdict(Counter)
    for (m, cells), source, mask, log in zip(records, prediction, output, before, strict=True):
        assert m["source"] == source["source"] == mask["source"] == log["source"]
        assert source["visual"] == mask["visual"] and mask["group"] == source["group"] == m["group"]
        arm = source["arms"]["trained"]
        assert mask["address"] == arm["address"]
        reference.reproduce(arm, alphabet)
        pairs = reference.aligned(cells, source["rect"], log["links"])
        x = np.array(arm["first"]) + np.ldexp(np.array(arm["margin"]), 1)
        decisions = {
            k: (x >= t).tolist() if t is not None else [False] * len(x) for k, t in thresholds.items()
        }
        assert decisions == mask["shown"]
        decisions.update(forced=[True] * len(x), previous=arm["mask"])
        for k, show in decisions.items():
            z = reference.reading(cells, arm["text"], show, pairs)
            z["all_named"] = sum(show[i] for i in pairs.values())
            z["unmatched_named"] = sum(show) - z["all_named"]
            groups[m["group"]][k].update(z)
            totals[k].update(z)
    assert groups == r["groups"] and totals == r["totals"] and len(groups) == 4
    z = totals["primary"]
    crit = dict(
        all=z["all_right"] / z["assigned"] >= 0.9,
        supplementary=z["high_right"] / z["high_named"] >= 0.9,
        retained=z["high_right"] / totals["forced"]["high_right"] >= 0.5,
    )
    assert crit == r["conditions"] and all(crit.values()) == r["eligible"]
    write(
        OUT,
        dict(
            result=pin,
            freeze=r["freeze"],
            prior=r["prior"],
            script=sha(__file__),
            choice=d["choice"],
            threshold=thresholds["primary"],
            pages=z["pages"],
            crops=z["emitted"],
            settings=len(totals),
            groups=len(groups),
            authorized=all(crit.values()),
            cost=receipt(group, then),
        ),
    )
    print(sha(OUT), crit, flush=True)


if __name__ == "__main__":
    verify(sys.argv[1])
