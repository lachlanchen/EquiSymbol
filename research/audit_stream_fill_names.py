"""Audit the names suggested from saved stamps, including confident mistakes."""

import sys
from time import perf_counter
import unicodedata

import numpy as np

from research import replay_stream_page_fill as study, emit_stream_page_fill as output
from research import reserve_stream_page_fill as data
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write

HOME = data.PUB / "readback"
PLAN = "8a9515fc804e048442ccd38de5773741483eb6aeebc0cb8a5a3458c31d181532"
OUT = HOME / "result.json"
CUTS = (0.0, 0.5, 0.8, 0.95, 0.99)
LENGTHS = np.asarray(data.STEPS)
START = np.cumsum(LENGTHS) - LENGTHS
SITES = np.repeat(LENGTHS, LENGTHS)


def table(conf, ok):
    """For gaps the score is the weakest letter, not a joint probability."""
    if conf.shape != ok.shape or not np.logical_and(conf >= 0, conf <= 1).all() or ok.dtype != bool:
        raise ValueError("Invalid scores or votes")
    bins = {}
    for t in CUTS:
        keep = conf >= t
        n = int(keep.sum())
        right = int(ok[keep].sum())
        bins[str(round(100 * t))] = dict(
            offered=n,
            declined=ok.size - n,
            correct=right,
            incorrect=n - right,
            fraction=n / ok.size if ok.size else None,
            accuracy=right / n if n else None,
            mean=float(conf[keep].mean()) if n else None,
        )
    return dict(total=ok.size, levels=bins)


def site_calibration(conf, ok):
    band = np.minimum(9, (conf * 10).astype(int))
    out = []
    for j in range(10):
        where = band == j
        pred = float(conf[where].sum())
        n = int(where.sum())
        hits = int(ok[where].sum())
        out.append(
            dict(
                bin=j,
                total=n,
                correct=hits,
                total_score=pred,
                mean=pred / n if n else None,
                rate=hits / n if n else None,
            )
        )
    assert sum(x["total"] for x in out) == ok.size
    return dict(
        bins=out,
        ece=sum(abs(x["correct"] - x["total_score"]) for x in out) / ok.size if ok.size else None,
    )


def subgroups(sc, yes, groups):
    return {name: table(sc[where], yes[where]) for name, where in groups.items()}


def pair(x, y):
    if x.shape != y.shape or x.dtype != bool or y.dtype != bool:
        raise ValueError("Pair mismatch")
    return dict(
        n=x.size,
        first=int(x.sum()),
        second=int(y.sum()),
        both=int((x & y).sum()),
        only_first=int((x & ~y).sum()),
        only_second=int((y & ~x).sum()),
        neither=int((~x & ~y).sum()),
        first_minus_second=(int(x.sum()) - int(y.sum())) / x.size,
    )


def gaps(values, op):
    if values.ndim != 2 or values.shape[1] != SITES.size:
        raise ValueError("Wrong number of gap sites")
    return op.reduceat(values, START, axis=1)


def evaluate(base, refs, rowlist, original, script):
    truth = np.array([list(map(ord, q["answer"])) for q in refs])
    assert truth.shape == (len(rowlist), SITES.size)
    letters, npindex = script
    categories = {c: (npindex == v) for c, v in letters.items()}
    tracking = {}
    pairs = {}
    checks = {}
    report = {}
    for j, name in enumerate(output.ARMS):
        calls = [r["calls"][name] for r in rowlist]
        ids = np.array([c["scalar"] for c in calls])
        right = ids == truth
        logs = np.array([c["logp"] for c in calls])
        assert logs.shape == ids.shape == truth.shape and np.isfinite(logs).all() and logs.max() <= 0
        p = np.exp(logs)
        lowest = gaps(p, np.minimum)
        joint = gaps(right, np.logical_and)
        expect = original["pooled"]["methods"][name]
        assert np.array_equal(right, np.asarray(base["individual"])[:, j])
        assert np.array_equal(joint, np.asarray(base["whole"])[:, j])
        assert int(right.sum()) == expect["characters"] and int(joint.sum()) == expect["whole"]
        assert int(joint.all(1).sum()) == expect["perfect"]
        for corpus, collection in original["collections"].items():
            use = np.array([r["corpus"] == corpus for r in rowlist])
            rc = collection["methods"][name]
            assert int(right[use].sum()) == rc["characters"] and int(joint[use].sum()) == rc["whole"]
            assert use.sum() == collection["paragraphs"]
            checks.setdefault(corpus, int(use.sum()))
        tracking[name] = (ids, right, p, joint, lowest)
        entry = report[name] = dict(
            sites=table(p, right), gaps=table(lowest, joint), calibration=site_calibration(p, right)
        )
        if name in ("hidden", "visible"):
            entry.update(
                by_reference=subgroups(p, right, categories),
                by_site_length={
                    str(k): table(p[:, SITES == k], right[:, SITES == k]) for k in np.unique(SITES)
                },
                by_gap_length={
                    str(k): table(lowest[:, LENGTHS == k], joint[:, LENGTHS == k])
                    for k in np.unique(LENGTHS)
                },
            )
    first = tracking["hidden"]
    second = tracking["visible"]
    for k in np.unique(LENGTHS):
        g = LENGTHS == k
        s = SITES == k
        pairs[str(k)] = dict(
            sites=pair(first[1][:, s], second[1][:, s]),
            gaps=pair(first[3][:, g], second[3][:, g]),
            gaps_correct_and_offered=pair(
                first[3][:, g] & (first[4][:, g] >= 0.8), second[3][:, g] & (second[4][:, g] >= 0.8)
            ),
        )
    return dict(collections=checks, methods=report, hidden_vs_visible=pairs), tracking


def common(a, b):
    same = gaps(a[0] == b[0], np.logical_and)
    offered = (a[4] >= 0.8) & (b[4] >= 0.8)
    agree = same & offered
    assert np.array_equal(a[3][same], b[3][same])
    return dict(
        total=same.size,
        offered_both=int(offered.sum()),
        agree=int(agree.sum()),
        disagree=int((offered & ~same).sum()),
        both_right=int((agree & a[3]).sum()),
        both_wrong=int((agree & ~a[3]).sum()),
        pairs=pair(a[3], b[3]),
    )


def group(c):
    kind = unicodedata.category(c)[0]
    if kind == "N":
        return 2
    if kind != "L":
        raise ValueError("Only letters or numbers expected")
    return int(0x3400 <= ord(c) <= 0x9FFF)


def run(pin):
    start = perf_counter()
    cg = cpu()
    if (
        OUT.exists()
        or not __debug__
        or sha(HOME / "design.md") != PLAN
        or not pin
        or sha(study.OUT) != pin
    ):
        raise ValueError("Require the original study and an unused destination")
    recorded = read(study.OUT)
    meta, roster, replies = output.validate(recorded["freeze"])
    assert recorded["roster"] == meta["bindings"]["roster"] and recorded["script"] == sha(study.SCRIPT)
    assert sha(study.RAW) == recorded["bins"] and sha(data.KEYS) == read(data.ROSTER)["references"]
    refs = read(data.KEYS)
    old = read(study.RAW)
    assert len(refs) == len(roster)
    for i, (r, s) in enumerate(zip(roster, refs, strict=True)):
        assert s["index"] == r["index"] == i
        assert data.h(s["answer"].encode()) == r["target"]
        assert s["answer"] == "".join(s["text"][j] for j in r["holes"]["standard"])
    script = (
        dict(other_letters=0, han=1, numbers=2),
        np.asarray([[group(c) for c in q["answer"]] for q in refs]),
    )
    result = {}
    tracking = {}
    for k, view in enumerate(data.VIEWS):
        rows = replies[k::2]
        for a, r in zip(rows, roster, strict=True):
            assert a["index"] == r["index"] and a["view"] == view
            a["corpus"] = r["source"]
        result[view], tracking[view] = evaluate(
            old[view], refs, rows, recorded["decisions"][view], script
        )
    shared = {
        method: common(tracking["standard"][method], tracking["composed"][method])
        for method in output.ARMS
    }
    cost = receipt(cg, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 600 and sha(study.OUT) == pin
    write(
        OUT,
        dict(
            design=PLAN,
            study=pin,
            code=sha("research/audit_stream_fill_names.py"),
            material=recorded["roster"],
            splits=result,
            paired=shared,
            cost=cost,
        ),
    )
    print("confirmed", sha(OUT), shared["hidden"], cost, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
