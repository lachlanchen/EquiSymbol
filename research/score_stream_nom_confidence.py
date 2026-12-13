"""Count the cost of every disclosure, including predictions without a reference box."""

from collections import Counter, defaultdict
import sys
import time

from research import calibrate_stream_nom_confidence as cal
from research import recount_stream_nom_adaptation as parent
from research.grade_stream_nom_adaptation import scoring
from research.calibrate_stream_nom_confidence import cpu, receipt, read, write, sha, load_rows

RESULT = cal.PUBLIC / "result.json"
KEYS = ("forced", "previous", *cal.MODES)


def inputs(pin, prior):
    if not __debug__ or sha(cal.SEAL) != pin or sha(parent.REPLAY) != prior:
        raise ValueError("unverified release")
    proof = read(parent.REPLAY)
    doc = read(cal.SEAL)
    selected = cal.selection(doc["choice"])
    assert (
        sha(parent.report.RESULT) == proof["result"]
        and proof["source"] == doc["source"]
        and proof["prefer"]
    )
    base = read(parent.report.RESULT)
    release, _, obs, _, control = cal.prev.verify(doc["source"])
    assert (
        release["emissions"] == doc["observations"] and selected["validation"] == release["validation"]
    )
    masks = list(load_rows(cal.DISPLAY, doc["decisions"]))
    assert len(masks) == doc["pages"] == 112 and doc["crops"] == release["crops"] == 22134
    if list(cal.records(obs, selected["choices"])) != masks:
        raise ValueError("wrong display masks")
    return base, release, obs, control, masks


def decision(forced, kept):
    return dict(
        all=kept["assigned"] > 0 and 10 * kept["all_right"] >= 9 * kept["assigned"],
        supplementary=kept["high_named"] > 0 and 10 * kept["high_right"] >= 9 * kept["high_named"],
        retained=2 * kept["high_right"] >= forced["high_right"],
    )


def score(pin, prior):
    then = time.perf_counter()
    cg = cpu()
    if RESULT.exists():
        raise FileExistsError(RESULT)
    base, release, obs, control, masks = inputs(pin, prior)
    _, test, _, _ = scoring.cohort(release["control"])
    totals = {k: Counter() for k in KEYS}
    groups = defaultdict(lambda: {k: Counter() for k in KEYS})
    for (reference, chars), old, new, m in zip(test, control, obs, masks, strict=True):
        assert reference == old and old["source"] == new["source"] == m["source"]
        gold = [c["text"] or "" for c in chars]
        links = scoring.overlap.measure(
            scoring.overlap.xyxy([c["bbox_px"] for c in chars]), new["rect"]
        )["chain"]
        tag = [("all", "high") if len(v) == 1 and ord(v) > 65535 else ("all",) for v in gold]
        pred = new["arms"]["trained"]
        options = dict(forced=[True] * len(pred["text"]), previous=pred["mask"], **m["shown"])
        assert set(options) == set(KEYS)
        for name, show in options.items():
            z = scoring.measure(gold, pred["text"], show, dict(links), tag)
            z["unmatched_named"] = z["assigned"] - z["all_named"]
            totals[name].update(z)
            groups[new["group"]][name].update(z)
    for a, b in [("forced", "trained"), ("previous", "selective")]:
        assert all(
            value == base["totals"][b][k] for k, value in totals[a].items() if k != "unmatched_named"
        )
    gates = decision(totals["forced"], totals["primary"])
    doc = dict(
        freeze=pin,
        prior=prior,
        script=sha("research/score_stream_nom_confidence.py"),
        totals=totals,
        groups=groups,
        conditions=gates,
        eligible=all(gates.values()),
        cost=receipt(cg, then),
    )
    write(RESULT, doc)
    print(sha(RESULT), gates, totals["primary"])


if __name__ == "__main__":
    score(*sys.argv[1:])
