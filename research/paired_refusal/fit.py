"""Fit a monotone refusal policy without opening an evaluation outcome."""

from hashlib import sha256
import sys
import numpy as np
from equisymbol import responsive_page as live
from research.reading_windows import build
from . import policy, study as s
from .study import c, orig


def cached():
    cal = orig.read("calibration", s.CAL)
    assert cal["verified"]
    original, paths = live.assets(
        orig.file(cal, "page.json"), cal["files"]["page.json"]
    )
    assert (
        original["fit"] == cal["fits"]["page"]
        and original["cuts"] == cal["scales"]["page"]["cuts"]
    )
    return cal, original


def partitions(cal):
    table = np.load(orig.file(cal, "page-table.npy"), allow_pickle=False)
    assert table.shape == (4195, 5) and np.isfinite(table).all()
    source = orig.read("course", cal["course"])
    cohort = orig.articles.read("course", source["articles"])
    c.verify(cohort["files"])
    packs, held = build.filtered()
    rows = packs["calibrate"]
    assert held == cohort["unavailable"]
    roster = sha256()
    for a in rows:
        roster.update(a["id"].encode())
    assert (
        roster.hexdigest()
        == cohort["source_order"]["calibrate"]
        == source["partitions"]["calibrate"]["digest"]
    )
    with np.load(orig.file(source, "calibrate.npz"), allow_pickle=False) as data:
        assert np.array_equal(data["absent"], table[:, 3])
    blocks = [[], []]
    for item, (v, script, hit, no, truth) in zip(rows, table, strict=True):
        assert script in (0, 1) and hit in (0, 1)
        assert (
            item["absent"] == no and orig.articles.LANG.index(item["language"]) == truth
        )
        blocks[int(script)].append(
            policy.Proposal(item["passage"], float(v), bool(hit), bool(no))
        )
    return blocks


def main(plan, calibration):
    assert plan == s.PLAN and calibration == s.CAL
    t, b = s.begin(
        "fit", s.R / "fit.py", orig.R / "course.py", "research/reading_windows/build.py"
    )
    cal, original = cached()
    blocks = partitions(cal)
    summaries = []
    curves = []
    for j, (rows, floor) in enumerate(zip(blocks, original["cuts"], strict=True)):
        summary, curve = policy.fit(rows, floor)
        assert policy.verify(rows, summary, curve)
        assert summary["cutoff"] >= floor
        summaries.append(summary)
        curves.extend([j, u, v.numerator, v.denominator] for u, v in curve)
    cuts = [x["cutoff"] for x in summaries]
    updated = dict(original, cuts=cuts)
    files = {
        "reader.json": c.save(s.W / "reader.json", updated),
        "sweep.gz": c.rows(s.W / "sweep.gz", curves),
    }
    assert live.assets(s.W / "reader.json", files["reader.json"])[0] == updated
    print(summaries, flush=True)
    s.finish(
        "fit",
        t,
        b,
        verified=True,
        files=files,
        calibration=calibration,
        cuts=cuts,
        summary=summaries,
        original=cal["files"]["page.json"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
