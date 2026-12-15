"""Count answer lengths at the actual training interface, without reading any text."""

import json
import numpy as np
from pathlib import Path
from hashlib import sha256
from research import train_stream_horizon as train
from research.stream_legend import sha, read


def main():
    assert __debug__
    fit = train.PUBLIC / "fit.json"
    assert sha(fit) == "08733ba4c2fb6352ee74c691754ae6bd6d009642e8b6ad1038d1601308304cc4"
    plan = train.plan
    schedule = read(plan.REPORT)
    inputs = [plan.pairs.old.DIR, plan.STORE]
    rosters = [np.fromfile(s / "roster", plan.INDEX) for s in inputs]
    labels = [np.fromfile(s / "positions", "<u4") for s in inputs]
    order, summary = plan.order(*rosters)
    assert summary == schedule["curriculum"]
    counts = {}
    for k in sorted({r[0] for r in order}):
        zh = k != "en"
        ids = np.concatenate([r[3] for r in order if r[0] == k])
        rows = rosters[zh][train.previous.interleave(ids) if zh else ids]
        assert len(rows) == summary["total"][k] and rows["count"].min() > 0
        widths = []
        for i in range(int(rows["count"].max())):
            take = rows[rows["count"] > i]
            site = labels[zh][take["start"] + i]
            width = site % 96 + 1
            assert (site // 96 + width <= take["page"]).all()
            widths.append(width)
        w = np.concatenate(widths)
        assert len(w) == int(rows["count"].sum())
        counts[k] = dict(
            requests=len(rows),
            unique=int(len(np.unique(ids))),
            address_presentations=len(w),
            maximum=int(w.max()),
            above_64=int((w > 64).sum()),
            at_96=int((w == 96).sum()),
            above_96=int((w > 96).sum()),
            histogram=np.bincount(w, minlength=97).tolist(),
        )
    sums = (
        sum(i["requests"] for i in counts.values()),
        sum(i["address_presentations"] for i in counts.values()),
    )
    history = read(fit)["history"]
    observed = tuple(sum(row[k] for row in history) for k in ("questions", "sites"))
    assert sums == observed
    doc = dict(
        script=sha256(Path(__file__).read_bytes()).hexdigest(),
        fit=sha(fit),
        schedule=sha(plan.REPORT),
        order=summary["total"],
        presentations=sums[0],
        addresses=sums[1],
        materials=[{k: sha(s / k) for k in ("roster", "positions")} for s in inputs],
        groups=counts,
    )
    with (train.PUBLIC / "widths.json").open("x") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
        f.write("\n")
    print(sums, {k: {a: b for a, b in v.items() if a != "histogram"} for k, v in counts.items()})


if __name__ == "__main__":
    main()
