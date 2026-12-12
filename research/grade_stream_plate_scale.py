"""Matched scores after both complete scale proposals have been preserved."""

import sys
import time
import numpy as np

from research.emit_stream_plate_scale import restore, OUT, TEMP, PANELS, save_rows
from research.grade_stream_rubbing_camera import (
    rows,
    images,
    prove,
    hits,
    micro,
    cpu,
    receipt,
    REPORT,
    LEDGER,
    load_rows,
    verify,
    write,
    sha,
)
from research.stream_rubbing_baselines import boxes
from research.stream_localization import overlap

SEED = 20270124
RESULT = OUT / "result.json"


def difference(a, b):
    if not np.array_equal(a[:, 0], b[:, 0]):
        raise ValueError("wrong row weights")
    rng = np.random.Generator(np.random.PCG64(SEED))

    def f(n):
        return (2 * n[..., 2]) / np.maximum(1, n[..., 0] + n[..., 1])

    boot = []
    for i in range(50):
        p = rng.integers(0, len(a), (200, len(a)))
        boot.append(f(a[p].sum(1)) - f(b[p].sum(1)))
    return dict(
        gain=float(f(a.sum(0)) - f(b.sum(0))),
        ci=np.quantile(np.concatenate(boot), [0.025, 0.975]).tolist(),
    )


def study(info, k, data, old):
    ids = []
    for j, ((row, im), t, r, prev) in enumerate(
        zip(images(info, k), rows(info, k, "reference"), data, old, strict=True)
    ):
        assert row["piece"] == t["piece"] == prev["piece"]
        prove(r, row, im)
        matched = hits(t, r["camera"])
        matrix = overlap(boxes(t), [v["box"] for v in r["camera"]["rects"]])
        sat = matrix.max(1, initial=0)
        area = np.array([max(x1 - x0, y1 - y0) / max(im.size) for x0, y0, x1, y1 in boxes(t)])
        hit = np.zeros(len(area), bool)
        hit[[m[0] for m in matched["edges"]]] = True

        def count(b):
            return [int(b.sum()), int(hit[b].sum()), int((~hit[b] & (sat[b] < 0.3)).sum())]

        ids.append(
            dict(
                part=k,
                piece=t["piece"],
                camera=matched,
                admitted=r["admitted"],
                detail=r["detail"],
                small=count(area < 0.05),
                large=count(area >= 0.05),
            )
        )
    now = {key: np.asarray([v["camera"][key] for v in ids]) for key in ("loose", "primary", "tight")}
    before = {
        key: np.asarray([v["arms"][key]["primary"] for v in old])
        for key in ("camera", "clay", "contrast")
    }
    t = now["primary"]
    previous = before["camera"]
    gains = {key: difference(t, value) for key, value in before.items()}
    q = t[:, 0] >= 3
    yes = np.asarray([v["admitted"] for v in data])
    fraction = float(yes[q].mean())
    qualified = (
        micro(t)["f1"] >= 0.65
        and fraction >= 0.7
        and all(gains[typ]["ci"][0] > 0 for typ in ("clay", "contrast"))
    )
    flagged = np.array([r["detail"] for r in ids])
    assert np.array_equal(t[~flagged], previous[~flagged])
    return dict(
        matched={k: micro(v) for k, v in now.items()},
        previous=micro(previous),
        changes=gains,
        original_criterion=qualified,
        triggered=int(flagged.sum()),
        n=len(ids),
        accepted=int(yes.sum()),
        rate=fraction,
        changed_support=int(np.count_nonzero(t[:, 2] != previous[:, 2])),
        proposed_seconds=sum(r["seconds"] for r in data),
        triggered_previous=micro(previous[flagged]),
        triggered_current=micro(t[flagged]),
        length={name: np.asarray([v[name] for v in ids]).sum(0).tolist() for name in ("small", "large")},
    ), ids


def main(pin):
    start = time.perf_counter()
    cg = cpu()
    if RESULT.exists():
        raise FileExistsError("preserved")
    prev = verify(REPORT, "f917f9fda5434b095eca9080d74de161da9f7f8f9b5ce0e68b187e74805f7551")
    info, records, _ = restore(pin)
    answer = list(load_rows(LEDGER, prev["ledger"]))
    output = {}
    details = []
    for part in PANELS:
        output[part], entries = study(
            info, part, records[part], [v for v in answer if v["part"] == part]
        )
        assert output[part]["previous"] == prev["parts"][part]["results"]["camera"]["primary"]
        details.extend(entries)
        print(part, output[part]["matched"]["primary"], output[part]["changes"], flush=True)
    improves = (
        output["heji"]["changes"]["camera"]["ci"][0] > -0.02
        and output["huadong"]["changes"]["camera"]["ci"][0] > 0
    )
    write(
        RESULT,
        dict(
            freeze=pin,
            old=sha(REPORT),
            scorer=sha(__file__),
            seed=SEED,
            draws=10000,
            parts=output,
            improves=improves,
            eligible_for_material_test=improves
            and all(v["original_criterion"] for v in output.values()),
            rows=save_rows(TEMP / "grades.jsonl.gz", details),
            cost=receipt(cg, start),
        ),
    )
    print(sha(RESULT))


if __name__ == "__main__":
    main(*sys.argv[1:])
