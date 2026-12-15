"""Replay phase certificates, answer returns and baseline positions without labels."""

from collections import Counter
from hashlib import sha256
import sys
from time import perf_counter
from zipfile import ZipFile
import numpy as np
from research import emit_stream_lanes as run
from research.stream_legend import sha, write
from research.emit_stream_inline import cpu, receipt

AUDIT = run.HOME / "audit.json"


def verify(grid, source, record, z, used):
    n = len(source)
    assert grid.shape == (4, sum(min(96, n - i) for i in range(n))) and np.isfinite(grid).all()
    # Derive probabilities by explicitly centering at the best interval of each phase.
    values = grid.astype("f8")
    centered = values - values.max(axis=1, keepdims=True)
    mass = np.exp(centered)
    mass /= mass.sum(axis=1, keepdims=True)
    total = mass.mean(axis=0)
    assert abs(total.sum() - 1) < 1e-10
    winners = grid.argmax(1).tolist()
    details = record["details"]
    assert details["choices"] == winners and details["distinct"] == len(set(winners))
    third = mass[[0, 2, 1]].sum(0)
    index = int(third.argmax())
    lo = max(0.0, np.max(np.delete(third, index), initial=0.0))
    delta = third[index] - lo
    assert abs(delta - details["margin"]) < 1e-9
    sure = bool(delta > 1 + 1e-10)
    assert sure == details["certified"]
    if sure:
        assert index == details["pooled"]
    agree = details["pooled"] == int(total.argmax())
    error = total.max() - total[details["pooled"]]
    assert error < 1e-10
    valid = total > 0
    entropy = -total[valid] @ np.log2(total[valid])
    cells = mass[mass > 0]
    gap = entropy + cells @ np.log2(cells) / 4
    assert abs(gap - details["js_bits"]) < 1e-9 and 0 <= details["js_bits"] <= 2 + 1e-12
    starts = np.cumsum(np.minimum(96, np.arange(n, 0, -1)))
    for j, (saved, k, probs) in enumerate(
        zip(record["returns"], winners + [details["pooled"]], [*mass, total], strict=True)
    ):
        start = int(np.searchsorted(starts, k, side="right"))
        stop = start + int(k - (starts[start - 1] if start else 0)) + 1
        target = source.take(range(start, stop))
        assert (saved["left"], saved["right"]) == (start, stop) and saved["sha256"] == target.fingerprint
        assert abs(float(probs[k]) - saved["probability"]) < 1e-9
        assert run.prior.base.transfer.readback(source, saved) == target
        blob = run.prior.base.serialize(target)
        assert sha256(blob).hexdigest() == saved["rgba"] and z.read(saved["rgba"]) == blob
        used.add(saved["rgba"])
    return int(not agree), float(error), int(sure)


def main(pin):
    root = cpu()
    begin = perf_counter()
    if AUDIT.exists():
        raise ValueError("Audit exists")
    info, rows = run.frozen(pin)
    old, original = run.prior.recorded(info["bindings"]["previous"])
    maximum = 0.0
    used = set()
    count = Counter()
    with (run.DEST / run.FILES[0]).open("rb") as fp, ZipFile(run.DEST / run.FILES[2]) as z:
        for start in range(0, len(rows), run.prior.BATCH):
            batch = rows[start : start + run.prior.BATCH]
            for arm in run.ARMS:
                for row in batch:
                    rec = row["answers"][arm]
                    assert fp.tell() == rec["begin"]
                    fp.seek(4 * 4 * rec["span_count"], 1)
        assert not fp.read(1)
        for x, prev, (meta, q, p) in zip(rows, original, run.prior.requests(), strict=True):
            assert all(x[k] == prev[k] == v for k, v in meta.items())
            a = x["answers"]["more"]["returns"][0]
            b = prev["arms"]["more"]
            for k in ["left", "right", "rgba", "edges", "sha256"]:
                assert a[k] == b[k]
            for arm in run.ARMS:
                r = x["answers"][arm]
                fp.seek(r["begin"])
                payload = fp.read(r["span_count"] * 4 * 4)
                assert sha256(payload).hexdigest() == r["signature"]
                values = np.frombuffer(payload, dtype="<f4").reshape(4, -1)
                mismatch, gap, safe = verify(values, p, r, z, used)
                count.update(decisions=5, normalization_order=mismatch, certified=safe)
                maximum = max(maximum, gap)
        assert len(used) == info["stored"] and used == set(z.namelist())
    assert count["decisions"] == info["choices"]
    cost = receipt(root, begin)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        AUDIT,
        dict(
            freeze=pin,
            previous=info["bindings"]["previous"],
            program=sha(__file__),
            measured=dict(count),
            max_probability_difference=maximum,
            pictures=len(used),
            baseline=len(original),
            cost=cost,
        ),
    )
    print(sha(AUDIT), dict(count), cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
