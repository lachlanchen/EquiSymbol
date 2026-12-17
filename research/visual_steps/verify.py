"""Batch size one. Confidence limits resample complete documents, keeping all paired runs."""

from collections import Counter
from hashlib import sha256
from statistics import median
from time import perf_counter
import sys
from zipfile import ZipFile
import numpy as np

from radial.stream_folio import Folio
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows
from . import measure, preflight, inputs as box
from .inputs import c

SEED = 618402
B = 10000


def drift(reference, other):
    result = {}
    for a, b in zip(reference["event"], other["event"]):
        for k in a.keys() & b.keys():
            result[k] = max(result.get(k, 0), abs(a[k] - b[k]))
    for a, b in zip(reference["reading"], other["reading"]):
        if a is not None and b is not None:
            result["reading"] = max(result.get("reading", 0), abs(a - b))
    return result


def compare(table, cases, frames):
    fixed = table[0, "ordinary"]
    outcomes = {}
    recorded = Counter()
    for (i, method), records in table.items():
        same = changed = same_events = 0
        high = {}
        differences = Counter()
        for source, row, reference in zip(cases, records, fixed, strict=True):
            assert row["case"] == source.identity()
            assert row["implementation"] == method and row["sweep"] == i
            record = row["fields"]
            assert set(record) == set(reference["fields"])
            mismatch = [k for k in record if record[k] != reference["fields"][k]]
            if row["frames"] != reference["frames"]:
                mismatch.append("frames")
            differences.update(mismatch)
            if not mismatch:
                same += 1
                same_events += len(record["action"])
                for k, v in drift(reference["scores"], row["scores"]).items():
                    high[k] = max(high.get(k, 0), v)
                changed += int(row["scores"] != reference["scores"])
            marks = tuple(s for x in row["frames"] for s in frames[x])
            assert len(marks) == len(record["places"])
            assert all(a.digest == b["emitted"] for a, b in zip(marks, record["places"], strict=True))
            assert Folio(marks).fingerprint == record["ink"]
            assert len(row["scores"]["event"]) == len(record["action"])
            if method == "ordinary":
                assert row["counts"] == {}
            else:
                recorded.update(row["counts"])
        outcomes[f"{method}-{i}"] = dict(
            checked=len(records),
            discrete=same,
            events=same_events,
            mismatch=dict(differences),
            numeric_change=changed,
            maximum_on_equal=high,
        )
    return outcomes, dict(recorded)


def summary(values):
    a = np.asarray(values)
    assert np.isfinite(a).all() and (a > 0).all()
    return dict(
        n=a.size, median=float(np.median(a)), p95=float(np.quantile(a, 0.95)), worst=float(a.max())
    )


def compare_time(cases, table, domain, draw):
    take = [j for j, c in enumerate(cases) if c.domain == domain]
    docs = {}
    for i in take:
        case = cases[i]
        docs.setdefault(case.group, {}).setdefault(case.document, []).append(i)
    by_method = {}
    selected = []
    lower = []
    for method in box.ORDER:
        calls = np.array([[x["elapsed"] for x in table[r, method]] for r in (1, 2, 3)], dtype=np.float64)
        assert calls.shape == (3, len(cases)) and (calls > 0).all()
        summary_by_group = {}
        totals = calls[:, take].sum(1)
        per_doc = []
        for group, values in sorted(docs.items()):
            idx = list(values.values())
            summary_by_group[group] = summary(calls[:, idx].ravel())
            per_doc.append(calls[:, idx].sum(-1))
        focus = calls[:, take]
        by_method[method] = dict(
            n=len(take),
            documents=sum(len(t) for t in docs.values()),
            passes=totals.tolist(),
            center=float(np.median(totals)),
            latency=summary(focus.ravel()),
            by_group=summary_by_group,
            by_view={
                v: summary(calls[:, [i for i in take if cases[i].view == v]].ravel())
                for v in sorted(set(cases[i].view for i in take))
            },
        )
        selected.append(per_doc)
    # Same bootstrap multiplicities for both implementations, all three passes and both printings.
    accum = np.zeros((2, B, 3))
    for a, b in zip(*selected, strict=True):
        n = a.shape[1]
        assert a.shape == b.shape
        sample = draw.integers(0, n, (B, n))
        for pos, actual in enumerate((a, b)):
            accum[pos] += actual[:, sample].sum(-1).T
    reference, captured = box.ORDER
    x, y = by_method[reference], by_method[captured]
    interval = np.quantile(np.median(accum[0], 1) / np.median(accum[1], 1), (0.025, 0.975)).tolist()
    for k, item in x["by_group"].items():
        lower.append(item["median"] > y["by_group"][k]["median"])
    return dict(
        calls=by_method,
        ratio=x["center"] / y["center"],
        interval=interval,
        lower_medians=all(lower),
        faster=all(lower) and interval[0] > 1.5,
    )


def difficult(cases, table):
    details = {}
    for key in ("outside", "lift", "short", "long"):
        ordinary = []
        recorded = []
        for r in (1, 2, 3):
            for a, b in zip(table[r, "ordinary"], table[r, "recorded"], strict=True):
                use = (
                    b["counts"].get(key, 0) > 0
                    if key in ("outside", "lift")
                    else (len(b["fields"]["action"]) >= 48) == (key == "long")
                )
                if use:
                    ordinary.append(a["elapsed"])
                    recorded.append(b["elapsed"])
        details[key] = dict(n=len(ordinary))
        if ordinary:
            details[key].update(ordinary=summary(ordinary), recorded=summary(recorded))
    return details


def main(stamp):
    start = perf_counter()
    root = c.src.bounds(8, False)
    if not stamp or not __debug__ or sha(box.CLOSURE) != stamp or box.RESULT.exists():
        raise ValueError("Require external pass closure")
    plan = read(box.CLOSURE)
    assert plan["binding"] == box.bind(preflight.__file__, measure.__file__)
    x = plan["approval"]
    assert x == box.authorize(x["preflight"], x["decision"], x["interface"])
    assert sha(measure.PIXELS) == plan["pictures"]
    cases = box.panel()
    raw = list(load_rows(box.REQUESTS, plan["records"]))
    assert len(raw) == 8 * len(cases) == 1536
    table = {}
    for i in range(4):
        for which in box.ORDER:
            table[i, which] = [r for r in raw if (r["sweep"], r["implementation"]) == (i, which)]
            assert len(table[i, which]) == len(cases)
    energy = {}
    ordered = [(i, k) for i in range(4) for k in (box.ORDER[::-1] if i == 2 else box.ORDER)]
    for (i, k), stats in zip(ordered, plan["passes"], strict=True):
        assert (i, k) == (stats["sweep"], stats["version"])
        assert sum(a["elapsed"] for a in table[i, k]) == stats["duration"]
        assert stats["joules"] == c.base.joules(*stats["energy"])
        if i > 0:
            energy.setdefault(k, []).append(stats["joules"])
    with ZipFile(measure.PIXELS) as records:
        frames = {}
        for name in records.namelist():
            buf = records.read(name)
            digest = sha256(buf).hexdigest()
            assert name == digest + ".png" and digest not in frames
            frames[digest] = Folio.read(buf).cells
    assert len(frames) == plan["frames"]
    check, totals = compare(table, cases, frames)
    assert totals == plan["counts"]
    parity = all(q["discrete"] == q["checked"] for q in check.values())
    draw = np.random.Generator(np.random.PCG64(SEED))
    tasks = {d: compare_time(cases, table, d, draw) for d in ("translation", "reading")}
    accept = parity and all(x["faster"] for x in tasks.values())
    power = {
        k: median(v) if all(isinstance(j, (float, int)) for j in v) else None for k, v in energy.items()
    }
    cost = c.src.receipt(root, start)
    assert cost["swap_bytes"] == 0 and cost["seconds"] <= 3600
    write(
        box.RESULT,
        dict(
            execution=stamp,
            code=sha(__file__),
            tasks=tasks,
            checks=check,
            discrete=parity,
            events=totals,
            counts=difficult(cases, table),
            power=power,
            seed=SEED,
            resamples=B,
            eligible=accept,
            cost=cost,
        ),
    )
    print("terminal", sha(box.RESULT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
