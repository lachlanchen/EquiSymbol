"""Post-closure reading credit. No reference signals in either decision."""

from collections import Counter
import sys
import numpy as np
import pyarrow.parquet as pq
from . import study as s, source, verify as v, train
from .study import c, W
from .source import photos, fetch, TASKS

CONTROLS = s.COMPARE[1:]
SEEDS = dict(text=1200450, en=1200451, cn=1200452)
REPEATS = 10000


def authenticate(pin):
    receipt = s.read("sealed", pin)
    if set(receipt["checks"]) != set(s.HELD):
        raise ValueError("Incomplete assessment")
    trial = s.read("read", receipt["read"])
    if (
        receipt["parts"] != trial["parts"]
        or receipt["population"] != trial["population"]
    ):
        raise ValueError("Crossed studies")
    data = {}
    for tag in s.HELD:
        inputs, raw = v.rows_for(tag, trial)
        rows = list(raw)
        signatures = s.code([s.code(x) for x in rows])
        if (
            signatures != receipt["checks"][tag]["digest"]
            or len(inputs) != receipt["checks"][tag]["n"]
        ):
            raise ValueError("Incomplete outputs")
        data[tag] = (inputs, rows)
    return receipt, data


def labels(pin):
    release, data = authenticate(pin)
    first, _ = source.verify()
    single = {r["id"] for r in photos.data("validation", first)}
    text = {x["question_id"]: x for x in photos.read_questions("val")}
    new = {}
    for i, f in enumerate(fetch.paths()):
        cols = ["id", "question", "type", "answers"]
        for j, d in enumerate(
            pq.ParquetFile(W / f).read(columns=cols, use_threads=False).to_pylist()
        ):
            if d["type"] in TASKS:
                new[(i, j)] = d
    joined = {}
    for tag, (records, predictions) in data.items():
        rows = []
        for r, p in zip(records, predictions, strict=True):
            if tag == "text":
                ref = text.pop(r["id"])
                assert (
                    ref["question"] == r["question"]
                    and ref["image_id"] == r["image_id"]
                )
                r["single"] = r["id"] in single
            else:
                ref = new.pop((r["file"], r["offset"]))
                assert (
                    r["id"] == ref["id"]
                    and r["question"] == ref["question"]
                    and r["task"] == ref["type"]
                )
            rows.append((r, p, ref["answers"] or []))
        joined[tag] = rows
    if new or text:
        raise ValueError("Incomplete references")
    return release, joined


def route(r, k):
    if k in ("first", "detail", "local"):
        return k
    if k == "unchecked":
        return r["choices"]["full"]["action"]
    return r["choices"][k]["final"]


def seconds(r, k):
    q = r["question_s"]
    if k in ("first", "detail"):
        return q + r[k]["reading_s"]
    # Local also needs First in this implementation to obtain the address.
    cost = q + r["first"]["reading_s"] + r["observe_s"]
    if k == "local":
        return cost + r[k]["reading_s"]
    d = r["choices"]["full" if k == "unchecked" else k]
    cost += d["choose_s"]
    if d["action"] != "first":
        other = r[d["action"]]
        cost += other["reading_s"]
        if k != "unchecked":
            cost += other["match_s"] + d["check_s"]
    return cost


def assess(item, row, answers):
    label = item["split"]
    strings = [a for a in answers if isinstance(a, str) and c.normalize(a)]
    legal = set(map(c.normalize, strings))
    missing = not bool(legal)
    answer = {}
    for k in s.COMPARE:
        if row["error"] is not None:
            answer[k] = dict(
                valid=False,
                ink=False,
                change=False,
                units=0,
                hit=False,
                action="unavailable",
                seconds=0.0,
                length=0,
                name="failed",
            )
            continue
        chosen = route(row, k)
        step = row[chosen]["answer"]
        ok = step["valid"]
        exact = ok and c.normalize(step["text"]) in legal
        support = (
            train.credit(step, answers)
            if label == "text" and not missing
            else float(exact)
        )
        a = (
            row["choices"][k]["action"]
            if k in s.PREDICT
            else (row["choices"]["full"]["action"] if k == "unchecked" else k)
        )
        answer[k] = dict(
            valid=ok,
            ink=not bool(step["anonymous"]),
            units=round(10 * support),
            hit=bool(exact),
            change=not v.m.obs.same(row, chosen),
            action=a,
            seconds=seconds(row, k),
            length=len(step["feedback"]),
            name=chosen,
        )
    return dict(
        ordinal=item["ordinal"],
        photo=item["rgb"],
        split=label,
        task=item["task"],
        source=item.get("dataset", "TextVQA"),
        single=item.get("single", False),
        missing=missing,
        alternatives=len(legal),
        reference=s.code(answers),
        answered=answer,
        error=bool(row["error"]),
    )


def report(records):
    n = len(records)
    assert n
    controls = {}
    for k in s.COMPARE:
        z = [r["answered"][k] for r in records]
        changes = [
            r["units"] - x["answered"]["first"]["units"]
            for r, x in zip(z, records, strict=True)
        ]
        controls[k] = dict(
            units=sum(r["units"] for r in z),
            score=sum(r["units"] for r in z) / (n * 10),
            hit=sum(r["hit"] for r in z),
            valid=sum(r["valid"] for r in z),
            ink=sum(r["ink"] for r in z),
            changed=sum(r["change"] for r in z),
            actions=dict(Counter(r["action"] for r in z)),
            returned=dict(Counter(r["name"] for r in z)),
            mean_s=np.mean([r["seconds"] for r in z]).item(),
            decisions=sum(r["length"] for r in z),
            better=sum(d > 0 for d in changes),
            worse=sum(d < 0 for d in changes),
            gains=sum(max(d, 0) for d in changes) / 10,
            losses=sum(max(-d, 0) for d in changes) / 10,
        )
    return dict(
        n=n,
        photos=len(set(r["photo"] for r in records)),
        failed=sum(r["error"] for r in records),
        absent=sum(r["missing"] for r in records),
        counts=controls,
    )


def compare(records, key):
    n = len(records)
    ids = np.array([r["photo"] for r in records])
    unique, order = np.unique(ids, return_inverse=True)
    m = len(unique)
    # One slot for the number of questions, the rest for paired tenths of a credit.
    frames = np.zeros((m, len(CONTROLS) + 1), np.int64)
    matters = np.array(
        [
            [
                r["answered"]["full"]["units"] - r["answered"][k]["units"]
                for k in CONTROLS
            ]
            for r in records
        ]
    )
    np.add.at(
        frames, order.reshape(-1), np.column_stack([np.ones(n, np.int64), matters])
    )
    rng = np.random.Generator(np.random.PCG64(SEEDS[key]))
    chunks = []
    for i in range(0, REPEATS, 80):
        samples = rng.integers(0, m, size=(min(REPEATS - i, 80), m))
        group = frames[samples].sum(axis=1)
        chunks.append(group[:, 1:] / (10 * group[:, :1]))
    tail = np.percentile(np.concatenate(chunks), [2.5, 97.5], axis=0, method="linear")
    return {
        k: dict(
            delta=float(matters[:, j].sum() / (10 * n)),
            interval=tail[:, j].tolist(),
            better=int((matters[:, j] > 0).sum()),
            worse=int((matters[:, j] < 0).sum()),
            gains=int(np.maximum(matters[:, j], 0).sum()) / 10,
            losses=int(-np.minimum(matters[:, j], 0).sum()) / 10,
        )
        for j, k in enumerate(CONTROLS)
    }


def groups(rows, key):
    out = report(rows)
    out["paired"] = compare(rows, key)
    control = out["counts"]
    out["detail_over_full"] = control["detail"]["mean_s"] / control["full"]["mean_s"]
    out["tasks"] = {
        t: report([r for r in rows if r["task"] == t])
        for t in sorted(set(r["task"] for r in rows))
    }
    if key == "text":
        out["location"] = report([r for r in rows if r["single"]])
        assert out["location"]["n"] == 1584
    else:
        out["datasets"] = {
            k: report([r for r in rows if r["source"] == k])
            for k in sorted(set(r["source"] for r in rows))
        }
    return out


def decisions(all_stats):
    def low(k):
        return min(f["paired"][k]["interval"][0] for f in all_stats.values())

    checks = dict(
        accuracy=low("first") > 0,
        detailed=low("detail") >= -0.01,
        wall=min(f["detail_over_full"] for f in all_stats.values()) > 1,
    )
    return dict(
        tests=checks,
        general=all(checks.values()),
        correspondence=low("blind") > 0,
        checking=low("unchecked") > 0,
    )


def scores(tag):
    return W / (tag + ".grades.jsonl.gz")


def main(previous):
    t = s.start("result")
    records, rows = labels(previous)
    b = records["bindings"] | c.pins(
        [s.R / "assess.py", s.path("sealed"), s.R / "train.py"]
    )
    files = {}
    results = {}
    for k, group in rows.items():
        cases = [assess(*row) for row in group]
        files[k] = source.save_once(scores(k), cases)
        results[k] = groups(cases, k)
        print(
            k,
            len(cases),
            [round(v["score"], 5) for v in results[k]["counts"].values()],
            flush=True,
        )
    d = decisions(results)
    print(d, flush=True)
    s.save(
        t,
        "result",
        b,
        sealed=previous,
        files=files,
        results=results,
        decision=d,
        iterations=REPEATS,
        seeds=SEEDS,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
