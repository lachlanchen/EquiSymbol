"""Score only after independent byte and ink closure at both scales."""

from __future__ import annotations
import sys

import numpy as np
import pyarrow.parquet as pq
from rapidfuzz.distance import Levenshtein

from . import material, validation, audit, study as d
from .study import c, model as f

DRAWS = 10_000
SEED = 1200410


def normalized(value):
    return " ".join(value.lower().split())


def grade(record, references):
    text = record["text"]
    empty = not text or not normalized(text)
    stop = record["stop"] in ("stop", "close")
    assert bool(record["valid"]) == (stop and text is not None)
    tag = dict(stop=stop, invalid=text is None, empty=empty)
    if empty or not stop:
        return dict(**tag, anls=0.0, exact=False, literal=False)
    u = normalized(text)
    nearest = min(Levenshtein.normalized_distance(u, normalized(y)) for y in references)
    return dict(
        **tag,
        anls=1.0 - nearest if nearest < 0.5 else 0.0,
        exact=nearest == 0,
        literal=text in references,
    )


def checked(pins):
    records = {}
    binds = {}
    data = None
    for k in f.ORDER:
        a = d.read(d.label(k, "verified"), pins[k])
        r = d.read(d.label(k, "emit"), a["emit"])
        phase = d.read(d.label(k, "fit"), a["fit"])
        if data is None:
            data = a["data"]
        assert r["data"] == phase["data"] == a["data"] == data
        assert r["fit"] == a["fit"] and r["tally"] == a["calls"]
        assert a["calls"]["logical"] == d.TEST_COUNT * len(f.ORDER[k])
        rows = audit.records(k, r)
        assert len(rows) == d.TEST_COUNT
        records[k] = rows
        binds[k] = a["emit"]
    d.original(data)
    inputs = material.roster(data, "transfer")
    assert len(inputs) == d.TEST_COUNT
    for i, item in enumerate(inputs):
        for scale, names in f.ORDER.items():
            r = records[scale][i]
            assert set(r["arms"]) == set(names) and r["index"] == i
            assert all(r[k] == item[k] for k in ("id", "rgb", "encoded"))
            assert r["question"] == c.digest(item["question"])
    return data, binds, inputs, records


def join(inputs, records):
    i = 0
    for shard in validation.shards():
        with pq.ParquetFile(shard) as source:
            for batch in source.iter_batches(
                batch_size=32, columns=["questionId", "answers"], use_threads=False
            ):
                for row in batch.to_pylist():
                    refs = row["answers"]
                    assert (
                        isinstance(refs, list)
                        and refs
                        and all(isinstance(y, str) for y in refs)
                    )
                    item = inputs[i]
                    assert str(row["questionId"]) == item["id"]
                    scores = {}
                    for k in f.ORDER:
                        for arm, value in records[k][i]["arms"].items():
                            scores[k + "-" + arm] = grade(
                                value["output"]["record"], refs
                            )
                    yield dict(
                        i=i,
                        id=item["id"],
                        picture=item["rgb"],
                        references=c.digest(c.orjson.dumps(refs)),
                        scores=scores,
                    )
                    i += 1
    assert i == len(inputs)


def summarize(ledger):
    n = len(ledger)
    images, groups = np.unique([r["picture"] for r in ledger], return_inverse=True)
    names = list(ledger[0]["scores"])
    metric = {
        k: np.asarray([[r["scores"][arm][k] for arm in names] for r in ledger], float)
        for k in ("anls", "exact", "literal", "stop", "invalid", "empty")
    }
    count = np.bincount(groups)

    def matrix(data):
        sums = np.zeros((len(images), len(names)))
        np.add.at(sums, groups, data)
        return sums

    joint = np.concatenate([matrix(metric[k]) for k in ("anls", "exact")], axis=1)
    rng = np.random.Generator(np.random.PCG64(SEED))
    boots = np.zeros((DRAWS, joint.shape[1]))
    for j in range(0, DRAWS, 100):
        sel = rng.integers(len(images), size=(min(100, DRAWS - j), len(images)))
        boots[j : j + len(sel)] = joint[sel].sum(1) / count[sel].sum(1)[:, None]
    point = {k: x.mean(0) for k, x in metric.items()}

    def interval(s):
        return [float(x) for x in np.quantile(s, (0.025, 0.975))]

    arms = {
        name: dict(
            anls=point["anls"][j].item(),
            interval=interval(boots[:, j]),
            **{
                key: int(data[:, j].sum())
                for key, data in metric.items()
                if key != "anls"
            },
        )
        for j, name in enumerate(names)
    }

    def compare(name, other):
        j, k = names.index(name), names.index(other)
        item = dict()
        for i, key in enumerate(("anls", "exact")):
            a = j + i * len(names)
            b = k + i * len(names)
            diff = metric[key][:, j] - metric[key][:, k]
            item[key] = dict(
                change=float(diff.mean()),
                bounds=interval(boots[:, a] - boots[:, b]),
                gain=int((diff > 0).sum()),
                loss=int((diff < 0).sum()),
                ties=int((diff == 0).sum()),
            )
        return item

    controls = {
        k: {m: compare(k + "-field", k + "-" + m) for m in f.ORDER[k] if m != "field"}
        for k in f.ORDER
    }
    scales = {m: compare("8b-" + m, "2b-" + m) for m in f.ORDER["2b"]}
    passed = {
        name: item["anls"]["bounds"][0] > 0 for name, item in controls["8b"].items()
    }
    useful = passed["whole"] and passed["overview"]
    eligible = useful and passed["centre"]
    mechanism = passed["after"] and passed["difference"]
    return dict(
        questions=n,
        images=len(images),
        arms=arms,
        field_minus=controls,
        large_minus_small=scales,
        passed=passed,
        useful=useful,
        offer=eligible,
        mechanism=mechanism,
        seed=SEED,
        draws=DRAWS,
    )


def run(small, large):
    start = d.begin("result", cuda=False)
    pins = d.bind()
    anchors = {"2b": small, "8b": large}
    data, outputs, inputs, records = checked(anchors)
    scores = list(join(inputs, records))
    assert len(scores) == d.TEST_COUNT
    summary = summarize(scores)
    grades = c.rows(d.HOME / "scores.jsonl.gz", scores)
    print(summary["arms"], summary["passed"], flush=True)
    d.publish(
        "result",
        dict(**summary, grades=grades, data=data, outputs=outputs, verified=anchors),
        start,
        pins,
        *(d.E / (d.label(k, "verified") + ".json") for k in f.ORDER),
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
