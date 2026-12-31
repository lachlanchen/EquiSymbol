"""Recount both paths from the physical reply archives and publisher answers."""

import sys
from collections import Counter
import numpy as np
from rapidfuzz.distance import Levenshtein
from research.reading_switch import check as independent
from research.reading_switch import grade as metrics, study as old
from . import study as s, grade, emit
from .study import c


def recount(doc, ledger, refs, raw, direct=False):
    matrix = np.zeros((len(ledger), 3), dtype=int)
    for i, (entry, (answer, topic)) in enumerate(zip(ledger, refs, strict=True)):
        assert (
            entry["index"] == i
            and entry["gold"] == old.sign(answer)
            and entry["topic"] == topic
        )
        labels = set(map(independent.clean, answer)) - {""}
        for j, a in enumerate(old.ARMS):
            value = raw[i, a]
            r = value["reply"]
            word = independent.clean(r["text"])
            done = r["stop"] in {"complete", "eos"} and bool(word)
            matrix[i, j] = int(done and word in labels)
            credit = (
                0.0
                if not done
                else max(
                    [0.0]
                    + [
                        1 - Levenshtein.distance(word, v) / max(len(word), len(v))
                        for v in labels
                    ]
                )
            )
            slot = entry["arms"][a]
            assert (
                slot["exact"] == matrix[i, j]
                and int(done) == slot["available"]
                and abs(credit - slot["similarity"]) < 1e-12
                and slot["ns"] == value["ns"]
            )
    parts = (
        doc["groups"]
        if direct
        else {**doc["sources"], **doc["workloads"], "all": doc["all"]}
    )
    for label, counts in parts.items():
        ids = [
            i
            for i, v in enumerate(ledger)
            if label in {"all", v["group"], v["family"]}
            or direct
            and label == v["group"][:2]
        ]
        assert len(ids) == counts["count"]
        for j, a in enumerate(old.ARMS):
            assert matrix[ids, j].sum() == counts[a]["exact"]
            assert counts[a]["native"] == sum(
                raw[i, a]["reply"]["engine"] == "native" for i in ids
            )
        for j, a in enumerate(old.ARMS[:2]):
            shift = Counter(map(int, matrix[ids, 2] - matrix[ids, j]))
            assert (shift[1], shift[-1]) == (counts[a]["gains"], counts[a]["losses"])
    return matrix


def main(pin):
    t, b = s.begin(
        "check",
        s.ROOT / "check.py",
        s.ROOT / "grade.py",
        old.ROOT / "check.py",
        c.check(s.file("result"), pin),
    )
    d = s.read("result", pin)
    z, _, docs, by, typed, blocks = grade.released(d["seal"])
    refs = metrics.references(docs + emit.typed(docs))
    lines = list(c.consume(s.WORK / "photo-scores.jsonl.gz", d["rows"]))
    more = list(c.consume(s.WORK / "typed-scores.jsonl.gz", d["typed"]["rows"]))
    full = recount(d, lines, refs[:1056], by)
    direct = recount(d["typed"], more, refs[1056:], typed, True)
    assert (len(full), len(direct)) == (1056, 256)
    for j, label in enumerate(old.ARMS):
        run = [r for r in blocks if r["method"] == label]
        result = d["execution"][label]
        assert sum(r["elapsed"] for r in run) == result["block_ns"]
        if result["board_joules"] is not None:
            charge = sum(
                y["boards"][0]["millijoules"] - x["boards"][0]["millijoules"]
                for x, y in [v["boundary"] for v in run]
            )
            assert abs(charge / 1000 - result["board_joules"]) < 1e-6
        if j < 2:
            independent.verify_shift(d["sensitivity"][label], full[:, 2] - full[:, j])
    error = 0
    for key, unit in (("primary", "unit"), ("topics", "topic")):
        x = independent.interval(full, [r[unit] for r in lines])
        error = max(
            error, float(np.abs(x - np.array([d[key][k] for k in old.ARMS[:2]])).max())
        )
    assert error < 1e-12
    oldgrades = list(
        c.consume(old.WORK / old.GRADES, c.read(old.file("result"), s.SCORES)["rows"])
    )
    scores = list(c.consume(s.WORK / "controls.jsonl.gz", z["controls"]))
    for k, table in d["diagnostic"].items():
        for group, item in table.items():
            count = n = total = 0
            for i, r in enumerate(lines):
                if group not in {"all", r["family"], r["group"]}:
                    continue
                total += 1
                if k == "layout":
                    prior = oldgrades[i]["arms"]["switch"]
                else:
                    native = r["arms"]["native"]
                    prior = (
                        r["arms"]["general"]
                        if scores[i][k] > 0 or native["stop"] == "rejected"
                        else native
                    )
                count += prior["exact"]
                n += prior["native"]
            assert (total, count, n) == (item["n"], item["exact"], item["native"])
    assert c.cost(t)["wall_s"] < 1800
    s.end(
        "check",
        t,
        b,
        result=pin,
        verified=True,
        calls=int(full.size + direct.size),
        error=error,
        photo=full.sum(axis=0).tolist(),
        direct=direct.sum(axis=0).tolist(),
        qualified=d["qualified"],
        qualified_direct=d["typed"]["qualified"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
