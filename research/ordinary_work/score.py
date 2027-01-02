"""Compare the installed front end with the same sampling rule in the earlier study."""

from zipfile import ZipFile
import sys
from collections import Counter
from pathlib import Path
import json

import numpy as np

from research.calculation_paths import emit as original, check, grade
from research.written_numbers import arithmetic
from equisymbol.paired_stream import PairedStrip
from . import emit
from .emit import begin, close, W, A, R, c, s, panel

SEED = 30270605


def choice(report):
    values = report["paths"]
    if len(values) != 9:
        raise ValueError("Expected nine attempts")
    rec = check.certificate([check.field(x) for x in values])
    if any(report[name] != v for name, v in rec.items()):
        raise ValueError("The plurality or first matching path changed")
    return values[0], values[rec["index"]]


def reopen(doc):
    records = list(c.consume(W / emit.LOG, doc["files"][emit.LOG]))
    assert len(records) == 2 * emit.SIZE == doc["tasks"]
    jobs = []
    streams = set()
    by_index = {}
    with ZipFile(c.check(W / emit.BLOB, doc["files"][emit.BLOB])) as f:
        lines = f.read("outputs")
        assert (
            c.digest(lines) == doc["process"]["stdout"]
            and c.digest(f.read("errors")) == doc["process"]["log"]
        )
        assert c.digest(f.read("jobs.jsonl")) == doc["process"]["requests"]
        tasks = [json.loads(x) for x in f.read("jobs.jsonl").splitlines()]
        for j, (record, mode, line) in enumerate(
            zip(records, tasks, lines.splitlines(), strict=True)
        ):
            row = record["row"]
            assert all(row[key] == v for key, v in json.loads(line).items())
            i = record["index"]
            action = mode["mode"]
            assert j == record["request"] == row["line"] - 1
            assert action == row["mode"] == ("work" if j % 2 == j // 2 % 2 else "paths")
            assert mode["page"] == {"file": f"{j//2}.png"}
            for key in row["components"].values():
                member = key + ".eqr"
                strip = f.read(member)
                assert c.digest(strip) == key and PairedStrip.loads(strip).eqr == strip
                streams.add(member)
            if action == "paths":
                first, winner = choice(record["extra"])
                assert (
                    winner["text"] == row["text"]
                    and winner["stop"] == row["stop"]
                    and winner["packet"] == row.get("sha256")
                )
            else:
                assert record["extra"] is None
            group = by_index.setdefault(i, {})
            assert action not in group
            group[action] = record
            jobs.append(row)
        assert len(streams) == doc["members"] and set(f.namelist()) == streams | {
            "outputs",
            "errors",
            "jobs.jsonl",
        }
    assert len(by_index) == emit.SIZE and all(len(q) == 2 for q in by_index.values())
    assert all(q["work"]["picture"] == q["paths"]["picture"] for q in by_index.values())
    assert c.digest(json.dumps(list(by_index)).encode()) == doc["selection"]
    return by_index, jobs


def paired(a, b, sample):
    effects = {}
    for name in ("exact", "joint"):
        changes = np.asarray(
            [x[name] - y[name] for x, y in zip(a, b, strict=True)], dtype=float
        )
        values = changes[sample].mean(1)
        lo, hi = np.percentile(values, [2.5, 97.5])
        effects[name] = dict(
            difference=float(changes.mean()),
            lower=float(lo),
            upper=float(hi),
            gains=int((changes > 0).sum()),
            losses=int((changes < 0).sum()),
        )
    return effects


def grade_one(pair, old, key):
    def scores(record):
        current = arithmetic.grade(record, "work", key)
        other = check.other.audit(
            dict(answers={"work": record}), "work", check.other.literal(key)
        )
        assert current == other
        return current

    normal = pair["work"]["row"]
    p = pair["paths"]["row"]
    first, winner = choice(pair["paths"]["extra"])
    prior = old["paths"]
    batch = prior[old["choice"]["index"]]
    output = [normal, first, winner]
    earlier = [old["ordinary"], prior[0], batch]
    score = {}
    agreement = {}
    previous = {}
    for k, x, y in zip(("single", "initial", "vote"), output, earlier, strict=True):
        score[k] = scores(x)
        previous[k] = scores(y)
        agreement[k] = int(
            (x.get("packet", x.get("sha256")), x["stop"]) == (y["output"], y["stop"])
        )
    same = int(normal["components"]["input"] == p["components"]["input"])
    return dict(
        current=score,
        prior=previous,
        agree=agreement,
        same=same,
        input_agree=int(old["view"] == normal["components"]["input"]),
        support=pair["paths"]["extra"]["support"],
        ordinary_vote=int(
            (normal.get("sha256"), normal["stop"]) == (winner["packet"], winner["stop"])
        ),
        ordinary_first=int(
            (normal.get("sha256"), normal["stop"]) == (first["packet"], first["stop"])
        ),
    )


def main(pin, earlier):
    t, b = begin("score")
    doc = c.read(A / "emit.json", pin)
    assert doc["stage"] == "emit" and doc["verified"]
    c.verify(doc["bindings"])
    b.update(doc["bindings"])
    issued, jobs = reopen(doc)
    audited = s.read("check", earlier)
    scores = s.read("grade", audited["grade"])
    first = s.read("emit", scores["emit"])
    assert first["panel"] == doc["panel"]
    source = s.read("panel", doc["panel"])
    b.update(
        c.pins(
            [
                A / "emit.json",
                R / "score.py",
                s.path("check"),
                s.path("grade"),
                s.path("emit"),
                Path("research/written_numbers/arithmetic.py"),
                Path("research/written_numbers/check.py"),
                s.R / "check.py",
                s.R / "grade.py",
            ]
        )
    )
    qs = list(s.rows(source, panel.QUESTIONS))
    assert list(issued) == emit.order(qs)
    labels = list(s.rows(source, panel.LABELS))
    records = {}
    for i, (old, h) in enumerate(
        zip(s.rows(first, original.REPLIES), s.rows(scores, grade.DATA), strict=True)
    ):
        if i not in issued:
            continue
        assert qs[i]["key"] == old["key"] == labels[i]["key"] == h["key"]
        assert (
            qs[i]["picture"] == issued[i]["work"]["picture"]
            and qs[i]["corpus"] == "main"
        )
        result = grade_one(issued[i], old, labels[i]["answer"])
        assert result["prior"] == h["results"]
        records[i] = dict(index=i, **result)
    outcomes = [records[i] for i in issued]
    sample = np.random.default_rng(SEED).integers(emit.SIZE, size=(10000, emit.SIZE))
    current = {
        k: [g["current"][k] for g in outcomes] for k in ("single", "initial", "vote")
    }
    differences = {
        k: paired(current["vote"], current[k], sample) for k in ("single", "initial")
    }
    summary = {}
    for condition in ("prior", "current"):
        summary[condition] = {}
        for k in current:
            total = Counter()
            for row in outcomes:
                total.update(row[condition][k])
            summary[condition][k] = dict(total)
    agree = {k: sum(g["agree"][k] for g in outcomes) for k in current}
    timing = {}
    for mode in ("work", "paths"):
        slots = [
            row for row in jobs if row["mode"] == mode and row["loading_seconds"] == 0
        ]
        intervals = [r["seconds"] for r in slots]
        timing[mode] = dict(
            n=len(slots),
            elapsed=sum(intervals),
            median=float(np.median(intervals)),
            p90=float(np.percentile(intervals, 90)),
        )
    files = {"scores.gz": c.rows(W / "scores.gz", outcomes)}
    eligible = all(v["lower"] > 0 for v in differences["single"].values())
    close(
        t,
        b,
        "score",
        files=files,
        emit=pin,
        prior=earlier,
        groups=len(outcomes),
        inside=sum(g["same"] for g in outcomes),
        outside=sum(g["input_agree"] for g in outcomes),
        same_writer={
            k: sum(g[k] for g in outcomes) for k in ("ordinary_vote", "ordinary_first")
        },
        summary=summary,
        agreement=agree,
        seed=SEED,
        draws=10000,
        differences=differences,
        support=Counter(r["support"] for r in outcomes),
        opening=jobs[0]["loading_seconds"],
        timing=timing,
        recommend=eligible,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
