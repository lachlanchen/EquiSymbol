"""Compare the installed front end with the same sampling rule in the earlier study."""

from zipfile import ZipFile
import sys
from collections import Counter
from pathlib import Path
import json

import numpy as np

from research.calculation_paths import emit as original, grade
import zlib
from radial.stream_exchange import HEADER, BLOCK
from equisymbol.paired_stream import PairedStrip, parts
from .score import grade_one, paired, choice, SEED
from . import emit
from .emit import begin, close, W, A, R, c, s, panel


def layers(data, rebuilt):
    # Read both actual headers and full uncompressed object lists. Accept no
    # reordering, changes in words, sizes or ink, or additional data.
    changes = 0
    x, y = HEADER.unpack_from(data), HEADER.unpack_from(rebuilt)
    assert x == y
    i = j = HEADER.size + x[-2]
    assert data[:i] == rebuilt[:j]
    for _ in range(x[-1]):
        w, h, n = BLOCK.unpack_from(data, i)
        a, b, m = BLOCK.unpack_from(rebuilt, j)
        assert (w, h) == (a, b)
        i += BLOCK.size
        j += BLOCK.size
        enc = data[i : i + n]
        after = rebuilt[j : j + m]
        assert len(enc) == n and len(after) == m
        if enc != after:
            changes += 1
            assert zlib.decompress(enc) == zlib.decompress(after)
        i += n
        j += m
    assert i == len(data) and j == len(rebuilt)
    assert bool(changes) == (data != rebuilt)
    return changes


def audit(raw, counters, role):
    decoded = PairedStrip.loads(raw)
    rebuilt = decoded.eqr
    assert decoded == PairedStrip.loads(rebuilt)
    counts = [layers(x, y) for x, y in zip(parts(raw), parts(rebuilt), strict=True)]
    counters["different_bytes"] += int(raw != rebuilt)
    counters["total"] += 1
    counters["different_original_blocks"] += counts[0]
    counters["different_reading_blocks"] += counts[1]
    counters[role + "_changed"] += int(raw != rebuilt)
    counters[role] += 1


def reopen(doc):
    records = list(c.consume(W / emit.LOG, doc["files"][emit.LOG]))
    assert len(records) == 2 * emit.SIZE == doc["tasks"]
    jobs = []
    streams = set()
    counters = Counter()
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
            for role, key in row["components"].items():
                member = key + ".eqr"
                strip = f.read(member)
                assert c.digest(strip) == key
                audit(strip, counters, role)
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
    return by_index, jobs, dict(counters)


def main(pin, earlier):
    t, b = begin("score")
    doc = c.read(A / "emit.json", pin)
    assert doc["stage"] == "emit" and doc["verified"]
    c.verify(doc["bindings"])
    b.update(doc["bindings"])
    issued, jobs, replay = reopen(doc)
    print("uncompressed", replay, flush=True)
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
                R / "readback.py",
                A / "reopen.md",
                Path("radial/stream_exchange.py"),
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
        replay=replay,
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
