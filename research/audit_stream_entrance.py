"""Second item-to-article calculation from the original UTF-8 and image records."""

from collections import defaultdict
import sys
from time import perf_counter
from math import fsum
import numpy as np
from research import audit_stream_reading_transfer as replay
from research import grade_stream_entrance as grade
from research import emit_stream_entrance as release
from research import verify_stream_entrance as confirm
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows

HERE = "research/audit_stream_entrance.py"
OUT = release.PUBLIC / "verification.json"


def statistics(rows, tasks):
    reading = tasks.startswith("read/")
    units = sorted(rows)
    records = [rec for k in units for rec in rows[k]]
    assert all(len(rows[k]) == (2 if reading else 1) for k in units)
    scores = [
        int(sum(v["exact"] for v in rows[k]) == 2) if reading else rows[k][0]["chrf"] for k in units
    ]
    n = len(records)
    summary = dict(n=n)
    for name in records[0]:
        if name == "f1" or name == "chrf" or name == "donor":
            summary[name] = fsum(r[name] for r in records) / n
        else:
            summary[name] = sum(r[name] for r in records)
    if reading:
        summary["both"] = sum(scores)
    return summary, np.asarray(scores, dtype=float), units


def compare(delta):
    n = len(delta)
    draws = np.random.Generator(np.random.PCG64(112734)).choice(n, (10000, n))
    arr = np.sort(np.sum(delta[draws], axis=1) / n)
    return dict(
        n=n,
        delta=fsum(delta) / n,
        gain=int((delta > 0).sum()),
        loss=int((delta < 0).sum()),
        ci=[float(0.025 * arr[249] + 0.975 * arr[250]), float(0.975 * arr[9749] + 0.025 * arr[9750])],
    )


def recount(ab, keys, diffs):
    article = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    methods = {}
    n = 0
    for header, body in ab:
        name, lang = header["task"], header["lang"]
        key = name + "/" + lang
        methods[key] = methods.get(key, set()) | {header["arm"]}
        for tag in [key] if name == "read" else [key, key + "/" + header["source"]]:
            article[tag][header["arm"]][header["unit"]].append(body)
        n += 1
    tests = 0
    assert set(article) == set(keys)
    for tag, a in article.items():
        expected = keys[tag]
        assert set(expected["arms"]) == set(a)
        values = {}
        seen = None
        for method, cases in a.items():
            stats, values[method], units = statistics(cases, tag)
            assert seen is None or seen == units
            seen = units
            replay.compare(stats, expected["arms"][method], diffs)
        assert len(seen) == expected["units"]
        assert len(expected["contrasts"]) == (22 if tag.startswith("read/") else 10)
        for title, result in expected["contrasts"].items():
            m, k = title.split("_vs_")
            trial = compare(values[m] - values[k])
            # Compare each interval endpoint with the same tolerance as each mean.
            assert len(result["ci"]) == len(trial["ci"]) == 2
            for got, want in zip(trial.pop("ci"), result["ci"], strict=True):
                replay.compare(got, want, diffs)
            replay.compare(trial, {a: b for a, b in result.items() if a != "ci"}, diffs)
            tests += 1
    return n, tests


def independent(results):
    passing = []
    for key in ("hard", "mean"):
        ok = True
        for lang in ("en", "zh"):
            score = results["read/" + lang]["arms"]
            language = results["translate/" + lang]["arms"]
            ok &= (
                score["field"]["both"] - score[key]["both"] <= 3
                and language["field"]["chrf"] - language[key]["chrf"] <= 0.02
                and score[key]["both"] > score[key + "-swapped"]["both"]
                and language[key]["chrf"] > language[key + "-swapped"]["chrf"]
            )
        if ok:
            passing.append(key)
    return passing


def verify_records(sources, queues, outputs, graded, keys):
    actual = {r["id"]: r for r in sources}
    for pool, requests in zip(outputs, queues, strict=True):
        responses = {(r["task"], r["key"]): r for r in pool}
        for v in requests:
            source = actual[v["id"]]
            answer = responses[v["task"], v["answer"]] if v["answer"] is not None else None
            head, body = replay.ballot(v, answer, source, keys)
            identifier = (v["id"], v["number"], v["arm"])
            if identifier in graded:
                yield identifier, head, body


def main(pin):
    start = perf_counter()
    root = cpu()
    if not __debug__ or sha(grade.OUT) != pin or OUT.exists():
        raise ValueError("Need original result")
    rec = read(grade.OUT)
    assert sha(grade.HERE) == rec["script"] and rec["seed"] == 112734
    _, articles, q, y, _ = confirm.confirmed(rec["freeze"], rec["confirmation"])
    _, old, b, ctrl, _ = confirm.old.confirmed(release.CONTROL, release.OLD_CHECK)
    assert old == articles
    ledger = {(r["id"], r["number"], r["arm"]): r for r in load_rows(grade.ANSWERS, rec["grades"])}
    assert len(ledger) == rec["rows"] == 5064 + 344 * 9 + 256 * 4
    refs = replay.keyset(articles)
    diffs = []
    records = []
    for key, header, body in verify_records(articles, [q, b], [y, ctrl], ledger, refs):
        replay.compare(header | body, ledger.pop(key), diffs)
        records.append((header, body))
    assert not ledger
    n, tests = recount(records, rec["performance"], diffs)
    selected = independent(rec["performance"])
    assert rec["decision"]["option"] == (selected or [None])[0]
    paths = release.PUBLIC / "breaks.json"
    if paths.exists():
        breaks = read(paths)
        assert breaks["freeze"] == rec["freeze"]
        for name, stat in breaks["groups"].items():
            stats = rec["visual"][name]
            assert stats["edit"] == stat["hard_edit"] and stats["byte_edit"] == stat["hard_byte_edit"]
            assert stats["incorrect_sizes"] == stat["edge_counts"] + stat["inside_counts"]
    write(
        OUT,
        dict(
            script=sha(HERE),
            ballot=sha(replay.__file__),
            scores=pin,
            rows=n,
            tested=tests,
            eligible=selected,
            drift=max(diffs),
            cost=receipt(root, start),
        ),
    )
    print(sha(OUT), n, tests, selected, max(diffs), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
