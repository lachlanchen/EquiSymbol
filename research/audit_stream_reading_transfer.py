"""Recount visual recovery and language transfer from the sealed outputs only."""

from collections import Counter, defaultdict
from itertools import chain
from math import fsum, floor
from string import punctuation
from time import perf_counter
import sys
import unicodedata as ud

import numpy as np

from research import grade_stream_reading_transfer as release
from research import project_stream_reading_transfer as sources
from research import verify_stream_reading_transfer as audit
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows
from research.stream_legend import read, write, sha


def edit(a, b):
    # Bit-vector edit distance with the low bit at the first pattern position.
    if len(a) > len(b):
        a, b = b, a
    if not a:
        return len(b)
    bits = defaultdict(int)
    for i, c in enumerate(a):
        bits[c] |= 1 << i
    level = len(a)
    last = 1 << (level - 1)
    up, down = -1, 0
    for c in b:
        equal = bits[c]
        overlap = equal | down
        crossing = (((equal & up) + up) ^ up) | equal
        plus = down | ~(crossing | up)
        minus = up & crossing
        level += int(bool(plus & last)) - int(bool(minus & last))
        plus = (plus << 1) | 1
        up = (minus << 1) | ~(overlap | plus)
        down = plus & overlap
    return level


def tokens(s, en):
    pieces = []
    for ch in s.lower():
        if ch in punctuation or ud.category(ch)[0] == "P":
            continue
        pieces.append(" " + ch + " " if not en and "一" <= ch <= "\u9fa5" else ch)
    parts = "".join(pieces).split()
    return [w for w in parts if not en or w not in ("a", "an", "the")]


def overlap(a, b):
    if not a:
        return 0.0
    first, second = Counter(a), Counter(b)
    return 2 * sum(min(n, second[k]) for k, n in first.items()) / (len(a) + len(b))


def character_score(a, b):
    a, b = (" ".join(t.casefold().split()) for t in (a, b))
    k = min(6, len(b))
    values = []
    for size in range(1, k + 1):
        group = Counter(b[i : i + size] for i in range(len(b) - size + 1))
        credit = 0
        for i in range(len(a) - size + 1):
            gram = a[i : i + size]
            if group[gram]:
                group[gram] -= 1
                credit += 1
        values.append(5 * credit / (4 * (len(b) - size + 1) + max(len(a) - size + 1, 0)))
    return fsum(values) / max(1, k)


def compare(found, expected, diffs):
    if isinstance(expected, dict):
        assert set(found) == set(expected), set(found) ^ set(expected)
        for k in expected:
            compare(found[k], expected[k], diffs)
    elif isinstance(expected, float):
        delta = abs(found - expected)
        assert delta < 1e-11, (found, expected)
        diffs.append(delta)
    else:
        assert found == expected, (found, expected)


def visual(table, projection, selected, rows, target, errs):
    visible = {(x["address"], x["model"]): x["text"] for x in projection}
    means = defaultdict(Counter)
    groups = Counter()
    for z in rows:
        src = table[z["id"]]
        mode = z["view"]
        task = src["task"]
        raw = src["source"]
        missing = set(src["missing"])
        aligned = False
        if mode == "question":
            j = groups[z["id"], mode]
            raw = src["questions"][j]
            candidate = visible[src["ask"][j], selected]
            aligned = True
        elif mode in ("reference", "mentor", "field", "dense"):
            candidate = visible[src["print"], mode]
            aligned = True
        else:
            form, kind = mode.split("-")
            view = src["camera"][form]
            if kind == "camera":
                candidate = view["transcript"] or ""
            else:
                assert kind == "projection"
                candidate = visible[view["file"], selected] if view["file"] else ""
        data = {
            "edits": edit(raw, candidate),
            "missing": len(missing),
            "predicted": len(candidate),
            "glyphs": len(raw),
            "exact": int(raw == candidate and not missing),
        }
        if aligned:
            assert len(raw) == len(candidate)
            data["literal"] = len(raw) - len(
                missing | {i for i, b in enumerate(candidate) if b != raw[i]}
            )
        groups[z["id"], mode] += 1
        path = "/".join((task, src["lang"], mode))
        means[path].update(data, n=1)
        compare(z, dict(id=src["id"], view=mode, language=src["lang"], task=task, **data), errs)
    assert len(rows) == len(table) * 4 + 172 * 6
    for key, row in table.items():
        names = ["reference", "mentor", "field", "dense"]
        if row["task"] == "read":
            names += ["clean-camera", "noisy-camera", "clean-projection", "noisy-projection", "question"]
        assert all(groups[key, v] == 1 + int(v == "question") for v in names)
    for path, v in means.items():
        v["cer"] = v["edits"] / v["glyphs"]
    compare(means, target, errs)


def keyset(articles):
    form = sources.panel
    assert sha(form.KEY) == read(form.REPORT)["references"]
    answers = {z["index"]: z["labels"] for z in read(form.KEY)}
    registry = sources.parallel
    original = registry.confirm(sources.EXAM)
    parallel = {
        u["id"]: u["answers"]
        for u in load_rows(registry.GOLD, original["truth"])
        if u["task"] == "translate"
    }
    return {
        r["id"]: answers[r["index"]] if r["task"] == "read" else [parallel[r["request"]]]
        for r in articles
    }


def ballot(request, answer, row, references):
    i, j = request["id"], request["number"]
    gold = references[i][j]
    passed = bool(answer and answer["valid_utf8"])
    stop = answer["stop"] if answer else "unavailable"
    ok = passed and stop == "eos"
    value = answer["text"].strip() if passed else ""
    head = dict(
        id=i,
        number=j,
        unit=row["unit"],
        lang=row["lang"],
        arm=request["arm"],
        task=row["task"],
        source=row["origin"],
        wire=answer["wire"] if answer else None,
        stop=stop,
    )
    stat = dict(
        nonempty=int(bool(value)),
        eos=int(ok),
        valid=int(passed),
        truncated=int(bool(request["lost"])),
        missing=int(answer is None),
    )
    if row["task"] == "read":
        en = row["lang"] == "en"
        pred = tokens(value, en)
        refs = [tokens(t, en) for t in gold]
        other = {tuple(tokens(t, en)) for t in references[i][1 - j]}
        stat.update(
            exact=int(bool(ok and pred and pred in refs)),
            f1=max(overlap(pred, a) for a in refs) if ok else 0.0,
            literal=int(ok and value in [t.strip() for t in gold]),
            verbatim=int(bool(value) and value in row["source"]),
            companion=int(bool(ok and pred and tuple(pred) in other)),
        )
    else:
        other = references[row["donor"]][0][0]
        stat.update(
            chrf=character_score(value, gold[0]),
            donor=character_score(value, other),
            exact=int(ok and value == gold[0].strip()),
        )
    return head, stat


def effects(changes):
    n = len(changes)
    rng = np.random.Generator(np.random.PCG64(928591))
    sample = rng.choice(np.arange(n), size=(10000, n))
    y = np.asarray(changes, dtype=np.float64)[sample].sum(axis=1) / n
    y.sort()

    def quantile(q):
        x = q * 9999
        k = floor(x)
        return y[k] + (y[k + 1] - y[k]) * (x - k)

    return dict(
        n=n,
        lower=float(quantile(0.025)),
        upper=float(quantile(0.975)),
        difference=fsum(changes) / n,
        gains=sum(d > 0 for d in changes),
        losses=sum(d < 0 for d in changes),
    )


def recount(by, winner, reports, errs):
    count = 0
    assert set(by) == set(reports)
    for group, arms in by.items():
        truth = reports[group]
        assert set(arms) == set(truth["arm"])
        reading = group.startswith("read/")
        families = sorted(arms[winner])
        assert len(families) == truth["units"]
        scores = {}
        for name, table in arms.items():
            assert sorted(table) == families
            assert all(len(f) == (2 if reading else 1) for f in table.values())
            values = list(chain.from_iterable(table.values()))
            candidate = {"n": len(values)}
            for key in values[0]:
                observed = [i[key] for i in values]
                candidate[key] = (
                    fsum(observed) / len(values) if key in ("f1", "chrf", "donor") else sum(observed)
                )
            if reading:
                success = [min(z["exact"] for z in table[f]) for f in families]
                candidate["both"] = sum(success)
            else:
                success = [table[f][0]["chrf"] for f in families]
            scores[name] = success
            compare(candidate, truth["arm"][name], errs)
        for name, res in truth["contrast"].items():
            a, b = name.split("_")
            delta = [x - y for x, y in zip(scores[a], scores[b], strict=True)]
            compare(effects(delta), res, errs)
            count += 1
    return count


def main(pin):
    clock = perf_counter()
    group = cpu()
    file = sources.PUBLIC / "verification.json"
    assert __debug__ and not file.exists() and sha(release.OUT) == pin
    g = read(release.OUT)
    assert sha(release.HERE) == g["script"] and g["seed"] == 928591 and g["draws"] == 10000
    m, rows, req, ans, draws = audit.confirmed(g["freeze"], g["confirmation"])
    winner = m["selected"]
    assert winner == g["selected"]
    refs = keyset(rows)
    table = {v["id"]: v for v in rows}
    contents = {(v["task"], v["key"]): v for v in ans}

    def items(key):
        filename = key + ".jsonl.gz"
        return list(load_rows(release.ITEMS / filename, g["files"][filename]))

    marks = items("answers")
    errors = []
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for q, r in zip(req, marks, strict=True):
        row = table[q["id"]]
        act = contents[q["task"], q["answer"]] if q["answer"] else None
        meta, value = ballot(q, act, row, refs)
        compare(r, dict(**meta, **value), errors)
        paths = [q["task"] + "/" + row["lang"]]
        if q["task"] == "translate":
            paths.append(paths[0] + "/" + row["origin"])
        for k in paths:
            groups[k][q["arm"]][row["unit"]].append(value)
    assert len(marks) == 5920
    contrasts = recount(groups, winner, g["effects"], errors)
    for task in ("read", "translate"):
        better = all(
            g["effects"][task + "/" + lang]["contrast"][winner + "_reference"]["lower"] > 0
            for lang in ("zh", "en")
        )
        assert better == g["qualification"][task]
    ink = items("ink")
    visual(table, draws, winner, ink, g["visual"], errors)
    write(
        file,
        dict(
            scores=pin,
            freeze=g["freeze"],
            qualification=g["qualification"],
            answers=len(marks),
            treatment_lines=len(ink),
            edits=sum(z["edits"] for z in ink),
            glyphs=sum(z["glyphs"] for z in ink),
            contrasts=contrasts,
            numbers=len(errors),
            max_error=max(errors),
            cost=receipt(group, clock),
            source=sha("research/audit_stream_reading_transfer.py"),
        ),
    )
    print(sha(file), g["qualification"], max(errors))


if __name__ == "__main__":
    main(*sys.argv[1:])
