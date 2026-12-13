"""Check subject predictions with raw query and article ink. Recount every pair by family."""

from __future__ import annotations

import sys
from collections import Counter
from hashlib import sha256
from time import perf_counter
import numpy as np

from research import grade_stream_titles as grade
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows
from research.stream_legend import write, sha, read

loc, native = grade.loc, grade.writer
docs, qs = loc.docs, loc.qs
VERIFIED = grade.PUBLIC.with_name("recount.json")


def spell(joint, visits, pages):
    rendered = {}
    observed = {}
    selected = []
    stack, shelves = docs.openbooks()
    with stack:
        for index, v in enumerate(visits):
            which = v["article"]
            assert v["index"] == index
            source = docs.reopen(joint, qs.FOLDER if index >= qs.OLD else docs.FOLDER, v["packet"])
            trace = v["selection"]
            assert source.fingerprint == trace["source"]
            start, end = trace["left"], trace["right"]
            assert 0 <= start < end <= len(source) and trace["cells"] == end - start
            answer = source.cells[start:end]
            assert all(t.text is not None for t in answer)
            literal = "".join(t.text for t in answer)
            assert literal == trace["projection"]
            item = shelves[v["library"]].lookup(literal)
            meaning = sha256(item.text().encode()).hexdigest() if item else None
            assert meaning == pages[which]["record"]
            signature = v["library"], literal
            assert observed.setdefault(signature, which) == which
            selected.append(dict(key=literal, record=meaning))
            if which not in rendered:
                assets = docs.portfolio(item) if item else ()
                book = shelves[v["library"]]
                images = [docs.image(book, part) for part in assets]
                ink = docs.entry(item, assets).render(joint.alphabet.spelling, images.__getitem__)
                drawn = docs.reopen(joint, loc.ASSETS, pages[which]["sha"])
                assert ink.fingerprint == drawn.fingerprint
                vector = {}
                for glyph in drawn.cells:
                    if glyph.text is None:
                        vector.setdefault((glyph.width, glyph.height, glyph.rgba), glyph)
                rendered[which] = list(vector.values())
                assert pages[which]["bank"] == [g.digest for g in rendered[which]]
    assert len(rendered) == len(observed) == len(pages)
    return selected, rendered


def tables(rows, baseline):
    # Old ledger and new ledger have different action numbers. Join on their source only.
    def index(rows):
        out = {}
        for r in rows:
            if r["selection"] != "consult":
                continue
            cohort = r["cohort"]
            lang = "all" if cohort in ("dev", "test") else ("en", "zh")[r["language"]]
            key = cohort, r["arm"], lang
            ids = r["family"], r["task"]
            bucket = out.setdefault(key, {})
            assert ids not in bucket
            bucket[ids] = r
        return out

    a, b = index(rows), index(baseline)
    assert a.keys() == b.keys()
    assert all(a[k].keys() == b[k].keys() for k in a)
    for k, group in a.items():
        for idx, row in group.items():
            other = b[k][idx]
            assert all(other[f] == v for f, v in row.items() if f not in ("grade", "reply"))
    return a, b


def compare(current, previous, metrics):
    visits = {}
    total = count = 0
    for key, group in current.items():
        cohort, arm, lang = key
        ids = sorted(group)
        n = len({k[0] for k in ids})
        assert n == metrics[cohort][arm]["n"]
        fields = metrics[cohort][arm]["outcomes"][lang]
        assert all(fields.keys() == r["grade"].keys() for r in group.values())
        if n not in visits:
            rng = np.random.Generator(np.random.PCG64(125389))
            visits[n] = np.stack(
                [np.bincount(row, minlength=n) for row in rng.integers(n, size=(10000, n))]
            ).astype(np.int16)
        for name, t in fields.items():
            a, b = [
                np.array([data[key][k]["grade"][name] for k in ids], bool).reshape(n, -1)
                for data in (current, previous)
            ]
            both, old = a.min(1), b.min(1)
            assert t["positions"] == list(map(sum, a.T))
            assert t["prior_positions"] == list(map(sum, b.T))
            assert t["count"] == a.sum() and t["prior"] == b.sum()
            assert t["whole"] == both.sum() and t["prior_whole"] == old.sum()
            if name in ("main", "entry"):
                grade.replay.contrast(both, old, t["paired"], visits[n])
                count += 1
            total += 1
    assert count == 2 * len(current)
    return dict(languages_and_tasks=len(current), measures=total, paired=count)


def admissible(metrics, decision, baseline):
    contrasts = [metrics["fresh"]["early"]["outcomes"][lang]["main"]["paired"] for lang in ("en", "zh")]
    assert decision["eligible_for_browser"] == all(d["gains"] > d["losses"] for d in contrasts)
    assert decision["primary"] == all(d["interval"][0] > 0 for d in contrasts)
    for arm in ("late", "early"):
        check = decision["retention"][arm]
        required = []
        for key, actual in check["tests"].items():
            if key in ("dev", "test"):
                d = metrics[key]
                loss = (
                    d["inherited"]["outcomes"]["all"]["main"]["whole"]
                    - d[arm]["outcomes"]["all"]["main"]["whole"]
                )
                expected = loss <= d[arm]["n"] // 20
            elif key.endswith("_complete"):
                name, lang, _ = key.split("_")
                m = metrics[name][arm]
                expected = m["outcomes"][lang]["main"]["whole"] >= (7 * m["n"] + 9) // 10
            else:
                expected = baseline["decision"]["retention"][arm]["checks"][key]
            assert actual == expected
            required.append(expected)
        assert len(required) == 12 and check["meets_all"] == all(required)
    assert decision["replacement_tests"] == (
        decision["primary"] and decision["retention"]["early"]["meets_all"]
    )


def main(freeze, pin):
    t = perf_counter()
    group = cpu()
    if not __debug__ or sha(grade.PUBLIC) != pin or VERIFIED.exists():
        raise ValueError("Need a new signed scoring run")
    record = read(grade.PUBLIC)
    assert record["subjects"] == freeze and record["script"] == sha(grade.__file__)
    assert record["bootstrap"] == dict(seed=125389, draws=10000)
    previous = grade.historic(record["placement"], record["baseline"], record["proof"])
    visits, pages, answers = native.verified(freeze)
    joint = docs.language()[1]
    selected, books = spell(joint, visits, pages)
    labels = grade.replay.earlier.checked_labels()
    rows = list(load_rows(grade.FOLDER / "judgments.jsonl.gz", record["rows"]))
    matrix = {}
    for r in rows:
        i = r["question"] + (qs.OLD if r["cohort"] in ("fresh", "plain") else 0)
        assert i == r["reply"] and (r["arm"], i) not in matrix
        matrix[r["arm"], i] = r
    totals = {}
    for arm, actions in answers.items():
        info = record["decoded"][arm]
        decoded = load_rows(grade.FOLDER / (arm + ".jsonl.gz"), info["ledger"])
        stops = Counter()
        cells = images = 0
        for j, (visit, call, row) in enumerate(zip(visits, actions, decoded, strict=True)):
            assert call["id"] == j
            physical = grade.replay.audit.reconstruct(call, "native", joint, books[visit["article"]])
            assert all(row[key] == v for key, v in physical.items())
            grade.replay.inspect(matrix.pop((arm, j)), selected[j], physical, labels)
            stops[physical["stop"]] += 1
            cells += physical["cells"]
            images += len(physical["images"])
        assert dict(stops) == info["stops"] and info["cells"] == cells and info["images"] == images
        totals[arm] = dict(stops=dict(stops), cells=cells, images=images)
    assert not matrix and len(rows) == record["n"] == 13824
    old = load_rows(grade.original.PRIVATE / "ledger.jsonl.gz", previous["grades"])
    now, prior = tables(rows, old)
    checks = compare(now, prior, record["metrics"])
    admissible(record["metrics"], record["decision"], previous)
    assert sha(grade.PUBLIC) == pin and sha(native.OUT) == freeze
    write(
        VERIFIED,
        dict(
            freeze=freeze,
            score=pin,
            checks=checks,
            script=sha(__file__),
            questions=len(visits),
            articles=len(books),
            totals=totals,
            cost=receipt(group, t),
        ),
    )
    print(sha(VERIFIED), checks, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
