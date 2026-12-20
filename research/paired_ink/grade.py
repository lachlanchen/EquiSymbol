"""Score only sealed outputs. The two reviewed answer keys enter here."""

from collections import Counter
import sys
import numpy as np

from research.scan_alphabet import grade as prior_grade
from . import seal
from .seal import src, d, c, prior
from . import review, questions


RESULT = d.E / "result.json"
TRIALS = d.W / "judgments.jsonl.gz"
N = 10000
SEED = 1200376


def align(gold, camera, size):
    targets = [prior_grade.turn(rect, size, camera["turns"]) for rect in gold["boxes"]]
    proposals = [r["original"]["box"] for r in camera["items"]]
    matches = [
        (i, j)
        for i, x in enumerate(proposals)
        for j, y in enumerate(targets)
        if prior_grade.iou(x, y) >= 0.5
    ]
    a = Counter(i for i, j in matches)
    b = Counter(j for i, j in matches)
    unique = {i: j for i, j in matches if a[i] == b[j] == 1}
    return unique, len(matches) - len(unique)


def expected(q, labels):
    if q["scope"] == "position":
        k = q["address"]
        j = k - 1 if k > 0 else len(labels) + k
        # Do not turn an out-of-range location into an absent named request.
        return [j] if 0 <= j < len(labels) else [-2]
    if q["kind"] in ("mixed", "relation"):
        key = q["address"]
        return [labels.index(key)] if key in labels else []
    return list(prior.d.requests.targets(q, labels))


def assess(reply, order, targets, labels, mapping):
    seq = reply["runs"]
    kinds = [r["kind"] for r in seq]
    draws = [mapping.get(r["address"], -1) for r in seq if r["kind"] == "drawing"]
    raw = [mapping.get(r["address"], -1) for r in seq if r["kind"] == "label"]
    names = [r["text"] for r in seq if r["kind"] == "type"]
    done = reply["stop"] == "complete" and reply["packet"] is not None
    correct_figure = done and draws == targets
    pair = done and kinds == list(order) * len(targets)
    # Transcription is graded by the independently recovered spelling. A
    # shifted caption with the same spelling is still correct as text.
    expected_names = (
        [labels[i] if i >= 0 else None for i in targets] if "type" in order else []
    )
    ok_type = all(t is not None for t in expected_names) and names == expected_names
    ok_label = raw == (targets if "label" in order else [])
    caption_ok = done and ok_label and ok_type
    chars = sum(len(s) for s in expected_names if s is not None)
    at_place = sum(
        a == b
        for u, v in zip(names, expected_names)
        if u is not None and v is not None
        for a, b in zip(u, v)
    )
    return dict(
        stopped=done,
        figure=correct_figure,
        caption=caption_ok,
        order=pair,
        exact=correct_figure and pair and caption_ok,
        typed_characters=chars,
        right_at_position=at_place,
        emitted_characters=sum(r["cells"] for r in seq if r["kind"] == "type"),
        sequence=kinds,
        drawings=draws,
        label_rows=raw,
        spellings=names,
    )


def score(source, frame, rows, gold):
    prior_panel = frame["prior"]
    i = frame["page"]
    assert gold["ordinal"] == i and gold["png"] == source["png"]
    camera = frame["camera"]
    mapping, ambiguous = align(gold, camera, source["size"])
    actual = gold["labels"]
    observed = camera["items"]
    assert len(actual) == len(gold["boxes"]) and actual and all(actual)
    audits = []
    for q, row in zip(questions.panel(i, prior_panel), rows, strict=True):
        targets = expected(q, actual)
        arms = {
            k: assess(row[k], q["order"], targets, actual, mapping) for k in seal.ARMS
        }
        audits.append(
            dict(
                arms=arms,
                targets=targets,
                active=bool(targets),
                pair=q["pair"],
                unit=q["unit"],
                prompt=q["prompt"],
                language=q["language"],
                kind=q["kind"],
                scope=q["scope"],
                first=q["order"][0],
                face=q["face"],
                expected_location=q.get("address") if q["scope"] == "position" else 0,
                predicted_location=row["plan"]["location"],
                requested_units=q["order"],
                predicted_units=row["plan"]["units"],
                reversal=row["plan"]["inversion"],
            )
        )
    camera_stats = dict(
        ready=camera["status"] == "ready",
        drawings=len(observed),
        expected=len(actual),
        accepted=len(mapping),
        ambiguous=ambiguous,
        labels=sum(observed[k]["strip"] is not None for k in mapping),
        spellings=sum(observed[k]["reading"] == actual[j] for k, j in mapping.items()),
    )
    return dict(
        prior=prior_panel,
        page=i,
        book=source["book"],
        camera=camera_stats,
        queries=audits,
    )


def sample(a, arm):
    measures = (
        "stopped",
        "figure",
        "caption",
        "order",
        "exact",
        "typed_characters",
        "right_at_position",
        "emitted_characters",
    )
    return dict(n=len(a), **{k: sum(q["arms"][arm][k] for q in a) for k in measures})


def pair(rows, kind):
    group = [q for q in rows if q["kind"] == kind]
    assert len(group) == (16 if kind == "mixed" else 8)
    for j, (left, right) in enumerate(zip(group[::2], group[1::2], strict=True)):
        assert (
            left["targets"] == right["targets"] and left["pair"] == right["pair"] == j
        )
        assert left["requested_units"] == right["requested_units"][::-1]
        item = {k: left[k] for k in ("unit", "scope", "language", "face", "active")}
        a = left["predicted_units"]
        b = right["predicted_units"]
        for arm in seal.ARMS:
            item[arm] = left["arms"][arm]["exact"] and right["arms"][arm]["exact"]
        item["flipped"] = len(a) == 2 and a == b[::-1]
        item["instructions"] = a == list(left["requested_units"]) and b == list(
            right["requested_units"]
        )
        item["locations"] = all(
            x["expected_location"] == x["predicted_location"] for x in (left, right)
        )
        yield item


def paired(items):
    return dict(
        n=len(items),
        **{
            k: sum(q[k] for q in items)
            for k in (*seal.ARMS, "flipped", "instructions", "locations")
        },
    )


def subsets(values, f):
    out = dict(all=f(values))
    for tag in ("language", "unit", "scope", "face", "active"):
        out[tag] = {
            str(v): f([q for q in values if q[tag] == v])
            for v in sorted({q[tag] for q in values})
        }
    return out


def group(rows, prior_panel):
    turns = [q for row in rows for q in row["queries"]]
    pictures = [q for q in turns if q["unit"] == "drawing"]
    mixed = [q for q in turns if q["kind"] == "mixed"]
    result = dict(
        pages=len(rows),
        camera={k: sum(r["camera"][k] for r in rows) for k in rows[0]["camera"]},
        drawing={k: sample(pictures, k) for k in seal.ARMS},
        mixed={k: sample(mixed, k) for k in seal.ARMS},
        figures_by_type={
            kind: sample([q for q in pictures if q["kind"] == kind], "paired")
            for kind in ("single", "pair", "triple")
        },
        supplied=subsets(mixed, lambda a: sample(a, "paired")),
    )
    if not prior_panel:
        for kind in ("mixed", "relation"):
            result[kind + "_pairs"] = subsets(
                [p for r in rows for p in pair(r["queries"], kind)], paired
            )
    return result


def interval(diff, index):
    arr = np.asarray(diff, dtype="i1")
    means = arr.mean(1)
    low, high = np.quantile(means[index].mean(1), [0.025, 0.975])
    return dict(
        gains=int((arr > 0).sum()),
        losses=int((arr < 0).sum()),
        n=int(arr.size),
        difference=float(means.mean()),
        interval=[float(low), float(high)],
    )


def compare(rows):
    g = np.random.Generator(np.random.PCG64(SEED))
    strat = [[i for i, r in enumerate(rows) if r["book"] == b] for b in d.BOOKS]
    assert [len(x) for x in strat] == [32, 32]
    idx = np.column_stack([g.choice(s, (N, len(s)), replace=True) for s in strat])

    def changed(a, b):
        return int(a) - int(b)

    out = {}
    for kind in ("mixed", "relation"):
        a = [
            [changed(q["paired"], q["shift"]) for q in pair(r["queries"], kind)]
            for r in rows
        ]
        out[kind] = interval(a, idx)

    def answers(kind):
        return [
            [
                changed(q["arms"]["paired"]["exact"], q["arms"]["compact"]["exact"])
                for q in r["queries"]
                if q["unit"] == kind
            ]
            for r in rows
        ]

    out["retention"] = interval(answers("drawing"), idx)
    return out


def gates(pages, books, delta):
    def half(m):
        return m["n"] > 0 and 2 * m["paired"] >= m["n"]

    result = {b: half(books[b]["mixed_pairs"]["all"]) for b in books}
    result.update({u: half(pages["mixed_pairs"]["unit"][u]) for u in ("label", "type")})
    result.update(
        binding=delta["mixed"]["interval"][0] > 0,
        retention=delta["retention"]["interval"][0] >= -0.05,
    )
    return result


def grade(pin, previous):
    start = c.start()
    if RESULT.exists() or TRIALS.exists():
        raise FileExistsError(RESULT)
    record = seal.authorize(pin)
    files = record["bindings"]
    assert previous == files[str(src.SCAN)]
    historical = c.read(src.SCAN, previous)
    reviews = c.read(review.PUBLIC, files[str(review.PUBLIC)])
    earlier = c.read(prior.REVIEW)
    prior_freeze = c.read(prior.E / "freeze.json", historical["freeze"])
    c.check(prior.REVIEW, prior_freeze["bindings"][str(prior.REVIEW)])
    fresh = c.read(review.SECRET, reviews["private"])
    old = c.read(prior.d.W / "references.json", earlier["private"])
    assert len(old) == len(fresh) == 64
    all_rows = [
        score(s, f, items, (old if f["prior"] else fresh)[f["page"]])
        for s, f, items in seal.panels(record)
    ]
    new, old_panel = all_rows[:64], all_rows[64:]
    assert all(not r["prior"] for r in new) and all(r["prior"] for r in old_panel)
    full = group(new, False)
    books = {b: group([r for r in new if r["book"] == b], False) for b in d.BOOKS}
    repeat = group(old_panel, True)
    original = historical["all"]
    repeat["previous_mixed"] = original["mixed"]["horizontal"]["all"]
    repeat["previous_named"] = original["named"]["compact"]["all"]
    assert full["mixed_pairs"]["all"]["n"] == 512
    assert full["relation_pairs"]["all"]["n"] == 256
    assert (
        repeat["drawing"]["compact"]["exact"]
        == repeat["previous_named"]["exact"]
        == 326
    )
    delta = compare(new)
    limits = gates(full, books, delta)
    timings = [
        r["seconds"]
        for r in c.consume(src.H / src.ANSWERS, record["files"][src.ANSWERS])
    ]
    use = {
        k: dict(
            median_s=float(np.median([r[k] for r in timings])),
            p95_s=float(np.quantile([r[k] for r in timings], 0.95)),
        )
        for k in timings[0]
    }
    seal.authorize(pin)
    final = dict(
        freeze=pin,
        previous=previous,
        source=files[str(d.OUT)],
        bindings=c.pins([d.R / "grade.py", prior.d.R / "grade.py"]),
        current=full,
        books=books,
        repeat=repeat,
        paired=delta,
        gates=limits,
        accepted=all(limits.values()),
        seed=SEED,
        draws=N,
        latency=use,
        private=c.rows(TRIALS, all_rows),
        cost=c.cost(start),
    )
    print(
        "result",
        c.save(RESULT, final),
        full["mixed_pairs"]["all"],
        delta,
        limits,
        final["cost"],
    )


if __name__ == "__main__":
    grade(*sys.argv[1:])
