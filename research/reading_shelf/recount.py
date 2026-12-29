"""Replay the ranks from vectors, independently combine them and check all answers."""

from collections import Counter
from math import fsum
from zipfile import ZipFile
import sys
import unicodedata

import numpy as np
from research.reading_library import questions, desk, search
from research.reading_glance import seal
from . import study as v
from .study import c, ed, b


def order(scores):
    return np.lexsort((np.arange(len(scores)), -scores))


def components(native, x, y):
    base = order(native)
    result = [base, order(x), order(y)]
    ties = [int(np.sum(a == np.max(a))) for a in (native, x, y)]
    # Equal rational sums must stay tied. Consecutive sorted pairs can
    # be checked by integer cross multiplication without a float tolerance.
    first = np.argsort(base) + 2
    for permutation in result[1:3]:
        second = np.argsort(permutation) + 2
        num, den = first + second, first * second
        candidate = order(1.0 * num / den)
        gaps = (
            num[candidate[:-1]] * den[candidate[1:]]
            - num[candidate[1:]] * den[candidate[:-1]]
        )
        assert (gaps >= 0).all() and (np.diff(candidate)[gaps == 0] > 0).all()
        winner = int(candidate[0])
        ties.append(int((num * den[winner] == num[winner] * den).sum()))
        result.append(candidate)
    return result, ties


def clean(text):
    normalized = " " + unicodedata.normalize("NFKC", text or "").casefold() + " "
    kept = []
    for a, glyph, d in zip(normalized, normalized[1:], normalized[2:]):
        decimal = d.isdecimal() and (
            glyph == "-" or (glyph in ".,:/" and a.isdecimal())
        )
        if decimal or (not glyph.isspace() and unicodedata.category(glyph)[0] != "P"):
            kept.append(glyph)
    return "".join(kept)


def answered(runs, previous, labels, ordered, names, ids):
    before = list(b.rows(previous, desk.RESULTS))
    current = list(v.rows(runs, "calls.gz"))
    stats = Counter()
    values = []
    with ZipFile(b.file(previous, desk.PICTURES)) as old, ZipFile(
        v.file(runs, "ink.zip")
    ) as new:
        for i, (case, first, ref) in enumerate(
            zip(current, before, labels, strict=True)
        ):
            assert case["i"] == ref["i"] == first["index"] == i
            notes = {}
            for src, address in case["sent"].items():
                if "issued" in address:
                    item = address["issued"]["record"]
                    place = address["stem"]
                    src_zip = new
                    stats["fresh"] += 1
                else:
                    p = address["reused"]
                    place = f"{i}/{p}/"
                    item = first["physical"][p]["record"]
                    src_zip = old
                    stats["earlier"] += 1
                assert src == item["view"] and case["question"] == item["question"]
                files = {
                    k: src_zip.read(place + k)
                    for k in ("written.png", "written.eqg", "decisions.eqg")
                }
                assert item["files"] == {k: c.digest(buf) for k, buf in files.items()}
                stats["actions"] += seal.replay(item, files)
                response = item["answer"]
                surface = clean(response["text"])
                closed = response["valid"] and response["stop"] in ("close", "stop")
                notes[src] = dict(
                    closed=bool(closed),
                    exact=bool(
                        closed
                        and surface
                        and any(surface == clean(t) for t in ref["answers"])
                    ),
                )
            out = []
            for j, k in enumerate(names):
                first_page = int(ordered[i, j, 0])
                identity = ids[first_page]
                assert (
                    first_page == case["logical"][k]["offset"]
                    and identity == case["logical"][k]["rgb"]
                )
                out.append(notes[identity])
                stats["logical"] += 1
            values.append(out)
    assert (
        stats["logical"] == 360
        and stats["earlier"] == runs["reused"]
        and stats["fresh"] == runs["issued"]
    )
    return values, dict(stats)


def check_counts(rows, reported, arms):
    for mode in arms:
        raw = [r["arms"][mode] for r in rows]
        ranks = [r["rank"] for r in raw]
        target = reported[mode]
        for level in (1, 5, 10):
            assert target["top" + str(level)] == sum(n <= level for n in ranks)
        assert abs(target["mrr"] - fsum(1 / x for x in ranks) / len(raw)) < 1e-13
        assert target["ties"] == sum(a["tied"] for a in raw)
        if "exact" in raw[0]:
            assert target["closed"] == sum(a["closed"] for a in raw)
            assert target["exact"] == sum(a["exact"] for a in raw)
            hit = sum(a["exact"] and a["rank"] == 1 for a in raw)
            assert target["joint"] == hit and target["given_page"] == [
                hit,
                target["top1"],
            ]
            assert target["other_page"] == target["exact"] - hit


def check_set(rows, reference, arms):
    assert reference["n"] == len(rows)
    check_counts(rows, reference["scores"], arms)
    rng = np.random.default_rng(512074)
    partitions = []
    for key, array in reference["editions"].items():
        block = [i for i, r in enumerate(rows) if r["edition"] == key]
        assert block == list(range(block[0], block[-1] + 1))
        check_counts([rows[i] for i in block], array, arms)
        partitions.append((block[0], block[-1] + 1))
    selections = np.concatenate(
        [rng.integers(i, j, (10000, j - i)) for i, j in sorted(partitions)], axis=1
    )
    assert selections.shape == (10000, len(rows))

    def success(key):
        data = [r["arms"][key] for r in rows]
        return np.array([int(a["rank"] == 1 and a.get("exact", True)) for a in data])

    deltas = []
    for name, data in reference["paired"].items():
        a, b = name.split("-")
        z = success(a) - success(b)
        assert data["gains"] == np.count_nonzero(z == 1) and data[
            "losses"
        ] == np.count_nonzero(z == -1)
        actual = z[selections].sum(1) / len(rows)
        deltas.extend(
            [
                abs(z.mean() - data["delta"]),
                *np.abs(np.quantile(actual, [0.025, 0.975]) - data["limits"]),
            ]
        )
    return len(reference["paired"]), float(max(deltas))


def main(pin):
    t, bindings = v.begin(
        "recount",
        v.R / "recount.py",
        v.path("result"),
        v.path("vectors"),
        v.path("write"),
        v.path("native"),
        v.path("order"),
        b.path("book-write"),
        b.path("questions"),
        b.path("search"),
        b.path("editions"),
        "research/reading_glance/seal.py",
    )
    result = v.read("result", pin)
    writer = v.read("write", result["source"])
    previous = b.read("book-write", writer["previous"])
    ranks = v.read("order", writer["order"])
    dense = v.read("vectors", ranks["vectors"])
    native = v.read("native", ranks["native"])
    names = ("native", "picture", "typed", "joint_picture", "joint_typed")
    assert (
        list(names) == ranks["modes"]
        and ranks["books"] == previous["books"] == dense["books"] == native["books"]
    )
    arrays = v.arrays(ranks, "order.npz")
    small = v.arrays(native, "native.npz")
    ledgers = list(v.rows(result, "scores.gz"))
    by = {
        k: [r for r in ledgers if r["scope"] == k] for k in ("web", "global", "within")
    }
    assert len(ledgers) == 1424
    original = b.read("books", ranks["books"])
    cues = b.read("questions", original["questions"])
    catalogue = b.read("editions", cues["editions"])
    keys = list(b.rows(cues, questions.KEY))
    heads = list(b.rows(catalogue, ed.HEADINGS))
    ranges = {}
    pos = 0
    for book in ed.ALL:
        hi = pos + catalogue["books"][book]["pages"]
        ranges[book] = (pos, hi)
        pos = hi
    assert pos == 5657
    ids = [r["source"] for r in v.rows(dense, "books.gz") if r["kind"] == "pages"]
    answers, counts = answered(writer, previous, keys, arrays["global"], names, ids)
    old = b.read("seal", ranks["web"])
    eye = b.read("search", old["search"])
    _, examples = b.collection(eye["roster"])
    with np.load(b.file(eye, search.SCORES), allow_pickle=False) as src:
        native_web = src["full"]
    total = 0
    for corpus in ("photos", "books"):
        data = v.arrays(dense, corpus + ".npz")
        # Different order of summation from the original matrix-vector calls.
        vis = data["pages"].astype(np.float64)
        dots = [
            np.einsum("ij,kj->ik", data[k].astype(np.float64), vis, optimize=True)
            for k in ("picture", "typed")
        ]
        for scope in ("web",) if corpus == "photos" else ("global", "within"):
            for i, row in enumerate(by[scope]):
                assert i == row["i"]
                if scope == "web":
                    truth = examples[i]["page"]
                    book = "photo"
                    lo, hi = 0, 512
                    base = native_web[i]
                else:
                    ref = (keys + heads)[i]
                    book = ref["edition"]
                    begin, end = ranges[book]
                    truth = ref["page"] - 1 + begin
                    lo, hi = (begin, end) if scope == "within" else (0, 5657)
                    base = small["local" if scope == "within" else "full"][i]
                assert row["edition"] == book and row["address"] == truth
                assert hi - lo == arrays[scope + "_count"][i]
                expected, ties = components(base[lo:hi], *(a[i, lo:hi] for a in dots))
                for j, name in enumerate(names):
                    full_order = expected[j] + lo
                    assert np.array_equal(arrays[scope][i, j, : hi - lo], full_order)
                    assert arrays[scope + "_ties"][i, j] == ties[j]
                    item = dict(
                        first=int(full_order[0]),
                        rank=int(np.flatnonzero(full_order == truth)[0]) + 1,
                        tied=ties[j] > 1,
                    )
                    if scope == "global" and i < 72:
                        item.update(answers[i][j])
                    assert item == row["arms"][name]
                    total += len(full_order)
    sets = {
        "web": by["web"],
        "questions": by["global"][:72],
        "entries": by["global"][72:],
        "local_questions": by["within"][:72],
        "local_entries": by["within"][72:],
    }
    reported = result["comparison"]
    values = [check_set(rows, reported[k], names) for k, rows in sets.items()]
    for label, part in (("english", slice(0, 32)), ("chinese", slice(32, 72))):
        check_counts(sets["questions"][part], reported[label]["scores"], names)
    assert max(v[1] for v in values) < 1e-12
    for route in ("picture", "typed"):
        good = all(
            reported[k]["paired"][f"joint_{route}-{x}"]["limits"][0] > 0
            for x in (route, "native")
            for k in ("web", "questions")
        )
        assert bool(good) == result["decision"][route]
    v.publish(
        "recount",
        t,
        bindings,
        result=pin,
        rows=len(ledgers),
        ranked_pages=total,
        answers=counts,
        interval_count=sum(x[0] for x in values),
        maximum_error=max(x[1] for x in values),
        decision=result["decision"],
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
