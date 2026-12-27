"""Score ordered returns, ink direction, reversal and free descriptions separately."""

from collections import Counter
from zipfile import ZipFile
import sys
import re
from PIL import Image
import numpy as np

from research.reading_edition import grade as earlier
from . import mask, review, seal, study as s
from .study import p, prev, c

METHODS = ("short", "long", "published", "horizontal", "spelling")
VIEWS = ("forward", "reverse")
LANGUAGES = ("zh", "en")
BOOKS = tuple(prev.choose.BOOKS)
SEED = 1200611


def count(g):
    raw = g.original()
    visible = Image.new("RGBA", raw.size, "white")
    visible.alpha_composite(raw)
    return int(np.count_nonzero(np.asarray(visible.convert("L")) < 128))


def direction(cells):
    areas = [count(g) for g in cells]
    if len(cells) != 2 or cells[0] == cells[1]:
        return "neither", areas, None
    left, right = areas
    return (
        ("left" if left > right else "right" if left < right else "tie"),
        areas,
        abs(left - right) / max(1, left, right),
    )


def literal(lang, text):
    t = (text or "").strip()
    if lang == "zh":
        if t == "无":
            return "neither"
        return {"左": "left", "右": "right"}.get(t[:1])
    t = t.lower()
    if t == "neither":
        return t
    word = re.match(r"^(left|right)\b", t)
    return word[1] if word else None


def reverse(key):
    return {
        "neither": "neither",
        "left": "right",
        "right": "left",
        "tie": "tie",
        None: None,
    }[key]


def material(pin):
    receipt = s.load("review", pin)
    roster = s.load("mask", receipt["mask"])
    votes = review.load(roster, receipt["ballot"])
    info = seal.read(roster["sealed"])
    cards, obs = mask.render(info)
    assert all(roster[k] == v for k, v in obs.items())
    return info, cards, votes


def mapping(item, labels):
    row, ref, _ = labels
    assert (
        item["ordinal"] == row["ordinal"] == ref["ordinal"]
        and item["source"] == row["png"] == ref["png"]
    )
    return earlier.earlier.positions(ref, item["camera"], row["size"])


def text_grade(picture, z, language, slot, keys, votes, i, key, correct):
    ident = (i, language, slot)
    out = picture.get(slot)
    expected = key if slot == "forward" else reverse(key)
    confident = False
    answer = None
    if out is not None:
        v = out["meta"]
        a = v["words"]
        assert (
            p.reading.opaque(z.read(v["files"]["words.eqg"] + ".eqg")).fingerprint
            == a["visible"]
        )
        confident = a["valid"] and bool(a["text"].strip())
        answer = literal(language, a["text"])
    satisfied = bool(confident and answer and answer == expected)
    original = bool(confident and answer and answer == key)
    card = keys.get(ident)
    grade = votes[card]["grade"] if card else "missing" if ident in keys else None
    return dict(
        closed=confident,
        word=answer,
        right=satisfied,
        right_original=original,
        vote=grade,
        whole=bool(correct and satisfied and grade == "complete"),
    )


def evaluate(rows, archive, keys, votes):
    for i, (row, old, src) in enumerate(
        zip(rows, mask.previous(), earlier.history(), strict=True)
    ):
        assert row["ordinal"] == old["id"] == i
        match = mapping(row, src)
        pair = []
        for item, control in zip(row["turns"], old["turns"], strict=True):
            lang = item["language"]
            assert lang == control["language"]
            target = control["target"]
            counts = {}
            source = None
            for method, obj in item["first"].items():
                if obj["status"] != "complete":
                    counts[method] = False
                    continue
                f = p.reading.opaque(archive.read(obj["packet"] + ".eqg"))
                assert len(f) == obj["record"]["count"]
                counts[method] = [match.get(g.digest, -1) for g in f.cells] == target
                if method == "short":
                    source = f
            assert counts["short"] == control["old"]["compact"]
            assert (source is None) == (not item["second"])
            key, areas, gap = (
                (None, [], None) if source is None else direction(source.cells)
            )
            views = {
                v: text_grade(
                    item["second"],
                    archive,
                    lang,
                    v,
                    keys,
                    votes,
                    i,
                    key,
                    counts["short"],
                )
                for v in VIEWS
            }
            a, b = [views[v] for v in VIEWS]
            counts["published"] = bool(counts["short"] and a["closed"])
            for mode in prev.VIEWS:
                counts[mode] = control["methods"][mode]["exact"]
            pair.append(
                dict(
                    lang=lang,
                    selected=len(set(target)) == 2,
                    choice=counts,
                    truth=key,
                    areas=areas,
                    gap=gap,
                    views=views,
                )
            )
        assert tuple(x["lang"] for x in pair) == LANGUAGES
        yield dict(id=i, book=old["book"], turns=pair)


def addresses(pages):
    numbers = {}
    flags = {}
    for k in METHODS:
        rows = [[x["choice"][k] for x in p["turns"]] for p in pages]
        assert all(len(r) == 2 for r in rows)
        flags[k] = list(map(int, map(all, rows)))
        numbers[k] = dict(turns=sum(map(sum, rows)), both=sum(flags[k]))
    return numbers, flags


def part(items):
    rows = list(items)
    a = [x["views"]["forward"] for x in rows]
    b = [x["views"]["reverse"] for x in rows]
    return dict(
        n=len(rows),
        resolved=sum(x["truth"] is not None for x in rows),
        ties=sum(x["truth"] == "tie" for x in rows),
        published=sum(x["choice"]["published"] for x in rows),
        explicit=sum(x["word"] is not None and x["closed"] for x in a),
        correct_and_ordered=sum(
            x["choice"]["short"] and y["right"] for x, y in zip(rows, a, strict=True)
        ),
        forward=sum(x["right"] for x in a),
        reverse=sum(x["right"] for x in b),
        both=sum(x["right"] and y["right"] for x, y in zip(a, b, strict=True)),
        forward_only=sum(
            x["right"] and not y["right"] for x, y in zip(a, b, strict=True)
        ),
        reverse_only=sum(
            y["right"] and not x["right"] for x, y in zip(a, b, strict=True)
        ),
        neither=sum(
            not x["right"] and not y["right"] for x, y in zip(a, b, strict=True)
        ),
    )


def full(pages):
    rows = [r for page in pages for r in page["turns"]]
    gen = part(rows)
    gen["entire_page"] = sum(
        all(
            r["choice"]["short"] and r["views"]["forward"]["right"]
            for r in row["turns"]
        )
        for row in pages
    )
    chosen = [x for x in rows if x["views"]["forward"]["vote"]]
    prose = {}
    for v in VIEWS:
        read = [x["views"][v] for x in chosen]
        prose[v] = dict(
            categories=Counter(x["vote"] for x in read),
            whole=sum(x["whole"] for x in read),
            total=len(read),
        )
    prose["both"] = sum(all(x["views"][v]["whole"] for v in VIEWS) for x in chosen)
    prose["both_languages"] = sum(
        all(r["views"]["forward"]["whole"] for r in p["turns"]) for p in pages
    )
    return dict(
        pages=len(pages),
        addresses=addresses(pages)[0],
        complete=gen,
        two_requested=part(x for x in rows if x["selected"]),
        meaning=prose,
    )


def pairs(a, b, idx):
    d = earlier.difference(a, b, idx)
    return dict(
        d,
        both=sum(x and y for x, y in zip(a, b, strict=True)),
        neither=sum(not x and not y for x, y in zip(a, b, strict=True)),
        n=len(a),
    )


def direction_result(pages, lang, rng):
    units = []
    draws = []
    for k in BOOKS:
        selected = [
            r
            for page in pages
            if page["book"] == k
            for r in page["turns"]
            if r["lang"] == lang and r["truth"] in ("left", "right")
        ]
        if selected:
            draws.append(
                len(units) + rng.integers(0, len(selected), (10000, len(selected)))
            )
            units.extend(selected)
    if not units:
        return dict(n=0, passed=False)
    a, b = [[int(r["views"][side]["right_original"]) for r in units] for side in VIEWS]
    diff = pairs(a, b, np.hstack(draws))
    result = part(units)
    quant = np.quantile([r["gap"] for r in units], [0, 0.25, 0.5, 0.75, 1]).tolist()
    passed = diff["ci"][0] > 0 and 2 * result["both"] >= result["n"]
    return dict(result, against_fixed_key=diff, relative_gap=quant, passed=passed)


def report(rows):
    rng = np.random.Generator(np.random.PCG64(SEED))
    pages = []
    samples = []
    by_book = {}
    for k in BOOKS:
        group = [x for x in rows if x["book"] == k]
        assert len(group) == 32
        samples.append(len(pages) + rng.integers(0, 32, (10000, 32)))
        pages.extend(group)
        by_book[k] = full(group)
    idx = np.hstack(samples)
    flags = addresses(pages)[1]
    contrasts = {
        k: pairs(flags["published"], flags[k], idx) for k in METHODS if k != "published"
    }
    directions = {lang: direction_result(pages, lang, rng) for lang in LANGUAGES}
    return dict(
        all=full(pages),
        editions=by_book,
        paired_pages=contrasts,
        direction=directions,
        address_pass=all(contrasts[k]["ci"][0] > 0 for k in prev.VIEWS)
        and all(v["addresses"]["published"]["both"] >= 16 for v in by_book.values()),
        dependence_pass=all(d["passed"] for d in directions.values()),
    )


def main(pin):
    t = s.start("result")
    info, keys, votes = material(pin)
    with ZipFile(c.check(s.W / "writer" / "packets.zip", info["packets"])) as z:
        rows = list(evaluate(seal.rows(info), z, keys, votes))
    r = report(rows)
    assert r["all"]["addresses"]["horizontal"] == dict(turns=41, both=9)
    assert r["all"]["addresses"]["spelling"] == dict(turns=48, both=12)
    s.publish(
        t,
        "result",
        pin,
        review=pin,
        cases=c.rows(s.W / "grades.jsonl.gz", rows),
        estimates=r,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
