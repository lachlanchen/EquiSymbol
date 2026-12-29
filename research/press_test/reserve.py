"""Pin the two-question print comparison using official development paragraphs only."""

from collections import Counter
import importlib.util
from itertools import combinations
from zipfile import ZipFile

from . import typeset
from . import study as s
from .study import c


def guard():
    origin = c.check(s.GUARD, s.CHECKS[s.GUARD])
    spec = importlib.util.spec_from_file_location("span_reservation", origin)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def grams(normal):
    for i in range(len(normal) - 63):
        yield normal[i : i + 64]


def holds(a, b):
    if not a or not b:
        return False
    l, r = a["span"]
    i, j = b["span"]
    return (
        (r <= i or j <= l)
        and (a["unique"] or b["unique"])
        and set(a["strings"]).isdisjoint(b["strings"])
        and a["question"] != b["question"]
    )


def interval(haystack, needle):
    i = haystack.find(needle)
    while i >= 0:
        yield i
        i = haystack.find(needle, i + 1)


def question(text, row, normal, excluded):
    q = row["question"]
    if not (
        3 <= len(q) <= 80 and q.strip() and row["answers"] and typeset.printable(q)
    ):
        return None
    key = normal(q)
    if not key or key in excluded:
        return None
    first = row["answers"][0]
    a = first["text"]
    l = first.get("answer_start")
    if not (
        isinstance(l, int)
        and l >= 0
        and 1 <= len(a) <= 48
        and s.normalize(a)
        and text[l : l + len(a)] == a
    ):
        return None
    words = sorted({s.normalize(v["text"]) for v in row["answers"]} - {""})
    # Keep the precise first publisher site distinct from *any* occurrence
    # of an accepted spelling. Resolve expansions of a full-width cell as one.
    collapsed = ""
    address = []
    for j, ch in enumerate(text):
        unit = s.normalize(ch)
        collapsed += unit
        address.extend([j] * len(unit))
    if collapsed != s.normalize(text):
        # Per-cell normalization can compose across a boundary. The slow
        # case is evaluated on original intervals without slicing a cell.
        limits = {
            (i, j + 1)
            for i, ch in enumerate(text)
            if s.normalize(ch)
            for j in range(i, len(text))
            if s.normalize(text[j]) and s.normalize(text[i : j + 1]) in words
        }
    else:
        limits = {
            (address[i], address[i + len(word) - 1] + 1)
            for word in words
            for i in interval(collapsed, word)
            if s.normalize(text[address[i] : address[i + len(word) - 1] + 1]) == word
        }
    assert limits
    return dict(
        id=row["id"],
        q=q,
        question=key,
        span=(l, l + len(a)),
        strings=words,
        unique=text.find(a) == text.rfind(a),
        sites=sorted(limits),
        offsets=[(v.get("answer_start"), v["text"]) for v in row["answers"]],
    )


def roster():
    mod = guard()
    reservation = mod.reservation()
    normalize = mod.normalized
    dev = c.read(s.DEV)["data"]
    allowed = {r["id"] for r in reservation.filter_development(dev)}
    paragraphs = [p for a in dev for p in a["paragraphs"] if p["id"] in allowed]
    assert len(paragraphs) == len(allowed)
    retained = {x for p in paragraphs for x in grams(normalize(p["context"]))}
    train_titles, train_questions, overlap = set(), set(), set()
    for item in c.read(s.TRAIN)["data"]:
        train_titles.add(normalize(item["title"]))
        for p in item["paragraphs"]:
            train_questions.update(normalize(row["question"]) for row in p["qas"])
            overlap.update(x for x in grams(normalize(p["context"])) if x in retained)
    known = {}
    used = set()
    seen = set()
    counts = Counter(
        dev_articles=len(dev),
        guard_paragraphs=len(allowed),
        train_titles=len(train_titles),
        train_questions=len(train_questions),
        dev_train_64grams=len(overlap),
    )

    def rank(a):
        return c.digest("press/1/" + str(a["id"]))

    for a in sorted(dev, key=rank):
        title = normalize(a["title"])
        if (
            not title
            or title in known
            or title in train_titles
            or title in reservation.titles
            or a["id"] in reservation.by_paragraph.values()
        ):
            counts["excluded_article"] += 1
            continue
        for p in a["paragraphs"]:
            text = p["context"]
            if p["id"] not in allowed or not 128 <= len(text) <= 448:
                continue
            key = normalize(text)
            if key in seen or not key or not overlap.isdisjoint(grams(key)):
                counts["repeated_passage"] += 1
                continue
            questions = [
                q
                for row in p["qas"]
                if (q := question(text, row, normalize, train_questions | used))
            ]
            pair = next(
                ((x, y) for x, y in combinations(questions, 2) if holds(x, y)), None
            )
            if not pair:
                counts["no_pair"] += 1
                continue
            if not typeset.printable(text):
                counts["unsupported"] += 1
                continue
            assert not reservation.overlaps(text)
            x, y = pair
            assert all(q["id"] not in reservation.by_question for q in pair)
            known[title] = (a["id"], a["title"], p["id"], text, pair)
            seen.add(key)
            used.update(q["question"] for q in pair)
            break
        if len(known) >= s.LIMIT:
            break
    assert len(used) == 2 * len(known) == 2 * len(seen)
    return list(known.values()), dict(counts), mod.POOL.parent / "report.json"


def main():
    t, b = s.begin(
        "reservation",
        s.R / "reserve.py",
        s.R / "typeset.py",
        "equisymbol/reading_on/lens.py",
        "equisymbol/ink_span/surface.py",
        "research/twin_print/draw.py",
        "equisymbol/visible_reply.py",
        c.check(typeset.draw.FONT, typeset.draw.DIGEST),
    )
    chosen, counts, report = roster()
    rows = []
    answers = []
    stored = set()

    def make(stream):
        with ZipFile(stream, "w") as z:
            for article, title, uid, text, pair in chosen:
                material, areas = typeset.materials(text)
                media = {k: s.add(z, stored, data) for k, data in material.items()}
                rows.append(
                    dict(
                        id=uid,
                        passage=text,
                        media=media,
                        questions=[dict(q=q["q"], id=q["id"]) for q in pair],
                    )
                )
                answers.append(
                    dict(
                        id=uid,
                        article=article,
                        title=title,
                        areas=areas,
                        questions=list(pair),
                    )
                )

    archives = {"media.zip": c.install(s.W / "media.zip", make)}
    assert len({v["id"] for v in rows}) == len(chosen)
    assert len({q["id"] for v in rows for q in v["questions"]}) == 2 * len(chosen)
    for filename, content in (("sources.gz", rows), ("answers.gz", answers)):
        archives[filename] = c.rows(s.W / filename, content)
        assert [v["id"] for v in c.consume(s.W / filename, archives[filename])] == [
            x["id"] for x in content
        ]
    with s.archive({"files": archives}, "media.zip") as z:
        assert set(z.namelist()) == stored
        for row in rows:
            for key in row["media"].values():
                s.take(z, key)
    s.done(
        "reservation",
        t,
        b | c.pins([report]),
        admitted=len(chosen) >= 64,
        paragraphs=len(chosen),
        questions=len(chosen) * 2,
        files=archives,
        counts=counts,
        media=len(stored),
        source="Official DRCD development, repeated diagnostic",
        new_training=False,
    )


if __name__ == "__main__":
    main()
