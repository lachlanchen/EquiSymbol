"""Project the original files once, separating answer locations from available pictures."""

from collections import Counter
from hashlib import sha1
from itertools import combinations
from pathlib import Path
import sys
from zipfile import ZipFile

from research.grid_crossing import reserve as first
from research.story_layout import reserve as extra
from research.two_sided_ink import study as previous
from . import paper, study as s
from .study import c

seen, src = first.seen, first.src
KEY = "zh-cmed"
FILES = {
    "Dev": (
        "94471a626ba72ca6f1365f45ddca57f5fa789ec0",
        "7343a32b29912d0a21ea914f3ac9f8b259562984f51f100de795ba8161c43d8e",
    ),
    "Train": (
        "5d5f1210c82c69933e592a2f2055316f21c98dc5",
        "6f7f2e86fd733d99461f1bb8b99ac82dd142cd2183dd296e34d189fd211113e8",
    ),
}
BASE = Path(".local/native-glyph-v1/grounded-reading")
ORIGINAL = (
    "https://github.com/MatNLP/CMedMRC/tree/6f7b2f30516f566f60d102e190485fa267b69041"
)
GOLD = "locations.jsonl.gz"
PROMPTS = "pages.jsonl.gz"
PICTURES = "pictures.zip"


def raw(split):
    blob, sha = FILES[split]
    p = c.check(BASE / f"dxy{split}.json", sha)
    assert (
        sha1(f"blob {p.stat().st_size}\0".encode() + p.read_bytes()).hexdigest() == blob
    )
    return p


def articles(split):
    records = c.read(raw(split))["data"]
    assert len(records) == {"Dev": 301, "Train": 2519}[split]
    return [
        (KEY, d["id"], p["context"], p["qas"]) for d in records for p in d["paragraphs"]
    ]


def history(rows):
    hits, blocked, summary = src.overlap(rows)
    pages = [dict(passage=p) for _, _, p, _ in rows]
    exposure, excluded, prev = first.prior(pages)
    blocked.update(prev)
    earlier = first.inputs(first.s.read("source", extra.s.ROSTER))
    later = extra.inputs(extra.s.read("source", previous.STORY))
    training = articles("Train")
    assert len(earlier) == 71 and len(later) == 226
    extra_sets = [
        (
            "previous-stories",
            [r["passage"] for r in earlier + later],
            (q for r in earlier + later for q in r["questions"]),
        ),
        (
            "same-source-training",
            [p for _, _, p, _ in training],
            (q["question"] for _, _, _, qs in training for q in qs),
        ),
    ]
    for name, texts, queries in extra_sets:
        n, x, y = seen.overlap(pages, texts)
        exposure[name] = dict(
            contexts=n, exact=len(x), shared=len(y), either=len(x | y)
        )
        excluded.update(x | y)
        blocked.update(src.old.norm(q) for q in queries)
    return (
        hits | excluded,
        blocked,
        dict(older=summary, previous=len(hits), additional=exposure),
    )


def supported(text):
    _, base = first.sheets.face("basic")
    return bool(text.strip()) and all(ch.isspace() or ord(ch) in base for ch in text)


def pair(p, qs, blocked, counts):
    candidates = []
    for q in qs:
        ask = q["question"]
        spans = src.sites(p, q["answers"])
        k = src.old.norm(ask)
        if not spans:
            counts["not_extractable"] += 1
        elif not k or k in blocked:
            counts["prior_query"] += 1
        elif len(p) + len(ask) > 960:
            counts["length"] += 1
        elif not supported(ask):
            counts["question_print"] += 1
        else:
            candidates.append((q, k, spans))
    for (q0, k0, a), (q1, k1, b) in combinations(candidates, 2):
        if k0 == k1 or seen.norm(q0["question"]) == seen.norm(q1["question"]):
            continue
        if {p[i:j] for i, j in a} & {p[i:j] for i, j in b}:
            continue
        if any(i < z and y < j for i, j in a for y, z in b):
            continue
        return [q0, q1], [a, b]


def select(rows, exposed, blocked):
    counts = Counter(rows=len(rows), questions=sum(len(q) for _, _, _, q in rows))
    used = set()
    runs = set()
    blocked = set(blocked)
    out = []
    for i in sorted(range(len(rows)), key=lambda i: src.uid(KEY, rows[i][2])):
        _, doc, text, qs = rows[i]
        digest = seen.norm(text)
        parts = set(seen.phrases(digest))
        if i in exposed:
            counts["previous_page"] += 1
        elif not supported(text):
            counts["passage_print"] += 1
        elif not digest or digest in used or runs & parts:
            counts["duplicate"] += 1
        elif (matched := pair(text, qs, blocked, counts)) is None:
            counts["no_pair"] += 1
        else:
            chosen, targets = matched
            keys = [q["question"] for q in chosen]
            uid = src.uid(KEY, text)
            out.append(
                (
                    dict(key=KEY, id=uid, passage=text, questions=keys),
                    dict(
                        key=KEY,
                        id=uid,
                        external=doc,
                        ids=[q["id"] for q in chosen],
                        targets=targets,
                    ),
                )
            )
            blocked.update(src.old.norm(k) for k in keys)
            runs.update(parts)
            used.add(digest)
    counts["eligible"] = len(out)
    return out[:128], counts


def papers(row, style, tally):
    return [
        paper.photo(a, style, i == 0, tally)
        for i, a in enumerate([row["passage"], *row["questions"]])
    ]


def inputs(report):
    data = list(s.rows(report, PROMPTS))
    assert len(data) == report["selected"]
    assert len({src.old.norm(q) for r in data for q in r["questions"]}) == 2 * len(data)
    assert len({r["id"] for r in data}) == len(data)
    for j, r in enumerate(data):
        assert r["ordinal"] == j and r["donor"] == (j + 1) % len(data)
        assert src.uid(KEY, r["passage"]) == r["id"] and set(r["media"]) == set(
            paper.STYLES
        )
        assert len(r["questions"]) == 2
    return data


def images(report, records, *, check=False):
    found = set()
    with ZipFile(s.file(report, PICTURES)) as z:
        for r in records:
            for style in paper.STYLES:
                hashes = r["media"][style]
                pics = [z.read(a) for a in hashes]
                assert len(pics) == 3 and [c.digest(raw) for raw in pics] == hashes
                if check:
                    assert pics == papers(r, style, None)
                found.update(hashes)
                yield r, style, pics
        assert len(found) == len(z.namelist())


def files():
    return [
        *extra.bindings(),
        extra.s.R / "reserve.py",
        first.s.R / "reserve.py",
        s.R / "reserve.py",
        s.R / "paper.py",
        "tests/test_ink_pressure_source.py",
        c.check(extra.s.path("source"), previous.STORY),
        *(raw(split) for split in FILES),
        *(paper.ROOT / k for k in paper.INPUTS),
    ]


def main(pin):
    assert pin == s.PLAN
    t, b = s.begin("population", *files())
    metadata = paper.material()
    rows = articles("Dev")
    exposed, blocked, census = history(rows)
    options, counts = select(rows, exposed, blocked)
    print("Eligibility", counts, flush=True)
    if len(options) < 2:
        raise ValueError("No circular control")
    stats = {f: Counter() for f in paper.STYLES}
    unique = set()
    prefix = s.W / PICTURES
    with ZipFile(prefix, "x") as z:
        for i, (row, _) in enumerate(options):
            row.update(ordinal=i, donor=(i + 1) % len(options), media={})
            for face in paper.STYLES:
                keys = []
                for raw_png in papers(row, face, stats[face]):
                    a = c.digest(raw_png)
                    if a not in unique:
                        z.writestr(a, raw_png)
                    unique.add(a)
                    keys.append(a)
                row["media"][face] = keys
    saved = {
        PICTURES: c.sha(prefix),
        PROMPTS: c.rows(s.W / PROMPTS, (p for p, _ in options)),
        GOLD: c.rows(s.W / GOLD, (g for _, g in options)),
    }
    info = dict(files=saved, selected=len(options))
    assert sum(1 for _ in images(info, inputs(info), check=True)) == 2 * len(options)
    s.finish(
        "population",
        t,
        b,
        **info,
        eligible_for_transfer=len(options) >= 48,
        unique_images=len(unique),
        history=census,
        counts=counts,
        fonts=metadata,
        render=stats,
        publisher=ORIGINAL,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
