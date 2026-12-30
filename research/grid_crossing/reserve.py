"""Select by context and answer location before fitting. Keep all original wording private."""

from collections import Counter
from hashlib import sha256
import sys
from zipfile import ZipFile
from research.answer_transfer import sources as src
from research.two_questions import reserve as seen
from research.writing_hands import sheets, study as earlier
from . import study as s
from .study import c

KEY = "zh-creative"
RAW = (
    "zh-creative.parquet",
    "https://huggingface.co/datasets/UKPLab/m2qa/resolve/d1ea25a7bc1e145759b5bf0b9e605c1a4fa6e2c0/m2qa.chinese.creative_writing/validation-00000-of-00001.parquet",
    "3aab947817e99012bd4361b6ac43c37eb7463230038251d79a60ca09ac34c2f6",
)
DATA = src.SOURCE / RAW[0]
INPUTS = "pages.jsonl.gz"
GOLD = "locations.jsonl.gz"
IMAGES = "letters.zip"


def records():
    # Extend only this lookup while iterating the same official validation format.
    if KEY in src.PINS:
        raise RuntimeError(KEY)
    src.PINS[KEY] = RAW
    try:
        return [(KEY, t, p, qa) for t, p, qa in src.records(KEY)]
    finally:
        del src.PINS[KEY]


def prior(pages):
    done = seen.old.read("course", seen.s.COURSE)
    data, cnt = seen.build.filtered()
    train = data["train"]
    assert cnt == done["unavailable"] and len(train) == 162549
    assert (
        sha256(b"".join(r["id"].encode() for r in train)).hexdigest()
        == done["source_order"]["train"]
    )
    joint = seen.overlap(pages, (r["passage"] for r in train))
    del data, train
    census = seen.census
    cohort = census.s.read("census", seen.s.CENSUS)
    extra = seen.overlap(pages, (r["story"] for r in census.s.rows(cohort, census.FIT)))
    old = sheets.e.records(earlier.ROSTER)
    blocked = {src.old.norm(q) for r in old for q in r["questions"]}
    stats = {}
    touched = set()
    for label, (n, exact, shared) in {
        "joint": joint,
        "coqa": extra,
        "previous": seen.overlap(pages, (r["passage"] for r in old)),
    }.items():
        stats[label] = dict(
            contexts=n, exact=len(exact), shared=len(shared), either=len(exact | shared)
        )
        touched.update(exact | shared)
    return stats, touched, blocked


def inputs(report):
    records = list(s.rows(report, INPUTS))
    assert len(records) == report["selected"]
    assert [r["ordinal"] for r in records] == list(range(256, 256 + len(records)))
    assert len({seen.norm(r["passage"]) for r in records}) == len(records)
    assert [r["donor"] for r in records] == [
        r["ordinal"] for r in records[1:] + records[:1]
    ]
    assert all(r["id"] == src.uid(KEY, r["passage"]) for r in records)
    return records


def media(report, records, rebuild=False):
    with ZipFile(s.file(report, IMAGES)) as z:
        result = {}
        for r in records:
            for face in sheets.STYLES:
                key = r["media"][face]
                blob = z.read(key)
                if c.digest(blob) != key or (
                    rebuild
                    and sheets.paint(r["passage"], face) != (blob, r["stats"][face])
                ):
                    raise ValueError("A page failed verification")
                result[r["ordinal"], face] = blob
        assert len(z.infolist()) == len({c.digest(v) for v in result.values()})
    return result


def bindings():
    return [
        s.R / "reserve.py",
        *src.FILES,
        c.check(DATA, RAW[2]),
        c.check(src.SOURCE / src.PINS["card"][0], src.PINS["card"][2]),
        *src.old.SOURCES,
        *seen.FILES,
        seen.s.R / "reserve.py",
        *sheets.sources(),
        c.check(earlier.path("sheets"), s.SHEETS),
        c.check(earlier.path("hands"), s.HANDS),
        c.check(earlier.path("ink"), s.INK),
        c.check(earlier.path("check"), s.OLD_CHECK),
    ]


def main(pin):
    assert pin == s.PLAN
    t, b = s.begin("source", *bindings())
    items = records()
    counts = Counter(contexts=len(items), questions=sum(len(r[-1]) for r in items))
    assert counts["questions"] == 1500
    hits, blocked, history = src.overlap(items)
    print("previous", len(hits), len(blocked), flush=True)
    exposure, excluded, prev = prior([dict(passage=p) for _, _, p, _ in items])
    counts.update(
        history_passage=len(hits), additional_passage=len(excluded - set(hits))
    )
    blocked.update(prev)
    face = src.Typesetter("zh")
    options = []
    for i, (_, doc, p, qs) in enumerate(items):
        if i in hits or i in excluded:
            continue
        if not face.supports(p):
            counts["unsupported"] += 1
        elif pair := src.choose(p, qs, face, blocked, counts):
            options.append((src.uid(KEY, p), p, pair))
        else:
            counts["no_pair"] += 1
    counts["eligible"] = len(options)
    unique = {}
    for r in sorted(options, key=lambda r: r[0]):
        unique.setdefault(seen.norm(r[1]), r)
    chosen = list(unique.values())[:128]
    print("selected", len(chosen), dict(counts), flush=True)
    if len(chosen) < 2:
        raise ValueError("Too few distinct passages for displacement")
    pages = []
    targets = []
    used = set()
    stats = {f: Counter() for f in sheets.STYLES}
    with ZipFile(s.W / IMAGES, "x") as z:
        for j, (key, p, (pair, spans)) in enumerate(chosen):
            row = dict(
                key=KEY,
                id=key,
                passage=p,
                questions=[q["question"] for q in pair],
                ordinal=256 + j,
                donor=256 + (j + 1) % len(chosen),
                media={},
                stats={},
            )
            for style in sheets.STYLES:
                png, meta = sheets.paint(p, style)
                address = c.digest(png)
                if address not in used:
                    z.writestr(address, png)
                used.add(address)
                row["media"][style] = address
                row["stats"][style] = meta
                stats[style].update(
                    {k: meta[k] for k in ("characters", "fallback", "missing")}
                )
            pages.append(row)
            targets.append(
                dict(
                    key=KEY,
                    id=key,
                    ids=[q["id"] for q in pair],
                    targets=[list(map(list, candidates)) for candidates in spans],
                )
            )
    files = {
        IMAGES: c.sha(s.W / IMAGES),
        INPUTS: c.rows(s.W / INPUTS, pages),
        GOLD: c.rows(s.W / GOLD, targets),
    }
    summary = dict(selected=len(pages), files=files)
    assert inputs(summary) == pages and list(s.rows(summary, GOLD)) == targets
    table = media(summary, pages, True)
    assert all(
        table[r["ordinal"], sty] != table[r["donor"], sty]
        for r in pages
        for sty in sheets.STYLES
    )
    s.finish(
        "source",
        t,
        b,
        **summary,
        raw_sha=RAW[2],
        url=RAW[1],
        history=history,
        counts=counts,
        exposure=exposure,
        distinct=len(unique),
        qualified=len(pages) >= 48,
        faces=stats,
    )


if __name__ == "__main__":
    main(sys.argv[1])
