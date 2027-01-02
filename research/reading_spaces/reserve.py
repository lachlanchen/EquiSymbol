"""Secure a new test panel and retain source alignment across the three readings."""

from collections import Counter
import itertools
import json
import sys
from zipfile import ZipFile
from PIL import ImageFont
from equisymbol.letter_parts import alphabet as a
from research.letter_parts import study as old, reserve as r, print_pages as printout
from . import study as s, learn
from .study import c


def sources(path, lang):
    with ZipFile(path) as z:
        name = f"MLQA_V1/test/test-context-{lang}-question-{lang}.json"
        raw = z.read(name)
    return c.digest(raw), json.loads(raw)["data"]


def choose(data, lang, valid, screen, training, dev_titles, old_ids):
    *pool, (_, counts) = r.proposals(data, lang, valid, *screen)
    eligible = {}
    for doc, item in sorted(pool, key=lambda t: t[0]["rank"]):
        conflict = None
        if doc["title"] in dev_titles:
            conflict = "old_title"
        elif doc["key"] in old_ids:
            conflict = "old_key"
        elif doc["second"]:
            conflict = "later_training"
        elif any(
            training.bad_field(r.corpus.signature(doc[key])) for key in ("p", "q")
        ):
            conflict = "known_training_or_development"
        if conflict:
            counts["excluded_" + conflict] += 1
            continue
        counts["unseen"] += 1
        eligible.setdefault(doc["title"], (doc, item))
    rows = []
    refs = []
    counts["titles"] = len(eligible)
    for d, t in list(eligible.values())[:128]:
        rows.append(d)
        refs.append(
            dict(
                lang=lang,
                rank=d["rank"],
                gold=[a.tidy(v["text"]) for v in t["answers"]],
            )
        )
    counts["selected"] = len(rows)
    glyphs = Counter(k for d in rows for k in d["p"] + d["q"])
    return (
        rows,
        refs,
        dict(
            counts=counts,
            held={k: glyphs[k] for k in a.HELD},
            outside=sum(n for k, n in glyphs.items() if k not in a.IDS),
        ),
    )


def main(pin):
    t, b = s.begin(
        "population",
        s.R / "reserve.py",
        *learn.CODE,
        old.R / "fetch.py",
        r.course.s.path("course"),
        r.enroll.s.path("course"),
        *r.course.CODE,
        *r.enroll.CODE,
        *r.FACES.values(),
        *r.TRAIN,
        "research/vision_paths.py",
        c.check(old.path("check"), pin),
    )
    verify, pop = learn.previous(pin)
    path = c.check(r.raw_root() / "mlqa/MLQA_V1.zip", r.MLQA)
    earlier = list(old.rows(pop, r.PAGES))
    assert len(earlier) == 384
    valid = r.fonts()
    clips = {r.corpus.signature(d["text"]) for d in old.rows(pop, r.COURSE)}
    training = r.lessons.Exclude([], clips | r.enroll.fields(earlier))
    screen = r.prior()
    identifiers = {d["key"] for d in earlier}
    questions = []
    targets = []
    detail = {}
    keys = {}
    ids = {}
    for lang in learn.LANGUAGES:
        dev, seen = r.body(path, lang)
        assert dev == pop["members"][lang]
        names = {c.digest(r.corpus.signature(m.get("title", ""))) for m in seen}
        keys[lang], data = sources(path, lang)
        cases, truth, detail[lang] = choose(
            data, lang, valid, screen, training, names, identifiers
        )
        assert not identifiers.intersection(d["key"] for d in cases)
        assert not names.intersection(d["title"] for d in cases)
        ids[lang] = {d["key"] for d in cases}
        print(lang, detail[lang], flush=True)
        questions.extend(cases)
        targets.extend(truth)
    r.lessons.Exclude.bad_field.cache_clear()
    assert len({q["rank"] for q in questions}) == len(questions) == len(targets)
    ready = min(len(x) for x in ids.values()) >= 96
    overlap = {
        a1 + "_" + b1: len(ids[a1] & ids[b1])
        for a1, b1 in itertools.combinations(learn.LANGUAGES, 2)
    }
    files = {
        name: c.rows(s.W / name, records)
        for name, records in ((r.PAGES, questions), (r.REFS, targets))
    }
    s.finish(
        "population",
        t,
        b,
        check=pin,
        old=verify["population"],
        mlqa=r.MLQA,
        members=keys,
        linked=overlap,
        excluded_keys=len(identifiers),
        training_fields=len(clips),
        qualified=ready,
        counts=detail,
        passages=len(questions),
        files=files,
    )


def pages(pin):
    t, b = s.begin(
        "print",
        s.R / "reserve.py",
        old.R / "print_pages.py",
        old.R / "reserve.py",
        c.check(s.path("population"), pin),
        *r.FACES.values(),
    )
    pop = s.read("population", pin)
    seen = set()
    cases = []
    placements = []
    counts = Counter()
    faces = {key: ImageFont.truetype(str(p), printout.PT) for key, p in r.FACES.items()}

    def build(f):
        with ZipFile(f, "w") as z:
            for row in s.rows(pop, r.PAGES):
                for k, face in faces.items():
                    v = dict(face=k, rank=row["rank"], lang=row["lang"])
                    location = {}
                    for field in printout.FIELDS:
                        im, centres, n = printout.print_field(row[field], face)
                        v[field] = printout.push(z, seen, im, "png")
                        location[field] = centres
                        counts.update(fields=1, lines=n, chars=len(centres))
                    cases.append(v)
                    placements.append(dict(**v, centres=location))

    files = {
        printout.PIXELS: c.install(s.W / printout.PIXELS, build),
        printout.ROSTER: c.rows(s.W / printout.ROSTER, cases),
        printout.CENTRES: c.rows(s.W / printout.CENTRES, placements),
    }
    assert len(cases) == pop["passages"] * 2
    s.finish(
        "print",
        t,
        b,
        files=files,
        population=pin,
        views=len(cases),
        photos=len(seen),
        geometry=counts,
    )


if __name__ == "__main__":
    {"population": main, "print": pages}[sys.argv[1]](sys.argv[2])
