"""Construct the two blind optical courses before drawing any evaluation input."""

from collections import Counter
import itertools
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile
from fontTools.ttLib import TTFont
from equisymbol.letter_parts import alphabet as abc
from research.open_reading import corpus
from research.answer_runs import course, lessons
from research.authentic_questions import enroll
from research.vision_paths import raw_root
from . import fetch, study as s
from .study import c

MLQA = "246e8089933d13007fe80684d5c5c0713d6834cf8b3b4a0ec7c66f0a0d2baac8"
FIRST = "eaece8e022fecebe38912903b911574d81e1bd76442bb510643bc93aac2cb2ee"
SECOND = "848e790f641d1d60113f0dc7518c39309d236e357359812ad6fefdec8f465355"
FOLDER = Path("/usr/share/fonts/truetype")
TRAIN = tuple(
    FOLDER / (path + ".ttf")
    for path in (
        "noto/NotoSans-Regular",
        "noto/NotoSans-Bold",
        "noto/NotoSerif-Regular",
        "noto/NotoSerif-Bold",
        "freefont/FreeSans",
        "freefont/FreeSerif",
        "dejavu/DejaVuSans",
        "dejavu/DejaVuSerif",
    )
)
FACES = {
    kind: FOLDER / ("liberation/Liberation" + kind + ".ttf")
    for kind in ("Sans-Regular", "Serif-Regular")
}
TEXTS = dict(de=13813, es=14187, vi=1400)
PAGES = "requests.gz"
REFS = "keys.gz"
COURSE = "practice.gz"
WIDTH = 24


def fonts():
    f = {}
    for path in (*TRAIN, *FACES.values()):
        with TTFont(path, lazy=True) as font:
            codes = font.getBestCmap()
            f[path] = set(
                chr(id_)
                for id_, key in codes.items()
                if key and font.getGlyphID(key) > 0
            )
        assert set(abc.SYMBOLS) <= f[path]
    return set.intersection(*(f[v] for v in FACES.values()))


def sentences(p, expected):
    n = 0
    with p.open(encoding="utf8") as stream:
        for i, line in enumerate(stream):
            match = re.fullmatch(r"# text\s*=\s*(.*)", line.rstrip("\r\n"))
            if match:
                txt = abc.tidy(match[1])
                if not txt:
                    raise ValueError("Empty training sentence")
                n += 1
                yield i, txt
    if n != expected:
        raise ValueError(
            f"Expected {expected} training sentences in {p.name}, found {n}"
        )


def prior():
    first = course.s.read("course", FIRST)
    second = enroll.s.read("course", SECOND)
    assert lessons.publisher() == first["inputs"] and second["original"] == FIRST
    ink = course.tapes().ink
    old, held = enroll.check_first(lessons.population(ink)[0], first)
    indexed = {x["uid"]: x for x in old}
    for where, title, p, q in enroll.robust("train"):
        x = enroll.ep.surface(
            dict(q, is_impossible=False),
            p,
            str(where),
            lessons.field(title) or corpus.signature(p),
            "zh",
            "robust",
            Counter(),
        )
        if x:
            if x["uid"] in indexed:
                raise ValueError("Repeated passage identifier")
            indexed[x["uid"]] = x
    recent = []
    for a in enroll.s.rows(second, course.ROSTER):
        if a["calibration"]:
            continue
        item = indexed[a["uid"]]
        assert a["source"] == c.digest(item["p"]) and a["question"] == c.digest(
            item["q"]
        )
        recent.append(item)
    assert len(old) == 56748 and len(recent) == 27043
    print("verified", len(old), len(held), len(recent), flush=True)
    return tuple(
        lessons.Exclude([], enroll.fields(part)) for part in (old + held, recent)
    )


def body(path, language):
    prefix = "MLQA_V1/dev/dev-context-"
    with ZipFile(path) as z:
        name = prefix + language + "-question-" + language + ".json"
        payload = z.read(name)
        return c.digest(payload), json.loads(payload)["data"]


def proposals(entries, lang, permitted, first, recent):
    stats = Counter()
    surfaces = set()
    for doc in entries:
        title = corpus.signature(doc.get("title", ""))
        for para in doc["paragraphs"]:
            p = abc.tidy(para["context"])
            for item in para["qas"]:
                stats["questions"] += 1
                q = abc.tidy(item["question"])
                pub = item["id"]
                assert pub and isinstance(pub, str)
                if not title or not p or not q:
                    stats["empty"] += 1
                    continue
                if len(p) > 850 or len(q) > 150 or len(p) + len(q) > 960:
                    stats["width"] += 1
                    continue
                if not set(p + q) <= permitted:
                    stats["unsupported_print"] += 1
                    continue
                norms = tuple(map(corpus.signature, (p, q)))
                if not all(norms):
                    stats["empty"] += 1
                    continue

                def hit(screen):
                    return any(screen.bad_field(x) for x in norms)

                if hit(first):
                    stats["prior"] += 1
                    continue
                later = hit(recent)
                if later:
                    stats["continuation"] += 1
                rank = c.digest("letter-parts-30270501\0" + lang + "\0" + pub)
                row = dict(
                    rank=rank,
                    key=pub,
                    lang=lang,
                    title=c.digest(title),
                    p=p,
                    q=q,
                    second=later,
                )
                if pub in surfaces:
                    raise ValueError("Duplicate question")
                surfaces.add(pub)
                yield row, item
    yield None, stats


def reserve(entries, lang, permitted, guards):
    *pool, (_, totals) = proposals(entries, lang, permitted, *guards)
    choices = {}
    for r, detail in sorted(pool, key=lambda pair: pair[0]["rank"]):
        choices.setdefault(r["title"], (r, detail))
    totals["eligible"] = len(pool)
    totals["titles"] = len(choices)
    selected = []
    references = []
    for r, source in list(choices.values())[:128]:
        selected.append(r)
        # References never affect passage eligibility or rank.
        refs = [abc.tidy(a["text"]) for a in source["answers"]]
        references.append(dict(lang=lang, rank=r["rank"], gold=refs))
    counts = Counter(k for r in selected for k in r["p"] + r["q"])
    totals.update(
        selected=len(selected),
        continuation_in_panel=sum(v["second"] for v in selected),
        outside=sum(v for k, v in counts.items() if k not in abc.IDS),
        chars=sum(counts.values()),
    )
    return (
        selected,
        references,
        dict(
            counts=totals,
            held={k: counts[k] for k in abc.HELD},
            withheld_rows=sum(
                bool(set(abc.HELD) & set(v["p"] + v["q"])) for v in selected
            ),
        ),
    )


def training(path, lang, guard):
    count = Counter()
    source = []
    excluded = set(abc.HELD)
    allowed = set(abc.SYMBOLS) - excluded
    for i, sentence in sentences(path, TEXTS[lang]):
        count["sentences"] += 1
        if guard.bad_field(corpus.signature(sentence)):
            count["overlap"] += 1
            continue
        count["withheld"] += sum(1 for k in sentence if k in excluded)
        count["unsupported"] += sum(1 for k in sentence if k not in abc.IDS)
        for j, (ok, letters) in enumerate(
            itertools.groupby(sentence, key=allowed.__contains__)
        ):
            if ok:
                run = "".join(letters).strip()
                if len(run) < WIDTH:
                    continue
                if guard.bad_field(corpus.signature(run)):
                    count["part_overlap"] += 1
                    continue
                assert not (excluded & set(run))
                count["windows"] += len(run) + 1 - WIDTH
                source.append(dict(lang=lang, i=i, part=j, text=run))
    count["eligible_runs"] = len(source)
    assert source
    return source, count


def main(protocol, parent, new):
    assert protocol == s.PLAN and parent == FIRST and new == SECOND
    t, b = s.begin(
        "population",
        s.R / "reserve.py",
        s.R / "fetch.py",
        course.s.path("course"),
        enroll.s.path("course"),
        *course.CODE,
        *enroll.CODE,
        *FACES.values(),
        *TRAIN,
        "research/vision_paths.py",
    )
    path = c.check(raw_root() / "mlqa/MLQA_V1.zip", MLQA)
    shared = fonts()
    sources = {}
    practice = {}
    for f, url, id_ in fetch.files():
        if fetch.fingerprint(f.read_bytes()) != id_:
            raise ValueError("Source changed")
        sources[url] = dict(sha256=c.sha(f), blob=id_)
        if f.suffix == ".conllu":
            practice[f.name[:2]] = f
    assert set(practice) == set(TEXTS)
    guards = prior()
    questions, refs, tallies, origins = [], [], {}, {}
    ownership = {}
    for lang in TEXTS:
        origins[lang], entries = body(path, lang)
        pair, keys, stats = reserve(entries, lang, shared, guards)
        tallies[lang] = stats
        questions.extend(pair)
        refs.extend(keys)
        ownership[lang] = {v["key"] for v in pair}
    lessons.Exclude.bad_field.cache_clear()
    del guards
    overlaps = {
        a + "_" + b_: len(ownership[a] & ownership[b_])
        for a, b_ in itertools.combinations(TEXTS, 2)
    }
    safe = lessons.Exclude([], enroll.fields(questions))
    count = {}
    lines = []
    for lang, source in practice.items():
        runs, count[lang] = training(source, lang, safe)
        lines += runs
    evidence = abc.components(k for v in lines for k in v["text"])
    assert len(questions) == len(refs)
    usable = all(v["counts"]["selected"] >= 64 for v in tallies.values())
    print(tallies, overlaps, usable, flush=True)
    print("training", count, evidence, flush=True)
    files = {
        name: c.rows(s.W / name, values)
        for name, values in [(PAGES, questions), (REFS, refs), (COURSE, lines)]
    }
    s.finish(
        "population",
        t,
        b,
        files=files,
        inputs=sources,
        mlqa=MLQA,
        members=origins,
        counts=tallies,
        passages=len(questions),
        linked=overlaps,
        training=count,
        components=evidence,
        qualified=usable,
        first=parent,
        second=new,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
