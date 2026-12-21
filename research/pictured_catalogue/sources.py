"""Freeze old and new pictures, keeping the title ledgers away from inference."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo
import sys
from radial.stream_folio import png
from equisymbol.visual_dialogue import pictured_catalogue as m
from research.reading_intention import choose as older
from . import questions, study as s
from .study import c
from research.reading_intention.choose import consultation, old, ink, v


def rank(k):
    return c.digest(f"pictured-catalogue/{s.SEED}/" + k)


def request(head, tag, key):
    for language, pairs in zip(("en", "zh"), (questions.EN, questions.ZH), strict=True):
        assert len(pairs) == 16
        for i, form in enumerate(pairs[tag]):
            line = form.replace("@", head)
            if not all(ink.supported(line, face) for face in (False, True)):
                raise ValueError("Bad font")
            damage = 1 + int(rank(f"damage/{key}/{language}/{i}")[:10], 16) % 31
            row = dict(text=line, serif=True, damage=damage, lang=language, task=i + 1)
            yield row | dict(question=ink.visual_hash(old.vl.student_photo(row)))


def fresh(book, prior):
    titles, families, shapes = consultation.blocked()
    for x in [*consultation.source(older.FACTS), *prior]:
        titles.add(c.identity(x["title"]))
        families.add(x["family"])
        shapes.update(x["rows"])
    keys = sorted(
        (rank("subject/" + k), k)
        for k, entry in old.vl.scan(v.CATALOGUE)
        if v.han(entry.head) and len(v.pictures(entry)) >= 3
    )
    counts = dict(
        earlier_heads=len(titles),
        earlier_families=len(families),
        earlier_rows=len(shapes),
        candidates=len(keys),
    )
    misses = Counter()
    rows = []
    for key, k in keys:
        if len(rows) == 128:
            break
        a = book.lookup(k)
        if a.group in families or c.identity(a.head) in titles:
            misses["family or title"] += 1
            continue
        try:
            table, _ = v.table(book, a)
            if shapes.intersection(r.ink.digest for r in old.pages.slots(table)):
                misses["repeated row"] += 1
                continue
            case = old.history.case(a, table, key)
            if isinstance(case, str):
                misses[case] += 1
                continue
            entry, _ = case
            tag = len(rows) % 16
            pairs = list(request(a.head, tag, key))
            assert len({q["question"] for q in pairs}) == 4
        except ValueError as exc:
            if not str(exc).startswith(
                (
                    "No ink",
                    "No visible glyph",
                    "Use more compact",
                    "A page has one",
                    "Cluster beginning",
                    "Use a shorter glyph",
                    "Bad font",
                )
            ):
                raise
            misses["unprintable"] += 1
            continue
        rows.append(dict(entry, form=tag, questions=pairs))
        families.add(entry["family"])
        titles.add(c.identity(entry["title"]))
        shapes.update(entry["rows"])
    counts.update(
        checked=len(rows) + sum(misses.values()),
        rejected=misses,
        qualified=len(rows) >= 64,
    )
    return rows, counts


def project(tables, folder):
    visible = []
    refs = []
    seen = set()
    inventory = {}
    totals = {}
    history = set()
    with ZipFile(folder / "questions.zip", "x") as z:
        for cohort, rows in tables.items():
            stages, words = Counter(), set()
            for i, r in enumerate(rows):
                assert r["family"] not in history
                history.add(r["family"])
                qlist = [q for q in r["questions"] if q["task"] in (1, 2)]
                assert [(q["lang"], q["task"] == 2) for q in qlist] == s.PRESENTATIONS
                for q in qlist:
                    im = old.vl.student_photo(q)
                    rgb = ink.visual_hash(im)
                    assert rgb == q["question"] and rgb not in seen
                    seen.add(rgb)
                    words.add(c.identity(q["text"]))
                    raw = png(im)
                    key = c.digest(raw)
                    case = rank("case/" + key)
                    z.writestr(ZipInfo(key + ".png"), raw)
                    visible.append(dict(id=case, rgb=rgb, png=key))
                    refs.append(
                        dict(
                            id=case,
                            cohort=cohort,
                            ordinal=i,
                            rank=r["rank"],
                            family=r["family"],
                            title=r["title"],
                            captioned=r["images"]["clear"],
                            rows=r["rows"],
                            form=r["form"],
                            wording=q["text"],
                            reverse=q["task"] == 2,
                            language=q["lang"],
                        )
                    )
                    stages[len(r["rows"])] += 1
            inventory[cohort] = words
            totals[cohort] = dict(
                families=len(rows),
                questions=4 * len(rows),
                wordings=len(words),
                observations_by_page_rows={str(k): v for k, v in stages.items()},
            )
    # This channel is source-only even in execution order.
    visible.sort(key=lambda q: q["id"])
    dup = len(inventory["previous"] & inventory["transfer"])
    if dup:
        raise ValueError("A previous request reappeared in the transfer panel")
    files = {
        "sources.jsonl.gz": c.rows(folder / "sources.jsonl.gz", visible),
        "references.jsonl.gz": c.rows(folder / "references.jsonl.gz", refs),
        "questions.zip": c.sha(folder / "questions.zip"),
    }
    return dict(
        total=len(visible),
        panels=totals,
        common_photos=0,
        common_questions=dup,
        files=files,
    )


def source(plan, proof):
    t = s.begin("sources")
    if plan != s.PLAN or proof != s.PROOF or s.REQUESTS.exists():
        raise ValueError("Source registration")
    prior = older.panel(s.PAST)
    assert len(prior) == 128
    bindings = {
        **older.pins(),
        **c.common(),
        **c.pins(
            [
                s.A / "protocol.md",
                s.A / "bounds.md",
                s.A / "proof.json",
                s.R / "__init__.py",
                s.R / "study.py",
                s.R / "sources.py",
                s.R / "questions.py",
                c.M / "catalogue_law.py",
                c.M / "pictured_catalogue.py",
                c.M / "chronology.py",
                c.M / "visual_order.py",
                c.M / "picture_memory.py",
                "research/formal/VisibleCatalogue.lean",
                "research/check_stream_theory.py",
                older.SOURCE,
                older.E / "result.json",
                "research/stream_shelf.py",
                m.chronology.INDEX,
            ]
        ),
    }
    assert (
        bindings[str(older.E / "result.json")] == s.SCORED
        and bindings[str(older.SOURCE)] == s.PAST
    )
    s.W.mkdir(parents=True, exist_ok=True, mode=0o700)
    with v.library() as book:
        names = m.titles(book)
        idx = m.index(names)
        fresh_rows, survey = fresh(book, prior)
        # Single Han headings in the selection must map to their own page.
        for name in names:
            assert book.lookup(name).head == name
        assert all(row["title"] in names for row in prior + fresh_rows)
        inventory = dict(
            digest=c.digest(c.orjson.dumps(names)),
            titles=len(names),
            segmentations={str(k): v for k, v in Counter(idx.paths).items()},
            paths=sum(idx.paths),
            nodes=len(idx.nodes),
            horizon=idx.horizon,
        )
        with TemporaryDirectory(dir=s.W) as tmp:
            folder = Path(tmp) / "materials"
            folder.mkdir()
            detail = project(dict(previous=prior, transfer=fresh_rows), folder)
            c.verify(bindings)
            folder.rename(s.REQUESTS)
    s.publish("sources", t, bindings, **detail, inventory=inventory, survey=survey)
    print(detail["panels"], inventory, survey)


if __name__ == "__main__":
    source(*sys.argv[1:])
