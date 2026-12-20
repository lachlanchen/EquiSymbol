"""Select still-unused subjects and preserve all requested views, before any model call."""

from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from equisymbol.visual_dialogue import volume as v, ink
from research.consultation import choose as consultation
from research.illustrated_order import choose as old
from research.visual_dialogue import common as c
from research.visual_retention import selection as extra
from .reserve import HELD

BASE = "reading-intention"
E = c.BASE / BASE
W = c.HOME / BASE
D = W / "panel"
R = Path("research/reading_intention")
SOURCE = E / "sources.json"
RULE = "b106485b0f864f0717ca26a04f3285bd1875498a4d26cd91beea7f2bde04d5dd"
METHOD = "b180ec7f9be5c2130b07b843572ab8c60d91ff6e698141d822f0c74517140c60"
FACTS = "d8c0b6a59268e820751cc6b82db3ee1461ea0b2212f168e635ea2e36c66bbcaa"
GENERAL = "4deb16cabf0ee927df4453bd2a33a81750f47a5a00b5cd86c815c2b5b0c63352"
ORIGINAL = "8d1cb0f0dcb2b705cba4c84b52c8ce66fb12855557e58b481708dd1f07200778"
CPU = "8ba64f8a491b96de04855a8502ff66131d8ed15fbc0dc520ebf8f378d9f4cc85"
SEED = 1200390
LIMIT = 128
GROUPS = ("fresh", "reused", "ordinary", "word", "sign", "facts", "general")
LABELS = (1, 2, 0)


def pins():
    files = {
        **consultation.pins(),
        **c.pins([R / "reserve.py", R / "choose.py", extra.C / "selection.py"]),
        str(consultation.SOURCE): FACTS,
        str(extra.E / "sources.json"): GENERAL,
        str(old.E / "fit.json"): ORIGINAL,
        str(old.E / "result.json"): CPU,
        str(E / "protocol.md"): RULE,
        str(E / "method.md"): METHOD,
    }
    c.verify(files)
    return files


def order(tag):
    return c.digest(BASE + "/" + str(SEED) + "/" + tag)


def prompts(entry, rank, form):
    for lang, groups in zip(("en", "zh"), HELD, strict=True):
        for j, s in enumerate(groups[form]):
            line = s.replace("@", entry.head)
            if not all(ink.supported(line, face) for face in (False, True)):
                raise ValueError("Bad font")
            d = 1 + int(order(f"damage/{rank}/{lang}/{j}")[:10], 16) % 31
            yield dict(
                text=line,
                serif=True,
                damage=d,
                lang=lang,
                task=LABELS[j],
                question=ink.visual_hash(ink.snapshot(line, serif=True, damage=d)),
            )


def select():
    titles, clans, shapes = consultation.blocked()
    for x in consultation.source(FACTS):
        titles.add(c.identity(x["title"]))
        clans.add(x["family"])
        shapes.update(x["rows"])
    keys = sorted(
        (order("subject/" + k), k)
        for k, entry in old.vl.scan(v.CATALOGUE)
        if v.han(entry.head) and len(v.pictures(entry)) >= 3
    )
    prior = dict(
        names=len(titles), families=len(clans), rows=len(shapes), candidates=len(keys)
    )
    print("source eligibility", prior, flush=True)
    entries, targets, counts = [], [], Counter()
    with v.library() as book:
        for rank, k in keys:
            if len(entries) == LIMIT:
                break
            ent = book.lookup(k)
            if ent.group in clans or c.identity(ent.head) in titles:
                counts["used"] += 1
                continue
            try:
                table, _ = v.table(book, ent)
                if shapes.intersection(r.ink.digest for r in old.pages.slots(table)):
                    counts["seen row"] += 1
                    continue
                base = old.history.case(ent, table, rank)
                if isinstance(base, str):
                    counts[base] += 1
                    continue
                row, gold = base
                form = len(entries) % len(HELD[0])
                questions = list(prompts(ent, rank, form))
                if len({q["question"] for q in questions}) != 6:
                    raise ValueError("Ambiguous form")
            except ValueError as e:
                if not str(e).startswith(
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
                counts["unprintable"] += 1
                continue
            row.update(questions=questions, form=form, ordinal=len(entries))
            entries.append(row)
            targets.append(gold)
            titles.add(c.identity(ent.head))
            clans.add(ent.group)
            shapes.update(row["rows"])
    return (
        entries,
        targets,
        dict(
            prior=prior,
            rejected=counts,
            stages=Counter(str(x["counts"]) for x in targets),
        ),
    )


def build(rule, method):
    start = c.start()
    if (rule, method) != (RULE, METHOD) or SOURCE.exists() or D.exists():
        raise ValueError("Use a fresh, registered enrollment")
    files = pins()
    entries, targets, stats = select()
    W.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=W) as tmp:
        folder = Path(tmp) / "data"
        folder.mkdir()
        ids = {
            k: c.rows(folder / (k + ".jsonl.gz"), rows)
            for k, rows in (("questions", entries), ("references", targets))
        }
        c.verify(files)
        folder.rename(D)
    status = dict(
        bindings=files,
        files=ids,
        counts=stats,
        n=len(entries),
        qualified=len(entries) >= 64,
        order=c.digest(c.orjson.dumps([x["rank"] for x in entries])),
        cost=c.cost(start),
    )
    print("cohort", c.save(SOURCE, status), status["n"], stats, flush=True)


def panel(pin):
    current = c.read(SOURCE, pin)
    if current["bindings"] != pins() or not current["qualified"]:
        raise ValueError("Invalid source cohort")
    rows = list(c.consume(D / "questions.jsonl.gz", current["files"]["questions"]))
    if (
        current["order"] != c.digest(c.orjson.dumps([x["rank"] for x in rows]))
        or len(rows) != current["n"]
    ):
        raise ValueError("Wrong source order")
    return rows


def grouped(pin):
    for entry in panel(pin):
        for j, q in enumerate(entry["questions"]):
            key = "ordinary" if j % 3 == 2 else "fresh"
            yield key, entry, q, q["task"], q["lang"]
    for entry in old.inputs(consultation.LAST):
        for j, q in enumerate(entry["questions"]):
            yield "reused", entry, q, 1 + j % 2, ("en", "zh")[j // 2]
    for entry in old.vl.source(old.history.LIB, "review"):
        for q in entry["questions"]:
            yield entry["pool"], entry, q, 0, ("en", "zh")[int(q["zh"])]
    for entry in consultation.source(FACTS):
        for q in entry["questions"]:
            for printed in (False, True):
                pic = (
                    q["image"] if printed else ink.visual_hash(ink.snapshot(q["text"]))
                )
                yield (
                    "facts",
                    entry,
                    dict(
                        text=q["text"],
                        serif=printed,
                        damage=q["damage"] if printed else 0,
                        question=pic,
                    ),
                    0,
                    q["language"],
                )


def held(pin):
    for key, r, q, task, lang in grouped(pin):
        image = old.vl.student_photo(q)
        if ink.visual_hash(image) != q["question"]:
            raise ValueError("The registered photograph changed")
        source = dict(
            group=key,
            rank=r["rank"],
            family=r["family"],
            language=lang,
            tag=r.get("form"),
            picture=q["question"],
            wording=c.digest(q["text"]),
            task=task,
        )
        if key in ("fresh", "reused"):
            source["subject"] = r["title"]
        yield source, image, q["text"]
    general, path = extra.restore(GENERAL)
    with ZipFile(path) as z:
        for q in general:
            if q["views"]["picture"] is None:
                continue
            raw = z.read(q["png"] + ".png")
            image = ink.snapshot(raw)
            if (
                ink.visual_hash(image) != q["visual"]
                or c.digest(raw) != q["png"]
                or c.digest(q["text"]) != q["wording"]
            ):
                raise ValueError("General request changed")
            rank = order("control/" + str(q["i"]))
            yield (
                dict(
                    group="general",
                    rank=rank,
                    family=rank,
                    language=q["task"],
                    tag=None,
                    picture=q["visual"],
                    wording=q["wording"],
                    task=0,
                ),
                image,
                q["text"],
            )


if __name__ == "__main__":
    build(*sys.argv[1:])
