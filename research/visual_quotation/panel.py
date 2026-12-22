"""Lock two requests for each further title before restoring the reader."""

from collections import Counter
import sys

from equisymbol.visual_dialogue import ink, volume
from radial.stream_folio import Glyph
from research.consultation import choose as before
from research.visual_library import choose as lib, phrasing
from . import study as s
from .study import c

REQUESTS = s.W / "questions.jsonl.gz"
REFERENCES = s.W / "references.jsonl.gz"
COUNT = 64
SHOW = (
    (
        "How was {w} written in {f}? Show the actual form.",
        "“{w}”的{f}怎么写？请给我看原字形。",
    ),
    ("What does the {f} version of {w} look like?", "我想看看“{w}”的{f}。"),
    ("Could I see {w} as it appears in {f}?", "能把“{w}”的{f}给我看看吗？"),
    (
        "I need the {f} form of {w} from the book.",
        "请找出“{w}”这个字的{f}，给出书中的字形。",
    ),
)
QUOTE = (
    ("What does the dictionary list as the {f} for {w}?", "词典中“{w}”的{f}是什么？"),
    ("Please show me the {f} in the entry on {w}.", "给我看看“{w}”这个词条的{f}。"),
    (
        "I want to check the {f} of {w}. What is printed there?",
        "我想查“{w}”的{f}，书中是怎样写的？",
    ),
    (
        "What did the author put for {f} under {w}?",
        "在“{w}”这一条里，作者写的{f}是什么？",
    ),
)


def rank(*items):
    return c.digest(c.orjson.dumps([s.SEED, *items]))


def ask(word, field, pool, k, key):
    focus = phrasing.NAMES[field][k]
    which = int(rank("wording", key, field)[:12], 16) % 4
    text = (SHOW if pool == "sign" else QUOTE)[which][k].format(w=word, f=focus)
    if not all(ink.supported(text, t) for t in (False, True)):
        return
    q = dict(
        text=text,
        language=("en", "zh")[k],
        damage=1 + int(rank("photo", key, field)[:11], 16) % 31,
    )
    q["image"] = ink.visual_hash(before.photograph(q))
    return q


def candidate(page, table, pool, kind, number, key):
    by = {row.field: row for row in table.rows if len(row.addresses) == 1}
    if pool == "sign":
        pair = tuple(k for k in by if k in volume.STAGES)[:2]
    else:
        facts = [k for k, r in by.items() if r.reading]
        pair = next((p for p in lib.KINDS[kind] if set(p) <= set(facts)), ())
    if len(pair) != 2:
        return "no visible pair"
    answers = []
    qs = []
    for j, k in enumerate(pair):
        q = ask(page.head, k, pool, (number + j) % 2, key)
        if not q:
            return "unprintable question"
        qs.append(q)
        row = by[k]
        answers.append(
            dict(
                field=k, address=row.addresses[0], text=row.reading, ink=row.ink.digest
            )
        )
    assert (
        len(set(x["image"] for x in qs)) == 2 and answers[0]["ink"] != answers[1]["ink"]
    )
    if pool == "word":
        a, b = [c.normalize(x["text"]) for x in answers]
        if not a or not b or a in b or b in a:
            return "answer overlap"
        if any(
            t == c.normalize(page.head) or any(t in c.normalize(q["text"]) for q in qs)
            for t in (a, b)
        ):
            return "in prompt"
    picture, boxes = table.render()
    if any(
        Glyph.from_image(picture.crop(b)) != r.ink
        for r, b in zip(table.rows, boxes, strict=True)
    ):
        raise ValueError("Cropped value differs")
    return (
        dict(
            rank=key,
            family=page.group,
            title=page.head,
            ordinal=number,
            kind=kind,
            pool=pool,
            sheet=ink.visual_hash(picture),
            questions=qs,
            rows=[r.ink.digest for r in table.rows],
        ),
        dict(rank=key, answers=answers),
    )


def exclude():
    heads, families, pictures = before.blocked()
    # Require the full previous roster, including its roles that did not use drawings.
    prior = before.source(s.OLD)
    teach = lib.source(s.TRAIN, "fit")
    for old in prior + teach:
        heads.add(c.identity(old["title"]))
        families.add(old["family"])
        pictures.update(old.get("rows", []))
    return heads, families, pictures


def candidates():
    headers, families, pictures = exclude()
    count = dict(identities=len(headers), families=len(families), images=len(pictures))
    pools = {
        k: sorted([(rank(k, t), t) for _, t in rows], reverse=True)
        for k, rows in lib.candidates().items()
    }
    count["available"] = {k: len(items) for k, items in pools.items()}
    rejected = Counter()
    panel = []
    refs = []
    with volume.library() as book:
        for pool in ("sign", "word"):
            keys = ("sign",) if pool == "sign" else tuple(lib.KINDS)
            accepted = 0
            while accepted < COUNT and any(pools[k] for k in keys):
                for kind in keys:
                    while accepted < COUNT and pools[kind]:
                        key, entry = pools[kind].pop()
                        page = book.lookup(entry)
                        assert page is not None
                        if page.group in families or c.identity(page.head) in headers:
                            rejected[pool + " used family"] += 1
                            continue
                        try:
                            table, _ = volume.table(book, page)
                            marks = {
                                row.ink.digest
                                for row in table.rows
                                if row.field in volume.STAGES
                            }
                            item = (
                                "repeated form"
                                if marks & pictures
                                else candidate(page, table, pool, kind, accepted, key)
                            )
                        except ValueError as e:
                            if not str(e).startswith(
                                (
                                    "Use more compact",
                                    "A page has one",
                                    "Cluster beginning",
                                    "Use a shorter glyph",
                                    "No visible glyph",
                                )
                            ):
                                raise
                            item = "unrenderable"
                        if isinstance(item, str):
                            rejected[pool + " " + item] += 1
                            continue
                        x, y = item
                        accepted += 1
                        panel.append(x)
                        refs.append(y)
                        pictures.update(marks)
                        headers.add(c.identity(page.head))
                        families.add(page.group)
                        break
            print("selected", pool, accepted, flush=True)
    assert (
        len({r["family"] for r in panel})
        == len({r["sheet"] for r in panel})
        == len(panel)
    )
    assert len({q["image"] for r in panel for q in r["questions"]}) == 2 * len(panel)
    return panel, refs, count, rejected


def requests(info):
    if not info["qualified"]:
        raise ValueError("Incomplete source enrolment")
    rows = list(c.consume(REQUESTS, info["files"]["questions"]))
    assert summary(rows) == info["cases"]
    return rows


def pictured(question, view):
    if view == "typed":
        return ink.snapshot(question["text"])
    if view != "picture":
        raise ValueError(view)
    return before.photograph(question)


def summary(panel):
    return [
        dict(
            i=i,
            rank=r["rank"],
            pool=r["pool"],
            kind=r["kind"],
            family=c.digest(r["family"].encode()),
            page=r["sheet"],
            labels=[
                dict(
                    lang=q["language"],
                    views=[
                        ink.visual_hash(pictured(q, k)) for k in before.PRESENTATIONS
                    ],
                )
                for q in r["questions"]
            ],
        )
        for i, r in enumerate(panel)
    ]


def main(key):
    t = s.start("panel")
    if key != s.METHOD:
        raise ValueError(key)
    b = (
        before.pins()
        | s.bind(s.R / "panel.py", c.M / "volume.py")
        | {str(before.SOURCE): s.OLD}
    )
    old = before.source(s.OLD)
    earlier = summary(old)
    panel, refs, count, rejected = candidates()
    new = summary(panel)
    assert len({r["family"] for r in earlier + new}) == len(earlier) + len(new)
    assert len(
        {v for r in earlier + new for q in r["labels"] for v in q["views"]}
    ) == 4 * (len(earlier) + len(new))
    files = dict(questions=c.rows(REQUESTS, panel), references=c.rows(REFERENCES, refs))
    groups = Counter(r["pool"] for r in panel)
    s.end(
        "panel",
        t,
        b,
        prior=s.OLD,
        earlier=earlier,
        cases=new,
        by_type=Counter(r["kind"] for r in panel),
        groups=groups,
        excluded=count,
        attempts=rejected,
        qualified=groups == dict(sign=COUNT, word=COUNT),
        files=files,
        order=c.digest(c.orjson.dumps([r["rank"] for r in panel])),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
