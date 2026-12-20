"""Rank title families before fitting. The lookup path receives only a picture."""

from __future__ import annotations

from collections import Counter, deque
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

from equisymbol.visual_dialogue import volume as v, ink
from radial.stream_folio import Glyph
from research.stream_shelf import scan
from research.visual_dialogue import common as c, corpus
from . import phrasing
from .shapes import choose

E = c.BASE / "visual-library"
W = c.HOME / "visual-library"
R = Path("research/visual_library")
SOURCE = W / "requests"
PLAN = "8773b5ea34706b7f94409e36e3b717b40e3dc4c4c66ed0af9b47377f45453cf5"
GENERAL = "2ce318888d859f7f13a87c11b5bf0a06a368e3361e774f102b56986686ae1d37"
FILES = [R / n for n in ("choose.py", "phrasing.py", "shapes.py")] + [
    c.M / "volume.py",
    "research/stream_shelf.py",
    "radial/stream_shelf.py",
    "radial/stream_folio.py",
    c.R / "corpus.py",
]

# Traverse each field type once per round. Choose the first visible pair
# with no identical physical values. Prioritize scarce, book-derived groups.
KINDS = {
    "book": (
        ("entry", "origin"),
        ("entry", "parts"),
        ("entry", "base"),
        ("entry", "source form"),
    ),
    "root": (
        ("root form", "source form"),
        ("root", "root gloss"),
        ("examples", "language"),
        ("root form", "origin"),
        ("ancestor", "source language"),
    ),
    "affix": (("meaning", "type"),),
    "borrowing": (("source language", "source form"),),
    "composition": (("parts", "base"), ("prefix", "base"), ("suffix", "base")),
    "history": (
        ("origin", "parts"),
        ("origin", "formation"),
        ("origin", "source form"),
    ),
}
LENGTHS = {"review": {"sign": 128, "word": 96}, "fit": {"sign": 2048, "word": 2048}}
names = ("fit", "review", "references")


def checks():
    files = {
        **c.common(),
        **c.pins(FILES),
        str(c.E / "training.json"): GENERAL,
        str(E / "protocol.md"): PLAN,
        str(c.BASE / "shelf/fit.json"): v.DIGEST,
    }
    c.verify(files)
    return files


def candidates():
    pools = {k: [] for k in ("sign", *KINDS)}
    for j, (key, page) in enumerate(scan(v.CATALOGUE)):
        if v.han(page.head) and len(v.pictures(page)) >= 2:
            if any(k == "Mandarin" for k, _ in v.facts(page)):
                pools["sign"].append((v.rank("sign/" + key), key))
        elif re.fullmatch("[A-Za-z*-]{1,26}", page.head) and re.search(
            "[A-Za-z]", page.head
        ):
            roles = {k for k, _ in v.facts(page)}
            if len(roles) >= 2:
                for kind, types in KINDS.items():
                    if any(a in roles and b in roles for a, b in types):
                        pools[kind].append((v.rank(kind + "/" + key), key))
    assert j + 1 == 484756
    return {k: deque(sorted(rows)) for k, rows in pools.items()}


def drawn(p):
    # The hit labels and section names are private. All baselines see the
    # identical page and can only draw available rectangles or stop.
    out = {}
    for condition in ("clear", "rotate", "blind"):
        shifted = p.rotated() if condition == "rotate" else p
        image, boxes = shifted.render(labels=condition != "blind")
        for box, row in zip(boxes, shifted.rows, strict=True):
            if row.ink != Glyph.from_image(image.crop(box)):
                raise ValueError("A row has changed during printing")
        out[condition] = ink.visual_hash(image)
    assert len(set(out.values())) == 3
    return out


def student_photo(q):
    return ink.snapshot(q["text"], serif=q["serif"], damage=q["damage"])


def project(book, page, pool, kind, rank, held, count):
    p, omitted = v.table(book, page)
    fields = {x.field: x for x in p.rows}
    if pool == "sign":
        available = sorted(
            set(fields).intersection(v.STAGES),
            key=lambda s: v.rank("stage/" + page.head + "/" + s),
        )
        if len(available) < 2 or "Mandarin" not in fields:
            count["no printed pair"] += 1
            return
        targets = available[:2]
    else:
        targets = next(
            (list(pair) for pair in KINDS[kind] if set(pair) <= set(fields)), None
        )
        if not targets:
            count["no printed pair"] += 1
            return
    possible = [
        name for name in fields if name in phrasing.NAMES and name not in v.STAGES
    ]
    extra = possible[choose(rank + "/extra") % len(possible)] if possible else None
    body = dict(
        title=page.head,
        rank=rank,
        pool=pool,
        kind=kind,
        family=page.group,
        targets=targets,
        extra=extra,
    )
    questions = []
    for i, q in enumerate(phrasing.questions(body, held)):
        code = choose(rank + "/photo/" + str(i))
        if not ink.supported(q["text"], held) or not ink.supported(q["text"]):
            count["unprintable question"] += 1
            return
        q.update(serif=held, damage=1 + code % 31 if held or code % 4 == 1 else 0)
        q["question"] = ink.visual_hash(student_photo(q))
        q["address"] = [p.receive(fields[f].ink) for f in q["fields"]]
        q["marks"] = [fields[f].ink.digest for f in q["fields"]]
        assert all(k for k in q["address"])
        questions.append(q)
    assert len(questions) == (4 if held else 2)
    image = drawn(p) if held else {"clear": ink.visual_hash(p.render()[0])}
    return dict(
        **body,
        omitted=omitted,
        questions=questions,
        images=image,
        catalogue=v.normalized(page.head),
        rows=[x.ink.digest for x in p.rows],
        sources=sorted({address["source"] for x in p.rows for address in x.addresses}),
        drawings=[x.ink.digest for x in p.rows if x.field in v.STAGES],
    )


def roster():
    old = corpus.training(GENERAL)
    old_title = {r["head"] for r in old if r.get("head")}
    old_group = {r["family"] for r in old if r.get("family")}
    del old
    selected = {}
    seen = set()
    families = set()
    held_ink = set()
    census = {}
    with v.library() as book:
        pools = candidates()
        census["candidate_memberships"] = {k: len(y) for k, y in pools.items()}
        print("ranked", census, flush=True)
        for split, budget in LENGTHS.items():
            held = split == "review"
            accepted = []
            count = Counter()
            for pool, n in budget.items():
                kinds = ("sign",) if pool == "sign" else tuple(KINDS)
                actual = 0
                while actual < n and any(pools[k] for k in kinds):
                    for k in kinds:
                        while actual < n and pools[k]:
                            rank, title = pools[k].popleft()
                            if title in seen:
                                count["used title"] += 1
                                continue
                            page = book.lookup(title)
                            if page.group in families:
                                count["used family"] += 1
                                continue
                            if held and (
                                page.group in old_group
                                or c.identity(page.head) in old_title
                            ):
                                count["prior supervised subject"] += 1
                                continue
                            if not ink.supported(page.head) or "<|" in page.head:
                                count["title print"] += 1
                                continue
                            try:
                                item = project(book, page, pool, k, rank, held, count)
                            except ValueError as ex:
                                if str(ex).startswith(
                                    (
                                        "No ink",
                                        "No visible glyph",
                                        "Use more compact",
                                        "A page has one",
                                        "Cluster beginning",
                                        "Use a shorter glyph",
                                    )
                                ):
                                    count["cannot draw"] += 1
                                    continue
                                raise
                            if item is None:
                                continue
                            if held_ink.intersection(item["drawings"]):
                                count["shared held drawing"] += 1
                                continue
                            if held:
                                held_ink.update(item["drawings"])
                            seen.add(title)
                            families.add(page.group)
                            item["ordinal"] = len(accepted)
                            accepted.append(item)
                            actual += 1
                            if len(accepted) % 256 == 0:
                                print(split, len(accepted), flush=True)
                            break
            selected[split] = accepted
            census[split] = dict(
                pools=Counter(r["pool"] for r in accepted),
                strata=Counter(r["kind"] for r in accepted),
                excluded=count,
                questions=sum(len(r["questions"]) for r in accepted),
                slots=Counter(len(r["rows"]) for r in accepted),
                omitted_fields=Counter(s for r in accepted for s in r["omitted"]),
                drawings=sum(len(r["drawings"]) for r in accepted),
                source_documents=Counter(s for r in accepted for s in r["sources"]),
                family_order=c.digest(c.orjson.dumps([r["rank"] for r in accepted])),
            )
    assert len(seen) == len(families) == sum(map(len, selected.values()))
    return selected, census


def pack(item):
    return {
        **{
            k: item[k]
            for k in (
                "rank",
                "title",
                "pool",
                "kind",
                "family",
                "ordinal",
                "images",
                "rows",
            )
        },
        "questions": [
            {k: q[k] for k in ("zh", "variant", "text", "damage", "serif", "question")}
            for q in item["questions"]
        ],
    }


def build(pin):
    clock = c.start()
    if pin != PLAN:
        raise ValueError("Wrong enrollment rule")
    files = checks()
    if (E / "requests.json").exists() or SOURCE.exists():
        raise FileExistsError(SOURCE)
    W.mkdir(exist_ok=True, parents=True)
    chosen, stats = roster()
    fit, review = chosen["fit"], chosen["review"]
    assert not {s["question"] for r in fit for s in r["questions"]}.intersection(
        s["question"] for r in review for s in r["questions"]
    )
    assert not {g for r in fit for g in r["drawings"]}.intersection(
        g for r in review for g in r["drawings"]
    )
    with TemporaryDirectory(dir=W) as tmp:
        dest = Path(tmp) / "sealed"
        dest.mkdir()
        hashes = {
            k: c.rows(dest / (k + ".jsonl.gz"), rows)
            for k, rows in zip(names, (fit, map(pack, review), review), strict=True)
        }
        c.verify(files)
        dest.rename(SOURCE)
    result = dict(files=hashes, bindings=files, census=stats, cost=c.cost(clock))
    print(
        "enrollment",
        c.save(E / "requests.json", result),
        stats,
        result["cost"],
        flush=True,
    )


def source(pin, part):
    if part not in ("fit", "review"):
        raise ValueError("Private scores require both sets of responses")
    info = c.read(E / "requests.json", pin)
    c.verify(info["bindings"])
    records = list(c.consume(SOURCE / (part + ".jsonl.gz"), info["files"][part]))
    assert (
        c.digest(c.orjson.dumps([r["rank"] for r in records]))
        == info["census"][part]["family_order"]
    )
    return records


if __name__ == "__main__":
    build(*sys.argv[1:])
