"""Structural source checks for one unsplit question. No fitted reader or grades."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import chain

from research.answer_bridge import population as old

from .study import key

norm, flat = old.norm, old.flat
LIMIT = 256 - 96 - 1


def names(article, subject):
    # The release sometimes disambiguates a title by adding a qualifier.
    return article == subject or (
        article.startswith(subject + " (") and article.endswith(")")
    )


def extract(raw, counts):
    if raw["type"] not in {"inference", "compositional"}:
        counts["other_type"] += 1
        return
    facts = raw["evidences"]
    cites = raw["supporting_facts"]
    if len(facts) != 2 or len(cites) != 2 or not all(len(z) == 3 for z in facts):
        counts["shape"] += 1
        return
    a, b = facts
    first, second = cites
    titles = [first[0], second[0]]
    if not all(
        names(title, x[0]) for title, x in zip(titles, facts, strict=True)
    ) or norm(titles[0]) == norm(titles[1]):
        counts["title"] += 1
        return
    if a[2] != b[0] or b[2] != raw["answer"]:
        counts["chain"] += 1
        return
    docs = []
    for title, idx in cites:
        items = [p for name, p in raw["context"] if name == title]
        if len(items) != 1 or not isinstance(idx, int) or not 0 <= idx < len(items[0]):
            counts["address"] += 1
            return
        docs.append(flat("".join(items[0])))
    p, r = docs
    q, x, y = map(flat, (raw["question"], a[2], b[2]))
    if (
        x not in p
        or y not in r
        or not norm(q)
        or not norm(x)
        or not norm(y)
        or norm(x) == norm(y)
        or norm(p) == norm(r)
    ):
        counts["target"] += 1
        return
    if max(map(len, (x, y))) > 96 or len(q) > LIMIT or len(p) + len(r) + 1 > 4096:
        counts["size"] += 1
        return
    if norm(x) in norm(q) or norm(y) in norm(q) or norm(y) in norm(p):
        counts["visible"] += 1
        return
    return dict(
        id=raw["_id"],
        source="wiki",
        first=p,
        second=r,
        whole=q,
        entity=x,
        final=y,
        titles=titles,
        relation=b[1],
        kind=raw["type"],
        aliases=[],
    )


def texts(x):
    return x["first"], x["second"], x["whole"]


def history(questions, paragraphs):
    docs = set(map(norm, paragraphs))
    return set(map(norm, questions)), old.Runs(sorted(docs)), docs


def accepted(source, counts, guard, exclude, indices, printer=None):
    for raw in source:
        counts["total"] += 1
        r = extract(raw, counts)
        if not r:
            continue
        if any(norm(k) in exclude for k in r["titles"]):
            counts["title_overlap"] += 1
            continue
        p, t, q = texts(r)
        if any(norm(q) in qs for qs, _, _ in indices):
            counts["question"] += 1
            continue
        if any(
            x in docs or library.hit(x)
            for x in map(norm, (p, t))
            for _, library, docs in indices
        ):
            counts["passage"] += 1
            continue
        if any(guard.overlaps(x) for x in (p, t, q)):
            counts["protected"] += 1
            continue
        if printer and any(printer.stamp(c) is None for c in set(p + t + q)):
            counts["print"] += 1
            continue
        counts["kept"] += 1
        yield r


def identities(x):
    return (
        set(map(norm, x["titles"])),
        set(map(norm, old.bodies(x))),
        {norm(x["whole"])},
    )


def pairs(source, split, limit):
    if split not in ("train", "dev"):
        raise ValueError(split)
    rows = sorted(source, key=lambda r: key(split, r["id"]))
    assert len({r["id"] for r in rows}) == len(rows)
    used = set()
    banned = [set(), set(), set()]
    inventory = [identities(x) for x in rows]

    def free(i):
        return i not in used and not any(
            a & b for a, b in zip(inventory[i], banned, strict=True)
        )

    per = defaultdict(list)
    for i, x in enumerate(rows):
        per[x["relation"]].append(i)
    for i, x in enumerate(rows):
        if not free(i):
            continue
        for j in per[x["relation"]]:
            if j <= i or not free(j):
                continue
            y = rows[j]
            if any(a & b for a, b in zip(inventory[i], inventory[j], strict=True)):
                continue
            if not old.compatible(x, y, True) or norm(x["entity"]) == norm(y["entity"]):
                continue
            used.update((i, j))
            if split == "dev":
                for a, b, c in zip(banned, inventory[i], inventory[j], strict=True):
                    a.update(b | c)
            yield [x, y]
            if len(used) >= limit * 2:
                return
            break


def observed(squad):
    rows = list(chain.from_iterable(squad))
    return history([r["whole"] for r in rows], [p for r in rows for p in old.bodies(r)])


def report(squad):
    rows = list(chain.from_iterable(squad))
    return dict(
        pairs=len(squad),
        types=dict(Counter(r["kind"] for r in rows)),
        targets=len({norm(r["final"]) for r in rows}),
        intermediate_in_second=sum(r["entity"] in r["second"] for r in rows),
        titles=len({norm(t) for r in rows for t in r["titles"]}),
        relations=len({r["relation"] for r in rows}),
    )
