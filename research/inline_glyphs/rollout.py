"""Use the single archived lookup before testing the supplied page."""

from __future__ import annotations
from equisymbol.visual_dialogue import inline as m, library, columns, prompt
from research.visual_dialogue import device, responses as paths
from research.visual_library import ledger as old
from . import traces as log


def pictures(proc, r):
    asks = [
        prompt.Plane.prepare(proc, old.picture(q), prompt.ASK) for q in r["questions"]
    ]
    if len(asks) != 6:
        raise ValueError("Missing comparison")
    return asks


def headings(book, proc, trunk, delta, r, z, seen, counts):
    before = device.tick()
    asks = pictures(proc, r)
    ready = device.tick()
    titles = []
    for i in (0, 3):
        titles.extend(library.titles(trunk, proc, asks[i : i + 3], delta))
    written = device.tick()
    turns = []
    for q, title in zip(r["questions"], titles, strict=True):
        table, status = library.read_page(book, title)
        record = dict(limit=columns.MAX_TITLE, **paths.archive(z, seen, title))
        turns.append(dict(question=q["question"], title=record, status=status))
        counts["requests"] += 1
        counts[status] += 1
    end = device.tick()
    return dict(source=log.identity(r), turns=turns), dict(
        rank=r["rank"],
        prepare_s=ready - before,
        read_s=written - ready,
        lookup_and_archive_s=end - written,
    )


def jobs(trunk, proc, writer, asks, pages):
    physical = [(j, page) for j, page in enumerate(pages) if page is not None]
    answers = [None] * len(asks)
    if not physical:
        return answers
    photos = {}
    for start in range(0, len(physical), 3):
        subset = physical[start : start + 3]
        batch = []
        for j, page in subset:
            if id(page) not in photos:
                photos[id(page)] = library.photograph(proc, page)
            batch.append((asks[j], photos[id(page)], page))
        for (j, _), reply in zip(
            subset, m.generate(trunk, proc, writer, batch), strict=True
        ):
            answers[j] = reply
    return answers


def write(book, proc, trunk, writer, r, z, seen, counts, titles):
    before = device.tick()
    asks = pictures(proc, r)
    tables, statuses = zip(
        *(library.read_page(book, title) for title in titles), strict=True
    )
    ready = device.tick()
    actual = jobs(trunk, proc, writer, asks, tables)
    written = device.tick()
    given = log.supplied(book, r)
    offered = old.summary(given)
    pages = [None if page is None else old.summary(page) for page in tables]
    same = [p == offered for p in pages]
    supplied = jobs(
        trunk, proc, writer, asks, [None if shared else given for shared in same]
    )
    both = device.tick()
    turns = []
    for j, q in enumerate(r["questions"]):
        a = None
        if actual[j] is not None:
            a = dict(input=pages[j], answer=log.archive(z, seen, actual[j]))
            counts["actual"] += 1
        if same[j]:
            b = a
        else:
            b = dict(input=offered, answer=log.archive(z, seen, supplied[j]))
        assert b is not None
        turns.append(
            dict(
                question=q["question"],
                status=statuses[j],
                shared=same[j],
                views=dict(actual=a, supplied=b),
            )
        )
        counts["shared"] += int(same[j])
        counts["requests"] += 1
        counts["supplied"] += 1
    end = device.tick()
    return dict(source=log.identity(r), turns=turns), dict(
        rank=r["rank"],
        prepare_and_lookup_s=ready - before,
        actual_s=written - ready,
        supplied_extra_s=both - written,
        archive_s=end - both,
    )
