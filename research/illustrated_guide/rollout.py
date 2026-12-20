"""Free pictured questions followed by two physically supplied first marks."""

from equisymbol.visual_dialogue import library, columns, prompt, reattach as vis
from research.visual_dialogue import device, responses as paths
from research.visual_library import ledger as old
from research.inline_glyphs import traces as mx
from . import traces as log


def asks(proc, r, indices):
    return {
        i: prompt.Plane.prepare(proc, old.picture(r["questions"][i]), prompt.ASK)
        for i in indices
    }


def headings(book, proc, trunk, delta, r, z, seen, counts):
    before = device.tick()
    parts = asks(proc, r, log.FREE)
    ready = device.tick()
    titles = library.titles(trunk, proc, list(parts.values()), delta)
    written = device.tick()
    turns = []
    for i, title in zip(log.FREE, titles, strict=True):
        _, status = library.read_page(book, title)
        row = dict(limit=columns.MAX_TITLE, **paths.archive(z, seen, title))
        turns.append(
            dict(
                index=i,
                question=r["questions"][i]["question"],
                title=row,
                status=status,
            )
        )
        counts.update(["requests", status])
    return dict(source=log.identity(r), turns=turns), dict(
        rank=r["rank"],
        prepare_s=ready - before,
        read_s=written - ready,
        lookup_and_archive_s=device.tick() - written,
    )


def write(book, proc, trunk, writer, r, z, seen, counts, titles):
    start = device.tick()
    parts = asks(proc, r, range(6))
    actual = log.real(book, titles)
    table = log.supplied(book, r)
    rotated = table.rotated()
    schedules = []
    results = {}
    photos = {}

    def snapshot(source):
        if id(source) not in photos:
            image, layout = log.physical(source)
            photos[id(source)] = (
                prompt.Plane.prepare(proc, image, prompt.PAGE),
                layout,
                old.summary(source),
            )
        return photos[id(source)]

    for i, q in enumerate(r["questions"]):
        for view, mark in log.views(q):
            target = (
                actual[i][0]
                if view == "actual"
                else rotated
                if view == "rotated"
                else table
            )
            schedules.append((i, view, mark, target))
            if target is not None:
                snapshot(target)
    ready = device.tick()
    # Free answers, controlled page order, and given marks use separate groups.
    # A displacement gets an otherwise identical batch to the supplied arm.
    generated = 0
    for view in ("actual", "supplied", "rotated", "displaced"):
        if view == "displaced" and writer.condition == "address":
            continue
        for forced in (False, True):
            jobs = []
            keys = []
            for i, kind, mark, target in schedules:
                if kind != view or target is None or (mark is not None) != forced:
                    continue
                if view == "actual" and snapshot(target)[2] == snapshot(table)[2]:
                    continue
                plane, layout, _ = snapshot(target)
                obj = None if mark is None else log.supplied_ink(target, mark)
                jobs.append(
                    vis.Job(
                        parts[i],
                        plane,
                        target,
                        layout,
                        forced=obj,
                        shift=view == "displaced",
                    )
                )
                keys.append((i, kind, mark))
            if jobs:
                assert len(jobs) <= 4
                out = vis.generate(trunk, proc, writer, writer.condition, jobs)
                generated += len(out)
                results.update(zip(keys, out, strict=True))
    finished = device.tick()
    turns = []
    for i, q in enumerate(r["questions"]):
        counts["requests"] += 1
        views = []
        for k, kind, mark, target in schedules:
            if k != i:
                continue
            counts[kind] += 1
            if target is None:
                counts["absent"] += 1
                page = answer = None
            else:
                page = snapshot(target)[2]
                key = (i, kind, mark)
                if (kind == "actual" and page == snapshot(table)[2]) or (
                    kind == "displaced" and writer.condition == "address"
                ):
                    key = (i, "supplied", mark)
                raw = results[key]
                log.confirm(raw, target, mark)
                answer = mx.archive(z, seen, raw)
                counts["pictures"] += sum(
                    event.boundary == "picture" for event in raw.path
                )
                counts["decisions"] += len(raw.path)
                counts[raw.stop] += 1
            views.append(dict(kind=kind, forced=mark, page=page, answer=answer))
        turns.append(
            dict(
                index=i,
                question=q["question"],
                status=actual.get(i, (None, None))[1],
                views=views,
            )
        )
    return dict(source=log.identity(r), turns=turns), dict(
        rank=r["rank"],
        generated=generated,
        prepare_s=ready - start,
        write_s=finished - ready,
        archive_s=device.tick() - finished,
    )
