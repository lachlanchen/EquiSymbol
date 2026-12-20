"""Verify feedback from the raw physical actions, then rebuild the visible answer."""

from __future__ import annotations
from collections import Counter
from types import SimpleNamespace
from zipfile import ZipFile

from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import inline as m, library, volume as v, columns
from research.visual_dialogue import common as c, responses as paths
from research.visual_library import ledger as old
from . import choose as d

HOME = d.W / "replies"
FILES = old.FILES
VIEWS = ("actual", "supplied")
HEAD = "head"


def locations(arm):
    if arm not in (HEAD, *m.ARMS):
        raise ValueError("Unknown record")
    return d.E / ("output_" + arm + ".json"), HOME / arm


def identity(r):
    return {k: r[k] for k in ("rank", "title", "pool", "family", "ordinal")}


def supplied(book, r):
    page = book.lookup(r["title"])
    table, _ = v.table(book, page)
    if page.group != r["family"] or old.summary(table) != dict(
        rgb=r["image"], slots=r["rows"]
    ):
        raise ValueError("The supplied page changed")
    return table


def archive(z, seen, answer):
    bridge = SimpleNamespace(
        raw=answer.raw, displayed=answer.packet, record=answer.record
    )
    return paths.archive(z, seen, bridge)


def replay(z, seen, archive, table):
    def fetch(key):
        h = archive[key]
        data = z.read(h + ".eqg")
        obj = Carrier.receive(lexicon(), data)
        if c.digest(data) != h or obj.corrections:
            raise ValueError("Damaged physical receipt")
        seen.add(h)
        return obj

    raw = fetch("marks").ink
    visible = fetch("packet")
    pen = m.Pen(table)
    r = archive["record"]
    n = 0
    for event, width, ties in r["boundaries"]:
        if (
            pen.closed
            or width < 0
            or ties < 1
            or event not in ("word", "picture", *c.STOP)
        ):
            raise ValueError("Invalid action")
        stroke = m.surface.Stroke(Folio(raw.cells[n : n + width]), event, ties)
        n += width
        code = pen.ids.feedback(pen.bank, stroke)
        pen.feedback.append(code)
        pen.path.append(stroke)
        pen.closed = code in pen.index.stops
    if not (
        n == len(raw)
        and 1 <= len(pen.path) <= m.LIMIT
        and (pen.closed or len(pen.path) == m.LIMIT)
    ):
        raise ValueError("Incomplete answer")
    out = pen.finish()
    if out.packet.payload != visible.payload or c.orjson.dumps(
        out.record(), option=c.orjson.OPT_SORT_KEYS
    ) != c.orjson.dumps(r, option=c.orjson.OPT_SORT_KEYS):
        raise ValueError("Changed ink, channel, stop or feedback")
    return out


def account(times):
    return {k: sum(t[k] for t in times) for k in times[0] if k.endswith("_s")}


def inspect(arm, pin, bindings, spec, source, headings=None):
    result, folder = locations(arm)
    rec = c.read(result, pin)
    if (
        rec["arm"] != arm
        or rec["bindings"] != bindings
        or rec["gpu"]["base"] != spec["gpu"]["base"]
        or set(rec["files"]) != set(FILES)
    ):
        raise ValueError("Mixed releases")
    for f, h in rec["files"].items():
        c.check(folder / f, h)
    rows = list(c.consume(folder / FILES[0], rec["files"][FILES[0]]))
    times = list(c.consume(folder / FILES[2], rec["files"][FILES[2]]))
    if account(times) != rec["seconds"]:
        raise ValueError("Timing mismatch")
    seen = set()
    counts = Counter()
    decoded = []
    if (arm == HEAD) != (headings is None):
        raise ValueError("Need the shared title log for both conditions")
    with ZipFile(folder / FILES[1]) as z, v.library() as book:
        for i, (row, r, t) in enumerate(zip(rows, source, times, strict=True)):
            if row["source"] != identity(r) or t["rank"] != r["rank"]:
                raise ValueError("Mismatched source")
            if arm == HEAD:
                decoded.append([])
            else:
                given = supplied(book, r)
            for j, (turn, q) in enumerate(
                zip(row["turns"], r["questions"], strict=True)
            ):
                if turn["question"] != q["question"]:
                    raise ValueError("Wrong pictured question")
                counts["requests"] += 1
                if arm == HEAD:
                    old.picture(q)
                    if turn["title"]["limit"] != columns.MAX_TITLE:
                        raise ValueError("Wrong title deadline")
                    title = paths.replay(z, turn["title"], seen)
                    table, status = library.read_page(book, title)
                    assert turn["status"] == status
                    counts[status] += 1
                    decoded[-1].append(title)
                    continue
                table, status = library.read_page(book, headings[i][j])
                if turn["status"] != status or set(turn["views"]) != set(VIEWS):
                    raise ValueError("Missing a comparison")
                for view, use in zip(VIEWS, (table, given), strict=True):
                    claim = turn["views"][view]
                    if use is None:
                        assert view == "actual" and claim is None
                        continue
                    if old.summary(use) != claim["input"]:
                        raise ValueError("Different view")
                    replay(z, seen, claim["answer"], use)
                    counts[view] += 1
                same = table is not None and old.summary(table) == old.summary(given)
                if turn["shared"] != same or (
                    same and turn["views"]["actual"] != turn["views"]["supplied"]
                ):
                    raise ValueError("Missing or false shared call")
                counts["shared"] += int(same)
        if len(z.namelist()) != len(seen) or set(z.namelist()) != {
            h + ".eqg" for h in seen
        }:
            raise ValueError("Unexpected physical archive")
    assert rec["packets"] == len(seen) and dict(counts) == rec["counts"]
    assert counts["requests"] == 6 * len(source) and (
        arm == HEAD or counts["supplied"] == counts["requests"]
    )
    return decoded if arm == HEAD else rows
