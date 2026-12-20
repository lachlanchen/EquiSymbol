"""Physical answer custody. Rebuild all feedback addresses from the actual marks."""

from __future__ import annotations
from dataclasses import dataclass
from zipfile import ZIP_DEFLATED, ZipInfo

from equisymbol.visual_dialogue.surface import Answer, Stroke, partner
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio
from . import common as c

LIMITS = {"reading": 96, "book": 160, "chart": 96, "science": 96, "wmt22": 256}
SLOTS = 8
MAX_POSITIONS = 4096


@dataclass(frozen=True)
class Call:
    i: int
    key: str
    limit: int
    n: int


def plan(turns):
    todo = []
    for i, r in enumerate(turns):
        assert r["row"] == i
        for view in c.VIEWS:
            if view == "typed" and r["task"] not in ("reading", "wmt22"):
                assert view not in r["variants"]
                continue
            size = len(r["variants"][view]["ids"])
            if size > MAX_POSITIONS or size < 1:
                raise ValueError("Unexpected prompt length")
            todo.append(Call(i, view, LIMITS[r["task"]], size))
    todo.sort(key=lambda x: (x.limit, x.n))
    groups = []
    current = []
    for item in todo:
        if current and (
            current[0].limit != item.limit
            or len(current) == SLOTS
            or (len(current) + 1) * item.n > MAX_POSITIONS
        ):
            groups.append(tuple(current))
            current = []
        current.append(item)
    if current:
        groups.append(tuple(current))
    return groups


def bind_row(source, turn, call, group):
    v = call.key
    page = source["replacement"] if v == "replacement" else source["page_rgb"]
    question = source["question_rgb"] if v != "typed" else c.digest(source["question"])
    assert source["id"] == turn["id"] and source["task"] == turn["task"]
    shape = turn["variants"][v]
    assert len(shape["ids"]) == call.n
    assert [p["rgb"] for p in shape["planes"]] == (
        [page] if v == "typed" else [page, question]
    )
    return {
        "id": source["id"],
        "task": source["task"],
        "row": call.i,
        "view": v,
        "group": group,
        "page": page,
        "question": question,
        "n": call.n,
        "limit": call.limit,
        "input": c.digest(c.orjson.dumps(shape, option=c.orjson.OPT_SORT_KEYS)),
    }


def order(groups):
    return c.digest(c.orjson.dumps(groups))


def archive(z, seen, answer):
    def store(raw):
        h = c.digest(raw)
        if h not in seen:
            mark = ZipInfo(h + ".eqg")
            mark.compress_type = ZIP_DEFLATED
            z.writestr(mark, raw)
            seen.add(h)
        return h

    source = answer.raw.strip_labels()
    if source.fingerprint == answer.displayed.ink.fingerprint:
        raw = answer.displayed
    else:
        raw = Carrier.make(lexicon(), source)
    return dict(
        record=answer.record(),
        marks=store(raw.payload),
        packet=store(answer.displayed.payload),
    )


def replay(z, record, seen):
    def fetch(h):
        data = z.read(h + ".eqg")
        if c.digest(data) != h:
            raise ValueError("Damaged emitted glyph packet")
        obj = Carrier.receive(lexicon(), data)
        if obj.corrections:
            raise ValueError("This archived stream needs correction")
        seen.add(h)
        return obj

    original = fetch(record["marks"])
    output = (
        original if record["packet"] == record["marks"] else fetch(record["packet"])
    )
    r = record["record"]
    surfaces = []
    book = partner().book()
    addresses = []
    j = 0
    closed = False
    for boundary, width, ties in r["boundaries"]:
        if closed or width < 0 or ties < 1 or boundary not in ("word", *c.STOP):
            raise ValueError("Illegal physical answer path")
        ink = Folio(original.ink.cells[j : j + width])
        if len(ink) != width:
            raise ValueError("Truncated physical answer path")
        j += width
        paint = Stroke(ink, boundary, ties)
        addresses.append(book.receive(paint))
        surfaces.append(paint)
        closed = boundary in c.STOP
    if not (
        j == len(original.ink)
        and 1 <= len(addresses) <= record["limit"]
        and (closed or len(addresses) == record["limit"])
    ):
        raise ValueError("Incomplete answer")
    joined = book.render(surfaces)
    if joined.fingerprint != output.ink.fingerprint:
        raise ValueError("Altered displayed ink")
    raw = partner().joint.alphabet.spelling.bytes(joined)
    try:
        text = raw.decode()
    except UnicodeDecodeError:
        text = None
    stop = surfaces[-1].boundary if closed else "cap"
    got = Answer(tuple(surfaces), tuple(addresses), output, text, stop)
    if c.orjson.dumps(got.record(), option=c.orjson.OPT_SORT_KEYS) != c.orjson.dumps(
        r, option=c.orjson.OPT_SORT_KEYS
    ):
        raise ValueError("Marks, boundary, stop or reading changed")
    return got
