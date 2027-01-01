"""Recount the disposition of printed Han centres without a new model call."""

from collections import Counter, defaultdict
from zipfile import ZipFile
import sys
import unicodedata
import numpy as np
from research.story_layout import reserve, printer
from research.stream_camera.grade import clean, Levenshtein, Carrier, lexicon
from . import study as s, emit as p, print_faces
from .study import c

PLAN = "6f1e679a90fc9452bd3eb812e7314f0786896b3f78b1827984b7c2fb4f9b7bc9"
READ = "73f4fccfa84c4ba01d96fb04b7924bd1b0a9bb80699dc1919f987101dff61abc"
CHECK = "e2836a9a0e3dc6f8bc7bacb45e8c68857eb5ade57d95a1ea3ee0abb31fda370f"


def fields(text, face, page):
    if face in printer.FACES:
        raw, _ = printer.paint(text, face + ("_original" if page else "_flow"))
        cells = printer.compose(text, face, page)[0]
    else:
        raw = print_faces.photo(text, face, page, None)
        cells = [v for v in print_faces.compose(text, face, page)[0] if v is not None]
    visible = []
    for x, y, ch, font in cells:
        if ch.isspace():
            continue
        a, b, d, e = font.getbbox(ch, anchor="ls")
        visible.append((x + (a + d) / 2, y + (b + e) / 2, ch))
    assert "".join(z[2] for z in visible) == "".join(text.split())
    return c.digest(raw), visible


def han(ch):
    return unicodedata.name(ch, "").startswith(
        ("CJK UNIFIED IDEOGRAPH-", "CJK COMPATIBILITY IDEOGRAPH-")
    )


def partition(visible, boxes, signs):
    """Only count single cuts containing a single visible centre as isolated."""
    assert len(boxes) == len(signs)
    table = Counter()
    xx, yy = np.array([(x, y) for x, y, _ in visible], dtype=float).reshape(-1, 2).T
    a, b, r, d = boxes.T
    cross = (
        (a <= xx[:, None]) & (r > xx[:, None]) & (b <= yy[:, None]) & (d > yy[:, None])
    )
    mass = cross.sum(axis=0)
    table.update(empty=int((mass == 0).sum()), cuts=len(boxes))
    # Independent traversal by cut, including non-Han printed centres.
    links = defaultdict(list)
    unused = len(boxes)
    for j, (x, y, u, v) in enumerate(boxes.tolist()):
        hits = [i for i, (h, k, _) in enumerate(visible) if x <= h < u and y <= k < v]
        if hits:
            unused -= 1
        for i in hits:
            links[i].append((j, len(hits)))
    assert unused == table["empty"]
    for i, (_, _, ch) in enumerate(visible):
        if not han(ch):
            continue
        ix = np.flatnonzero(cross[i]).tolist()
        assert links[i] == [(j, int(mass[j])) for j in ix]
        if not ix:
            kind = "absent"
        elif len(ix) > 1:
            kind = "overlap"
        elif mass[ix[0]] > 1:
            kind = "shared"
        else:
            proposed = signs[ix[0]]
            kind = (
                "exact"
                if proposed == ch
                else ("unidentified" if proposed is None else "other")
            )
        table[kind] += 1
        table["completed_han"] += 1
    return table


def classify(text, visible, e, field, cut, z):
    h = sum(han(i) for i in text)
    counter = Counter(
        pictures=1, visible=len(visible), han=h, normalized=len(clean(text))
    )
    if e["stop"] != "complete":
        counter.update(unavailable=1, missing_han=h, edits=len(clean(text)))
        return counter
    tag = e[field]
    data = z.read(tag["sha"])
    assert c.digest(data) == tag["sha"]
    signs = Carrier.receive(lexicon(), data).characters
    rect = z.read(e[cut])
    assert c.digest(rect) == e[cut]
    boxes = np.frombuffer(rect, dtype="<i4").reshape(-1, 4)
    assert len(boxes) == len(signs) == tag["marks"]
    printed = "".join(ch if ch is not None else "\ufffc" for ch in signs)
    counter.update(
        predicted=len("".join(printed.split())),
        expected=len(visible),
        edits=Levenshtein.distance(clean(text), clean(printed)),
    )
    counter.update(partition(visible, boxes, signs))
    assert counter["completed_han"] == h
    return counter


def main(pin):
    assert __debug__ and pin == CHECK
    t, b = s.start(
        "centres",
        s.R / "centres.py",
        s.R / "print_faces.py",
        c.check(s.A / "centres.md", PLAN),
        c.check(s.path("check"), pin),
        c.check(s.path("read"), READ),
        *p.dependencies(),
        "research/story_layout/printer.py",
        "tests/test_printed_centres.py",
    )
    assert int(c.cost(t)["memory.max"]) <= 5 << 30
    assert s.read("check", pin)["verified"]
    raw = s.read("read", READ)
    rows = reserve.inputs(reserve.s.read("source", s.prior.STORY))
    assert len(rows) == 226
    stats = defaultdict(lambda: defaultdict(Counter))
    seen = set()
    with ZipFile(s.file(raw, p.ZIP)) as z:
        for r in s.rows(raw, p.LOG):
            if r["group"] not in ("story", "transfer") or r["method"] != "look":
                continue
            face = r["view"].split("_")[0]
            row = rows[r["position"]]
            assert (
                not r["displaced"]
                and row["id"] == r["id"]
                and (face, row["id"]) not in seen
            )
            seen.add((face, row["id"]))
            for j, (text, digest) in enumerate(
                zip(
                    [row["passage"], *row["questions"]],
                    [r["source"], *r["questions"]],
                    strict=True,
                )
            ):
                actual, centres = fields(text, face, j == 0)
                assert actual == digest
                e = r["events"][max(0, j - 1)]
                field, geometry = (
                    ("page", "cuts") if not j else ("question", "query_cuts")
                )
                stats[face][field].update(
                    classify(text, centres, e, field, geometry, z)
                )
    assert len(stats) == 4 and len(seen) == 904
    for fields_ in stats.values():
        for k, o in fields_.items():
            assert o["pictures"] == (226 if k == "page" else 452)
            assert o["han"] == o["completed_han"] + o["missing_han"]
            assert o["completed_han"] == sum(
                o[q]
                for q in (
                    "exact",
                    "other",
                    "unidentified",
                    "absent",
                    "overlap",
                    "shared",
                )
            )
            o["visible_ratio"] = o["predicted"] / o["expected"]
            o["isolated_miss_fraction"] = (o["other"] + o["unidentified"]) / (
                o["completed_han"] - o["exact"]
            )
    focus = stats["zcoolqingkehuangyou"]["page"]
    assert c.cost(t)["wall_s"] < 1200
    s.save(
        "centres",
        t,
        b,
        check=pin,
        read=READ,
        summary=stats,
        focus="character" if focus["isolated_miss_fraction"] > 0.5 else "geometry",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
