"""Collision ceilings and same-shape matches, using archived real story inputs."""

from collections import Counter, defaultdict
from functools import lru_cache
from io import BytesIO
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageChops

from equisymbol import sign_matches as sm
from research.story_layout import printer, reserve
from research.stream_camera.grade import Carrier, lexicon
from . import centres as g, emit as p, print_faces, study as s
from .study import c

PLAN = "cef5f04a7140e0d7367dc02fcc9962a53da0861f83e93addc5c31cda6adbd996"
CENTRES = "5dae116d4bf9ee925ce4bc5abd67c9acfc9482aced13b6b937cd1a7c11c1ee52"
TRANSFORMS = ("full", "wide_exact", "wide_byte", "thin_exact", "thin_byte")


def pen(signal, wide):
    """Keep the full numerator in eighths, including the eroded boundary."""
    a = signal.astype(np.uint16)

    def extrema(x, axis):
        args = [(0, 0), (0, 0)]
        args[axis] = 1, 1
        t = np.pad(x, args, mode="edge")
        positions = np.arange(x.shape[axis])
        fn = np.maximum if wide else np.minimum
        return fn(fn(np.take(t, positions, axis), x), np.take(t, positions + 2, axis))

    horizontal = a + 3 * extrema(a, 1)
    return horizontal + extrema(horizontal, 0)


def exact_shape(t):
    y, x = np.nonzero(t)
    z = t[y.min() : y.max() + 1, x.min() : x.max() + 1] if len(x) else t[:1, :1]
    return (*z.shape, z.astype("<u2", copy=False).tobytes())


@lru_cache(maxsize=32768)
def altered(w, h, raw):
    t = np.frombuffer(raw, np.uint8).reshape(h, w)
    v = []
    for wide in (True, False):
        n = pen(t, wide)
        v.extend(
            [
                exact_shape(n),
                sm.shape(sm.trim(Image.fromarray(np.rint(n / 8).astype(np.uint8)))),
            ]
        )
    return ((w, h, raw), *v)


def collisions(group):
    """An oracle label may be chosen for each code, just once per typeface."""
    n = sum(sum(t.values()) for t in group.values())
    counts = Counter()
    mistakes = 0
    for t in group.values():
        best = max(t.values())
        if len(t) > 1:
            counts["ambiguous"] += 1
            counts["affected"] += sum(t.values())
            counts["ties"] += int(sum(x == best for x in t.values()) > 1)
        mistakes += sum(t.values()) - best
    assert n - mistakes == sum(t.most_common(1)[0][1] for t in group.values())
    return dict(
        marks=n,
        shapes=len(group),
        ambiguous=counts["ambiguous"],
        affected=counts["affected"],
        tied=counts["ties"],
        forced=mistakes,
    )


def surface(text, face, page, sha):
    if face in printer.FACES:
        raw, _ = printer.paint(text, face + ("_original" if page else "_flow"))
        layout = printer.compose(text, face, page)[0]
    else:
        raw = print_faces.photo(text, face, page, None)
        layout = print_faces.compose(text, face, page)[0]
    assert c.digest(raw) == sha
    im = Image.open(BytesIO(raw))
    assert im.mode == "L"
    centres = []
    boxes = []
    for item in layout:
        if item is None:
            continue
        x, y, ch, font = item
        if ch.isspace():
            continue
        a, b, r, d = font.getbbox(ch, anchor="ls")
        centres.append((x + (a + r) / 2, y + (b + d) / 2, ch))
        boxes.append((x, y - 28, x + max(1, round(font.getlength(ch))), y + 9))
    assert "".join(c[2] for c in centres) == "".join(text.split())
    return im, boxes, centres


def oracle(picture, tables):
    im, boxes, centres = picture
    marks = sm.Marks.read(im, boxes)
    ink = ImageChops.invert(im)
    for (_, _, ch), box, signature in zip(
        centres, boxes, marks.signatures, strict=True
    ):
        if not g.han(ch):
            continue
        sample = ink.crop(box)
        keys = altered(*sample.size, sample.tobytes())
        for name, item in zip(sm.ORDER + TRANSFORMS, signature + keys, strict=True):
            tables[name][item][ch] += 1
    letters = [r[-1] for r in centres]
    return marks, None, np.arange(len(centres)), letters


def assign(centres, boxes):
    x, y = np.array([(a, b) for a, b, _ in centres]).reshape(-1, 2).T
    a, b, r, d = boxes.T
    select = (a <= x[:, None]) & (x[:, None] < r) & (b <= y[:, None]) & (y[:, None] < d)
    i, j = np.nonzero(select & (select.sum(0) == 1) & (select.sum(1)[:, None] == 1))
    pos = np.full(len(centres), -1, dtype=int)
    pos[i] = j
    assert len(set(j)) == len(j)
    return pos


def camera(picture, event, field, rect, z):
    im, _, centres = picture
    letters = [r[-1] for r in centres]
    if event["stop"] != "complete":
        return sm.Marks(()), (), np.full(len(letters), -1), letters
    tag = event[field]
    data = z.read(tag["sha"])
    xy = z.read(event[rect])
    assert c.digest(data) == tag["sha"] and c.digest(xy) == event[rect]
    boxes = np.frombuffer(xy, "<i4").reshape(-1, 4)
    marks = sm.Marks.read(im, boxes)
    signs = Carrier.receive(lexicon(), data).characters
    assert len(signs) == tag["marks"] == len(marks.signatures)
    return marks, signs, assign(centres, boxes), letters


def evaluate(page, query, stats):
    a, b, p, body = page
    q, z, m, text = query
    # Stage 1. No centre or character labels enter the search.
    candidates = {key: a.find(q, key) for key in sm.ORDER}
    if b is not None:
        candidates["name"] = sm.index(b, z)
    # Stage 2. Account for ties, inaccessible endpoints and wrong links.
    isolated = {j: body[i] for i, j in enumerate(p) if j >= 0}
    present = set(body)
    reachable = set(isolated.values())
    lookup = {j: text[i] for i, j in enumerate(m) if j >= 0}
    for key, lists in candidates.items():
        r = stats[key]
        r["pictures"] += 1
        r["all_links"] += sum(map(len, lists))
        r["isolated_han_links"] += sum(
            len(v) for k, v in enumerate(lists) if g.han(lookup.get(k, " "))
        )
    for i, ch in enumerate(text):
        if not g.han(ch):
            continue
        j = m[i]
        possible = ch in present
        access = j >= 0 and ch in reachable
        wrong = j >= 0 and z is not None and z[j] != ch
        for key, lists in candidates.items():
            found = lists[j] if j >= 0 else ()
            correct = sum(isolated.get(k) == ch for k in found)
            clean = correct == len(found) and correct > 0
            stats[key].update(
                queries=1,
                exists=int(possible),
                isolated=int(j >= 0),
                reachable=int(access),
                links=len(found),
                correct=correct,
                false=len(found) - correct,
                false_absent=int(not possible) * len(found),
                any=int(correct > 0),
                clean=int(clean),
                misread=int(wrong),
                misread_possible=int(wrong and possible),
                misread_reachable=int(wrong and access),
                misread_any=int(wrong and correct > 0),
                misread_clean=int(wrong and clean),
            )


def verify(data, base, totals):
    # JSON omits zero-count buckets in the archived Counter for each field.
    base = {name: Counter(row) for name, row in base.items()}
    for k in ("page", "question"):
        assert (
            totals[k] == base[k]["exact"] + base[k]["other"] + base[k]["unidentified"]
        )
    for arm, methods in data.items():
        for r in methods.values():
            assert (
                0
                <= r["clean"]
                <= r["any"]
                <= r["reachable"]
                <= r["exists"]
                <= r["queries"]
            )
            assert r["queries"] == base["question"]["han"]
            assert r["links"] == r["isolated_han_links"] == r["correct"] + r["false"]
            assert r["pictures"] == 452
            if arm == "camera":
                assert r["isolated"] == totals["question"]
                assert (
                    r["misread"]
                    == base["question"]["other"] + base["question"]["unidentified"]
                )
            else:
                assert r["reachable"] == r["exists"]


def run_face(name, data, rows, z, base):
    tables = {key: defaultdict(Counter) for key in sm.ORDER + TRANSFORMS}
    state = {key: defaultdict(Counter) for key in ("oracle", "camera")}
    checks = Counter()
    batches = set()
    for rec in data:
        pos = rec["position"]
        row = rows[pos]
        assert row["id"] == rec["id"] and pos not in batches and not rec["displaced"]
        batches.add(pos)
        turns = rec["events"]
        pics = [
            surface(text, name, j == 0, sha)
            for j, (text, sha) in enumerate(
                zip(
                    [row["passage"], *row["questions"]],
                    [rec["source"], *rec["questions"]],
                    strict=True,
                )
            )
        ]
        op = [oracle(p, tables) for p in pics]
        cp = [camera(pics[0], turns[0], "page", "cuts", z)]
        for im, e in zip(pics[1:], turns, strict=True):
            cp.append(camera(im, e, "question", "query_cuts", z))
        for j, (_, _, pos, words) in enumerate(cp):
            checks["question" if j else "page"] += sum(
                int(i >= 0 and g.han(ch)) for i, ch in zip(pos, words, strict=True)
            )
        for k, v in (("oracle", op), ("camera", cp)):
            for question in v[1:]:
                evaluate(v[0], question, state[k])
    assert len(batches) == len(rows) == 226
    verify(state, base, checks)
    report = {k: collisions(v) for k, v in tables.items()}
    assert all(
        r["marks"] == sum(b["han"] for b in base.values()) for r in report.values()
    )
    return dict(ambiguity=report, match=state, drawings=3 * len(rows))


def main(pin):
    assert __debug__ and pin == CENTRES
    t, b = s.start(
        "identity",
        s.R / "centres.py",
        s.R / "identity.py",
        "equisymbol/sign_matches.py",
        "tests/test_sign_matches.py",
        c.check(s.A / "shape-identity.md", PLAN),
        c.check(s.path("centres"), pin),
        c.check(s.path("read"), g.READ),
        *p.dependencies(),
        "research/story_layout/printer.py",
    )
    assert int(c.cost(t)["memory.max"]) <= 5 << 30
    base = s.read("centres", pin)
    raw = s.read("read", g.READ)
    rows = reserve.inputs(reserve.s.read("source", s.prior.STORY))
    groups = defaultdict(list)
    for r in s.rows(raw, p.LOG):
        if r["method"] == "look" and r["group"] in ("story", "transfer"):
            groups[r["view"].split("_")[0]].append(r)
    assert len(groups) == 4
    summary = {}
    with ZipFile(s.file(raw, p.ZIP)) as archive:
        for name, items in groups.items():
            summary[name] = run_face(name, items, rows, archive, base["summary"][name])
            print(name, round(c.cost(t)["wall_s"], 2), flush=True)
            altered.cache_clear()
    assert c.cost(t)["wall_s"] < 1800
    s.save("identity", t, b, centres=pin, read=g.READ, summary=summary)


if __name__ == "__main__":
    main(*sys.argv[1:])
