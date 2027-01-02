"""Check paired crops, submitted questions and answer locations before scoring."""

from collections import Counter
from functools import lru_cache
from zipfile import ZipFile
import json
import sys
import unicodedata

from PIL import Image

from equisymbol.paired_stream import PairedStrip
from equisymbol.column_reading import scan
from . import study as s, panel, emit
from .study import c

OUT = "answers.checked.jsonl.gz"
CODE = [
    *emit.CODE,
    s.R / "grade.py",
    "equisymbol/column_reading/scan.py",
    "tests/test_service_answers.py",
]
FIELDS = ("phone", "address")
TALLY = (
    "total",
    "issued",
    "complete",
    "error",
    "literal",
    "normalized",
    "correct",
    "right_cell",
    "located",
    "wrong_row",
    "other_value",
    "declined",
    "refused",
    "proposal",
    "continuous",
    "same_planes",
    "warning",
)


def normal(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def label(text, role):
    text = normal(text)
    return "".join(i for i in text if i.isdecimal()) if role == "phone" else text


def inside(p, box):
    # Native screenshot pixels; CSS-pixel tolerance multiplied by two.
    return bool(
        p and box[0] - 4 <= p[0] < box[2] + 4 and box[1] - 4 <= p[1] < box[3] + 4
    )


def geometry(text, cuts, bounds):
    points = scan.centers(cuts)
    assert len(points) == len(text)
    if bounds is None:
        return points, []
    i, j = bounds
    assert 0 <= i < j <= len(text)
    return points, [points[k] for k in range(i, j) if not text[k].isspace()]


def right(points, box):
    return bool(points) and all(inside(p, box) for p in points)


def available(text, points, box, role, target):
    # Inspect this cell's observations in encounter order. Also test whether
    # the first to last non-space mark can be quoted without another cell.
    indices = [
        i for i, ch in enumerate(text) if not ch.isspace() and inside(points[i], box)
    ]
    observed = "".join(text[i] for i in indices)
    ok = label(observed, role) == target
    whole = (
        ok
        and bool(indices)
        and all(
            text[i].isspace() or inside(points[i], box)
            for i in range(indices[0], indices[-1] + 1)
        )
    )
    return dict(
        proposal=ok, continuous=whole, cells=len(indices), reading=c.digest(observed)
    )


def evaluate(rec, task, page, same):
    o = rec["output"]
    view, mode, k, role = (task[q] for q in ("view", "mode", "row", "role"))
    absent = k is None
    marks = Counter({v: 0 for v in TALLY})
    marks["total"] = 1
    marks["error"] = int("error" in o)
    detail = {}
    if not marks["error"]:
        trace = rec["trace"]
        answer = o["text"]
        complete = bool(o["complete"])
        emitted = "answer" in rec["streams"]
        refused = o["status"] == "declined" and not complete and not emitted
        marks.update(
            dict(
                issued=int(emitted),
                complete=int(complete),
                declined=int(refused),
                refused=int(absent and refused),
                same_planes=int(same and emitted),
                warning=int(o["accepted"] is False),
            )
        )
        block = rec["text"]["input"]
        bounds = trace.get("bounds")
        if view == "screen":
            points, part = geometry(block, trace["picture"]["cuts"], bounds)
        else:
            assert block == task["task"]["page"].replace("\n", " ")
            points, part = [], []
        if not absent:
            cell = page["rows"][k][role]
            gold = cell["text"]
            target = label(gold, role)
            assert target
            if view == "screen":
                where = right(part, cell["box"])
                wrong = any(
                    right(part, r[f]["box"])
                    for i, r in enumerate(page["rows"])
                    if i != k
                    for f in ("name", *FIELDS)
                )
                detail = available(block, points, cell["box"], role, target)
                marks.update(
                    dict(
                        proposal=int(detail["proposal"]),
                        continuous=int(detail["continuous"]),
                    )
                )
            else:
                a, b = task["expected"]
                assert task["task"]["page"][a:b] == gold
                assert block[a:b] == gold.replace("\n", " ")
                where = bounds is not None and [a, b] == list(bounds)
                spans = panel.transcribe(page)[1]
                wrong = bounds is not None and any(
                    bounds[0] >= start and bounds[1] <= end
                    for (i, _), (start, end) in spans.items()
                    if i != k
                )
                marks.update(dict(proposal=1, continuous=1))
            value = label(answer, role)
            exact = complete and value == target
            other = (
                complete
                and bool(value)
                and not exact
                and any(
                    label(r[role]["text"], role) == value
                    for i, r in enumerate(page["rows"])
                    if i != k
                )
            )
            marks.update(
                dict(
                    literal=int(complete and answer == gold),
                    normalized=int(complete and normal(answer) == normal(gold)),
                    correct=int(exact),
                    right_cell=int(complete and where),
                    located=int(exact and where),
                    wrong_row=int(complete and wrong and not where),
                    other_value=int(other),
                )
            )
    return dict(
        n=task["index"],
        panel=task["panel"],
        lang=task["lang"],
        row=k,
        role=role if not absent else "absent",
        view=view,
        mode=mode,
        counts=dict(marks),
        coverage=detail,
    )


def replay(rows, jobs, pages, z):
    @lru_cache(maxsize=16)
    def get(key):
        buf = z.read(key + ".eqr")
        assert c.digest(buf) == key
        return PairedStrip.loads(buf)

    @lru_cache(maxsize=4)
    def open_image(sha):
        with Image.open(s.W / (sha + ".png")) as im:
            return im.convert("RGBA")

    records = []
    audited = Counter()
    keys = set()
    origins = {}
    for k, (rec, q) in enumerate(zip(rows, jobs, strict=True)):
        o = rec["output"]
        assert k == q["index"] == rec["n"] and q["lang"] == rec["lang"]
        page = pages[q["panel"]]
        ids = rec["streams"]
        keys.update(ids.values())
        same = False
        if "error" in o:
            assert not ids and not o["complete"]
        else:
            trace = rec["trace"]
            assert o["mode"] == q["mode"] and o["path"] == (
                "quick" if q["mode"] == "quick" else "writer"
            )
            for role, id_ in ids.items():
                pair = get(id_)
                assert len(pair) == len(rec["text"][role])
                audited[role] += 1
            a = get(ids["input"])
            assert rec["text"]["question"] == q["task"]["question"].replace("？", "?")
            if rec["text"]["question"] != q["task"]["question"]:
                audited["punctuation"] += 1
            if q["view"] == "typed" and rec["text"]["input"] != q["task"]["page"]:
                audited["separators"] += 1
            for key, label_ in (
                ("input", "input"),
                ("question", "question"),
                ("answer", "reply"),
            ):
                assert ids.get(key) == trace[label_ + "_sha256"]
            tag = q["panel"], q["view"]
            if tag not in origins:
                origins[tag] = set()
            origins[tag].add(ids["input"])
            if q["view"] == "screen":
                img = open_image(page["sha"])
                seen = trace["picture"]
                assert img.size == tuple(page["size"]) == tuple(seen["size"])
                scan.verify(img, a, seen["cuts"])
                audited["photo"] += 1
            if q["mode"] == "answer":
                assert ids.get("citation") == trace["citation_sha256"]
            if "answer" in ids:
                reply = get(ids["answer"])
                proof = get(ids["citation"])
                left, end = trace["bounds"]
                assert a.select(left, end) == proof and proof.reading == reply.reading
                same = proof == reply
                assert (
                    o["text"]
                    == rec["text"]["input"][left:end]
                    == rec["text"]["answer"]
                    == rec["text"]["citation"]
                )
                assert o["sha256"] == ids["answer"]
                audited["bound"] += 1
            else:
                assert (
                    not o["complete"]
                    and not o["text"]
                    and "citation" not in ids
                    and trace.get("bounds") is None
                )
        records.append(evaluate(rec, q, page, same))
    assert len(z.namelist()) == 3 + len(keys)
    audited.update(
        dict(
            distinct=len(keys),
            origins=len(origins),
            changed=sum(len(g) > 1 for g in origins.values()),
        )
    )
    return records, audited


def section(records):
    venues = {}
    totals = {f: Counter(dict.fromkeys(TALLY, 0)) for f in (*FIELDS, "absent")}
    for r in records:
        totals[r["role"]].update(r["counts"])
        if r["row"] is not None:
            sides = venues.setdefault((r["panel"], r["row"]), {})
            assert r["role"] not in sides
            sides[r["role"]] = r["counts"]
    assert all(set(t) == set(FIELDS) for t in venues.values())
    both = {
        k: sum(all(z[k] for z in t.values()) for t in venues.values())
        for k in ("located", "correct", "proposal", "continuous")
    }
    n = len(venues)
    neg = totals["absent"]
    return dict(
        fields=totals,
        both=both,
        n=n,
        eligible=bool(
            n
            and neg["total"]
            and 5 * both["located"] >= 4 * n
            and 5 * neg["refused"] >= 4 * neg["total"]
        ),
    )


def summarize(records):
    return {
        mode: {
            view: section(
                [r for r in records if r["mode"] == mode and r["view"] == view]
            )
            for view in ("screen", "typed")
        }
        for mode in panel.MODES
    }


def main(pin):
    t, b, doc = s.begin("grade", "emit", pin, CODE)
    root = s.A / "panel.json"
    source = c.read(root, doc["panel"])
    c.verify(source["bindings"])
    for name, h in source["files"].items():
        c.check(s.W / name, h)
    pages = c.read(s.W / s.PAGES)
    cases = list(c.consume(s.W / s.PANEL, source["files"][s.PANEL]))
    assert json.loads(json.dumps(panel.requests(pages))) == cases
    rows = list(c.consume(s.W / s.RECORDS, doc["files"][s.RECORDS]))
    assert len(rows) == doc["count"] == len(cases)
    with ZipFile(s.W / s.STREAMS) as z:
        assert c.digest(z.read("live.jsonl")) == doc["process"]["lines"]
        for lang in panel.ASK:
            f = panel.manifest(lang)
            assert c.digest(z.read(f)) == source["files"][f]
        records, audit = replay(rows, cases, pages, z)
    counts = {
        lang: summarize([r for r in records if r["lang"] == lang]) for lang in panel.ASK
    }
    by_page = [
        summarize([r for r in records if r["panel"] == p["index"]]) for p in pages
    ]
    assert audit["bound"] == doc["packets"].get("answer", 0)
    decision = {
        mode: all(counts[lang][mode]["screen"]["eligible"] for lang in counts)
        for mode in panel.MODES
    }
    files = {OUT: c.rows(s.W / OUT, records)}
    s.close(
        "grade",
        t,
        b,
        files,
        emit=pin,
        panel=doc["panel"],
        audit=audit,
        counts=counts,
        panels=by_page,
        decision=decision,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
