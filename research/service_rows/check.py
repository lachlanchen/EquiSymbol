"""Recount the endpoint from ungraded replies and HTML cell locations.

No call to the primary evaluator, paired-stream camera or inference engine.
"""

from collections import Counter
from io import BytesIO
import json
import re
import sys
import unicodedata
from zipfile import ZipFile

from PIL import Image
from bs4 import BeautifulSoup
from equisymbol.paired_stream import PairedStrip
from . import study as s
from .study import c


def flat(x):
    return re.sub(r"\s", "", unicodedata.normalize("NFKC", x))


def matches(a, b, role):
    if role == "phone":
        return re.findall(r"\d", flat(a)) == re.findall(r"\d", flat(b))
    return flat(a) == flat(b)


def original(pages, source):
    # Compare the complete row roster and each contiguous capture,
    # independently of the browser-side table iterator.
    total = 0
    for item in source["pages"]:
        link = item["page"]
        data = c.check(
            s.W / "publisher" / c.digest(link["url"]), link["body"]
        ).read_bytes()
        doc = BeautifulSoup(data, "html.parser", from_encoding="utf-8")
        groups = {}
        index = None
        for k, tr in enumerate(doc.select("table tr")):
            if len(tr.select("th")) == 3:
                index = k
                groups[index] = []
            nodes = tr.select("td")
            if len(nodes) == 3:
                groups[index].append((k, [flat(n.get_text()) for n in nodes]))
        for key, values in groups.items():
            panels = [
                r for r in pages if r["header"] == key and r["html"] == link["body"]
            ]
            seen = [
                (v["row"], [flat(v[f]["text"]) for f in ("name", "address", "phone")])
                for p in panels
                for v in p["rows"]
            ]
            assert (
                values == seen
                and all(len(p["rows"]) == 4 for p in panels[:-1])
                and 2 <= len(panels[-1]["rows"]) <= 5
            )
            total += len(seen)
    assert sum(len(p["rows"]) for p in pages) == total
    return total


def locate(shot, rec, q, camera):
    o = rec["output"]
    if not o["complete"]:
        return False
    idx = q["row"]
    if idx is None:
        return False
    t = rec["trace"]
    start, stop = t["bounds"]
    a = q["role"]
    page = rec["text"]["input"]
    assert page[start:stop] == o["text"]
    if camera:
        crop = shot["rows"][idx][a]["box"]
        nonempty = 0
        for j in range(start, stop):
            if page[j].isspace():
                continue
            cut = t["picture"]["cuts"][j]
            if not cut:
                return False
            for d in (0, 1):
                center = cut[d] + cut[d + 2]
                if not 2 * crop[d] - 8 <= center < 2 * crop[d + 2] + 8:
                    return False
            nonempty += 1
        return nonempty > 0
    span = 0
    for i, line in enumerate(shot["rows"]):
        for key in ("name", "address", "phone"):
            v = line[key]["text"]
            assert page[span : span + len(v)] == v.replace("\n", " ")
            if i == idx and key == a:
                return start == span and stop == span + len(v)
            span += 1 + len(v)
    raise AssertionError


def verify(pages, questions, replies, rows, z):
    totals = Counter()
    heads = {}
    digests = {}
    images = {}
    rows_by_id = {}
    paper = 0

    def packet(key):
        if key not in digests:
            data = z.read(key + ".eqr")
            assert c.digest(data) == key
            # Keep one decoded copy per content address, with a small bound.
            if len(digests) >= 12:
                digests.clear()
            digests[key] = PairedStrip.loads(data)
        return digests[key]

    positions = Counter()
    verified = 0
    for k, (q, rec, score) in enumerate(zip(questions, replies, rows, strict=True)):
        p = pages[q["panel"]]
        item = rec["output"]
        ids = rec["streams"]
        mode = q["mode"]
        view = q["view"]
        panel = p["index"]
        lang = p["lang"]
        camera = view == "screen"
        positions[lang] += 1
        assert (
            k == rec["n"] == score["n"] == q["index"]
            and item["line"] == positions[lang]
        )
        assert score["mode"] == mode and q["lang"] == lang
        assert q["task"]["page"] == (
            {"file": p["sha"] + ".png"}
            if camera
            else "\n".join(
                " ".join(r[f]["text"] for f in ("name", "address", "phone"))
                for r in p["rows"]
            )
        )
        if "input" in ids:
            source = packet(ids["input"])
            if camera:
                key = panel, ids["input"]
                if key not in images:
                    raw = c.check(s.W / (p["sha"] + ".png"), p["sha"]).read_bytes()
                    with Image.open(BytesIO(raw)) as im:
                        im = im.convert("RGBA")
                    cuts = rec["trace"]["picture"]["cuts"]
                    for glyph, box in zip(source.original.cells, cuts, strict=True):
                        if box is None:
                            continue
                        rect = im.crop(tuple(box[:4]))
                        assert (
                            rect.size == (glyph.width, glyph.height)
                            and rect.tobytes() == glyph.rgba
                        )
                        paper += 1
                    images[key] = cuts
                else:
                    assert images[key] == rec["trace"]["picture"]["cuts"]
            assert all(
                a == b or (a, b) == ("？", "?")
                for a, b in zip(
                    q["task"]["question"], rec["text"]["question"], strict=True
                )
            )
            if not camera:
                assert all(
                    a == b or (a, b) == ("\n", " ")
                    for a, b in zip(
                        q["task"]["page"], rec["text"]["input"], strict=True
                    )
                )
        if "answer" in ids:
            a, b = rec["trace"]["bounds"]
            proof = packet(ids["citation"])
            answer = packet(ids["answer"])
            assert (
                source.reading.cells[a:b] == proof.reading.cells == answer.reading.cells
            )
            assert source.original.cells[a:b] == proof.original.cells
            verified += 1
        result = score["counts"]
        if q["row"] is None:
            assert camera and q["donor"] != panel
            word = pages[q["donor"]]["rows"][0]["name"]["text"]
            assert word in q["task"]["question"] and not any(
                word.casefold() in c[f]["text"].casefold()
                for c in p["rows"]
                for f in ("name", "address", "phone")
            )
            refused = (
                item.get("status") == "declined"
                and "answer" not in ids
                and not item["complete"]
            )
            assert int(refused) == result["refused"]
            totals[lang, mode, "blank"] += 1
            totals[lang, mode, "refused"] += refused
            continue
        row = p["rows"][q["row"]]
        target = row[q["role"]]["text"]
        assert row["name"]["text"] in q["task"]["question"]
        right = locate(p, rec, q, camera)
        good = item["complete"] and matches(item["text"], target, q["role"])
        assert (
            result["correct"] == good
            and result["right_cell"] == right
            and result["located"] == (good and right)
        )
        combo = lang, mode, view, panel, q["row"]
        heads[combo] = heads.get(combo, True) and good and right
        rows_by_id.setdefault(combo, set()).add(q["role"])
    assert all(v == {"phone", "address"} for v in rows_by_id.values())
    data = {}
    for key, hit in heads.items():
        lang, mode, view, panel, _ = key
        v = (
            data.setdefault(lang, {})
            .setdefault(mode, {})
            .setdefault(view, dict(venues=0, both=0, panels={}))
        )
        v["venues"] += 1
        v["both"] += hit
        m = v["panels"].setdefault(panel, [0, 0])
        m[0] += hit
        m[1] += 1
    for lang, a in data.items():
        for mode, u in a.items():
            v = u["screen"]
            v["absent"] = totals[lang, mode, "blank"]
            v["refused"] = totals[lang, mode, "refused"]
    return data, paper, verified


def main(pin):
    t, b, grade = s.begin(
        "check", "grade", pin, [s.R / "check.py", "equisymbol/paired_stream.py"]
    )

    def before(stage, pin):
        d = c.read(s.A / (stage + ".json"), pin)
        c.verify(d["bindings"])
        for k, h in d["files"].items():
            c.check(s.W / k, h)
        return d

    em = before("emit", grade["emit"])
    panels = before("panel", em["panel"])
    capture = before("capture", panels["capture"])
    data = before("source", capture["source"])
    pages = c.read(s.W / s.PAGES)
    n = original(pages, data)
    questions = list(c.consume(s.W / s.PANEL, panels["files"][s.PANEL]))
    answers = list(c.consume(s.W / s.RECORDS, em["files"][s.RECORDS]))
    detail = "answers.checked.jsonl.gz"
    decisions = list(c.consume(s.W / detail, grade["files"][detail]))
    with ZipFile(s.W / s.STREAMS) as store:
        live = [json.loads(x) for x in store.read("live.jsonl").splitlines()]
        assert live == [[r["lang"], r["output"]] for r in answers]
        counts, cells, proofs = verify(pages, questions, answers, decisions, store)
    assert len(answers) == 8 * n + 2 * len(pages) and proofs == grade["audit"]["bound"]
    decision = {}
    for lang, a in counts.items():
        for mode, u in a.items():
            for view, v in u.items():
                info = grade["counts"][lang][mode][view]
                assert info["both"]["located"] == v["both"] and v["venues"] == info["n"]
                for k, (both, total) in v["panels"].items():
                    rec = grade["panels"][k][mode][view]
                    assert both == rec["both"]["located"] and total == rec["n"]
                if view == "screen":
                    assert info["fields"]["absent"]["refused"] == v["refused"]
                    ok = (
                        v["both"] / v["venues"] >= 0.80
                        and v["refused"] / v["absent"] >= 0.80
                    )
                    decision[mode] = decision.get(mode, True) and ok
    assert decision == grade["decision"]
    s.close(
        "check",
        t,
        b,
        {},
        grade=pin,
        source=capture["source"],
        photos=len(pages),
        questions=len(answers),
        venues=n,
        distinct_visible_cells=cells,
        proofs=proofs,
        counts=counts,
        decision=decision,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
