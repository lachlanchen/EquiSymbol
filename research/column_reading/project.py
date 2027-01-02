"""Verify the directory, required scripts and repetitions before model access."""

from collections import Counter, defaultdict
from io import BytesIO
import sys
from PIL import Image

from research.answer_runs import lessons, course
from research.open_reading.corpus import signature, Overlap
from . import capture, directory as d, study as s
from .study import c

PLAN = "9d65580b7667e8fa014b37a4ad4734eb1ed6a60d2e6589520473ae888380471e"
BOOK = "inputs.jsonl.gz"
KEYS = "targets.jsonl.gz"
ROOT = s.W / "screens"
VIEWS = ("original", "exchanged")
CODE = [
    s.R / "project.py",
    s.R / "directory.py",
    s.R / "capture.py",
    c.check(s.A / "design.md", PLAN),
]


def image(sha):
    data = c.check(ROOT / (sha + ".png"), sha).read_bytes()
    with Image.open(BytesIO(data)) as im:
        assert im.format == "PNG" and not im.getexif()
        return im.convert("RGBA")


def exchange(pic, columns):
    left, right = (tuple(round(x) for x in v) for v in columns)
    (a, t, b, u), (d, r, e, v) = left, right
    top = min(t, r)
    bottom = max(u, v)
    assert (
        a < b <= d < e and 0 <= a < e <= pic.width and 0 <= top < bottom <= pic.height
    )
    gap = d - b
    first = e - d
    second = b - a
    offset = a + first
    out = pic.copy()
    out.paste(pic.crop((d, top, e, bottom)), (a, top))
    if gap:
        out.paste(pic.crop((b, top, d, bottom)), (offset, top))
    out.paste(pic.crop((a, top, b, bottom)), (offset + gap, top))
    changed = [(a, r, offset, v), (offset + gap, t, e, u)]
    return out, changed, [first + gap, -second - gap]


def rearrange(pic, meta):
    out, new, delta = exchange(pic, meta["columns"])
    reversed_, _, back = exchange(out, new)
    assert pic.tobytes() == reversed_.tobytes() and out.tobytes() != pic.tobytes()
    assert back == [-delta[1], -delta[0]]
    boxes = []
    for i, item in enumerate(meta["fields"]):
        x, y, r, b = item["box"]
        shift = delta[i // 2]
        box = [x + shift, y, r + shift, b]
        assert pic.crop(item["box"]).tobytes() == out.crop(box).tobytes()
        boxes.append(box)
    data = BytesIO()
    out.save(data, format="PNG")
    blob = data.getvalue()
    pin = c.digest(blob)
    d.put(ROOT / (pin + ".png"), blob)
    return pin, boxes


def inventory(records, archive):
    pages = []
    answers = []
    identifiers = set()
    sequence = set()
    for v, addr in zip(records, archive["cases"], strict=True):
        district = v["family"]
        lang = v["lang"]
        assert v["photo"] == addr["sha"] and v["id"] == addr["id"]
        assert v["source"]["url"] == addr["publisher"] and v["lang"] == addr["lang"]
        ids, values = d.values(d.html(capture.cached(v["source"])), lang)
        if lang == "en":
            assert not identifiers.intersection(ids)
            identifiers.update(ids)
        else:
            assert set(ids) <= identifiers
        assert [p["field"] for p in v["fields"]] == capture.FIELDS
        gold = [p["value"] for p in v["fields"]]
        assert ["".join(x.split()) for x in values] == [
            "".join(x.split()) for x in gold
        ]
        assert [c.digest(w) for w in gold] == addr["fields"]
        pic = image(v["photo"])
        assert list(pic.size) == v["size"]
        other, boxes = rearrange(pic, v)
        questions = archive["queries"][lang]
        assert questions == capture.QUERY[lang] and len(set(questions)) == 5
        unit = dict(id=v["id"], family=district, lang=lang)
        pages.append(
            dict(
                **unit,
                original=v["photo"],
                exchanged=other,
                typed=v["typed"],
                questions=questions,
            )
        )
        answers.append(
            dict(
                **unit,
                expected=gold + [None],
                original=[e["box"] for e in v["fields"]],
                exchanged=boxes,
            )
        )
        sequence.add((district, lang))
    assert len(sequence) == len(pages) == archive["districts"] * 2
    return pages, answers


def exposure(doc, pages):
    # Reconstitute only the inputs selected in the training manifest.
    staff = {
        r["uid"]: r for r in s.question.rows(doc, course.ROSTER) if not r["calibration"]
    }
    n = len(staff)
    assert n == doc["train"]["lines"]
    examples = {
        signature(text) for p in pages for text in (p["typed"], *p["questions"])
    }
    queries = {signature(q) for p in pages for q in p["questions"]}
    entire = {signature(p["typed"]) for p in pages}
    seen = Counter()
    matcher = Overlap(sorted(examples))
    totals = defaultdict(Counter)
    for key, x in lessons.available(totals):
        if x["uid"] not in staff:
            continue
        r = staff.pop(x["uid"])
        assert (
            key == r["domain"]
            and r["source"] == c.digest(x["p"])
            and r["question"] == c.digest(x["q"])
        )
        p = signature(x["p"])
        q = signature(x["q"])
        seen["question_equal"] += int(q in queries)
        seen["passage_equal"] += int(p in entire)
        seen["shared47"] += int(matcher.matches(p) or matcher.matches(q))
    assert not staff
    return dict(train=n, fields=len(examples), **seen)


def main(seal, course_pin):
    assert course_pin == s.COURSE
    t, b = s.begin(
        "projection",
        *CODE,
        *course.CODE,
        c.check(s.path("screens"), seal),
        c.check(s.question.path("course"), course_pin),
    )
    catalogue = s.read("screens", seal)
    assert catalogue["eligible"]
    doc = s.question.read("course", course_pin)
    assert lessons.publisher() == doc["inputs"]
    sources = c.read(s.file(catalogue, capture.DATA))
    pages, answers = inventory(sources, catalogue)
    print("ready", len(pages), flush=True)
    overlaps = exposure(doc, pages)
    files = {BOOK: c.rows(s.W / BOOK, pages), KEYS: c.rows(s.W / KEYS, answers)}
    print("census", overlaps, flush=True)
    s.finish(
        "projection",
        t,
        b,
        screens=seal,
        course=course_pin,
        count=len(pages),
        families=catalogue["districts"],
        files=files,
        overlaps=overlaps,
        inputs=[
            dict(
                id=q["id"],
                original=q["original"],
                exchanged=q["exchanged"],
                typed=c.digest(q["typed"]),
            )
            for q in pages
        ],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
