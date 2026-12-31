"""Check the two private volumes and project only question images for inference."""

import sys
from collections import Counter
import cv2
from PIL import ImageDraw
from equisymbol.document_eye import history as m
from research.book_history import sources, emit, score
from . import study as s, questions
from .study import h, c

SOURCES = s.WORK / "requests.gz"
TARGETS = s.WORK / "references.gz"
REVIEW = s.WORK / "review.json"


def check(doc, review):
    used = set()
    expected = c.read(s.WORK / "proposals.json", doc["proposals"])
    checked = c.read(REVIEW, review)
    assert len(checked) == len(expected) == 2 * s.N
    changes = []
    for (r, image), orig, t in zip(
        sources.pictures(doc["cases"]), expected, checked, strict=True
    ):
        assert r["ordinal"] == t["ordinal"] and t["png"] == r["png"] == orig["png"]
        head = t["head"]
        assert len(head) == 1 and all(m.ink.supported(head, sf) for sf in [False, True])
        key = r["book"], head
        ok = key not in used
        used.add(key)
        assert 1 <= len(t["boxes"]) <= 8
        prev = 0
        for a, b, u, v in t["boxes"]:
            assert 0 <= a < u <= image.width and prev <= b < v <= image.height
            prev = v
        if t["boxes"] != [o["box"] for o in orig["hits"]]:
            face = image.convert("RGB")
            d = ImageDraw.Draw(face)
            for box in t["boxes"]:
                d.rectangle(box, outline=(205, 22, 71), width=2)
            dest = s.WORK / ("verified-" + str(t["ordinal"]) + ".png")
            if not dest.exists():
                c.install(
                    dest, lambda f: face.crop((670, 65, 886, 1350)).save(f, "PNG")
                )
            changes.append(t["ordinal"])
        yield r | t | dict(eligible=ok)
    assert changes == [14, 24]


def render(q):
    strip = m.picture(emit.value(q))
    return m.ink.visual_hash(strip)


def main(openings, review):
    cv2.setNumThreads(1)
    start, b = s.start(
        "panel",
        s.R / "review.py",
        s.path("openings"),
        h.R / "turns.py",
        h.R / "emit.py",
        h.R / "score.py",
        h.V / "ink.py",
        h.S / "history.py",
        h.path("review"),
        h.path("lessons"),
    )
    doc = s.read("openings", openings)
    rows = list(check(doc, review))
    lessons = h.read("lessons", s.OLD["lessons"])
    training = c.read(h.file(lessons, "lessons.json"))
    current = list(questions.prompts(rows, h.BOOKS))
    _, reused = score.references(s.OLD["review"])
    assert len(reused) == 960
    count = Counter(r["book"] for r in rows if r["eligible"])
    assert set(count) == set(h.BOOKS) and min(count.values()) >= 16
    coherent = {v["text"] for v in current if v["language"] != "glyph"}
    old = {v["text"] for v in reused}
    alltext = {
        v["frame"].replace("○", v["head"]) for fam in training.values() for v in fam
    }
    heads = {v["head"] for fam in training.values() for v in fam}
    assert not coherent.intersection(old | alltext)
    roster = [
        dict(
            panel=name,
            ordinal=j,
            digest=render(r),
            **{k: r[k] for k in ("print", "text", "damage")},
        )
        for name, part in zip(s.PANELS, [current, reused], strict=True)
        for j, r in enumerate(part)
    ]
    assert all(m.ink.supported(r["text"], r["print"] == "camera") for r in roster)
    targets = [
        dict(
            i=r["ordinal"],
            book=r["book"],
            shown=r["head"] in heads,
            isolated=r["head"] in alltext,
            used=r["eligible"],
            drawings=len(r["boxes"]),
        )
        for r in rows
    ]
    s.end(
        "panel",
        start,
        b,
        openings=openings,
        review=review,
        targets=c.rows(TARGETS, rows),
        requests=c.rows(SOURCES, roster),
        queried=count,
        earlier=len(reused),
        fresh=len(current),
        character_exposures=sum(t["shown"] for t in targets),
        isolated_exposures=sum(t["isolated"] for t in targets),
        drawings=sum(t["drawings"] for t in targets),
        subjects=targets,
        other_questions=len(coherent),
        repeat_questions=0,
        prior=dict(s.OLD),
        corrections=[14, 24],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
