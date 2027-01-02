"""Use the same three drawings for two different answer assignments on one article."""

from collections import Counter
from zipfile import ZipFile
import numpy as np
from research.ink_in_context import press, compose, study as paper
from research.marked_paragraphs import capture
from . import study as s
from .study import c

HELD = "requests.gz"
DRAW = "pictures.zip"
LABELS = "required.gz"
CODE = [
    s.R / "print_pages.py",
    paper.R / "compose.py",
    paper.R / "press.py",
    paper.R / "study.py",
    paper.base.R / "sources.py",
    paper.base.R / "paper.py",
    c.check(paper.E / "sources.json", s.MATERIAL),
    c.check(paper.E / "cases.jsonl.gz", s.CASES),
    "research/marked_paragraphs/capture.py",
    "research/marked_paragraphs/study.py",
]


def draw(doc, sites, photos, k):
    """Retain both distractors and the original first drawing. No manual corrections."""
    text = doc["page"]
    slots = press.sites(doc, sites, 4)
    assert slots is not None and len(sites) == 2 and len(photos) == 3
    image, boxes = press.compose(doc, [slots[k], *slots[2:]], photos, False)
    ink = 255 - np.asarray(image)
    marks = [compose.point(ink, b) for b in boxes]
    assert len({z["key"] for z in marks}) == 3
    for mark, tile in zip(marks, photos, strict=True):
        assert press.signature(tile) == mark["key"]
    x, y = sites[1 - k][0]
    word = text[x:y]
    used = [slots[k], *slots[2:]]
    assert all(not press.overlap((x, y), span) for span in used)
    residual = text
    for lo, r in sorted(used, reverse=True):
        residual = residual[:lo] + "\ufffc" + residual[r:]
    assert word and word in residual
    u, v = sites[k][0]
    return image, dict(
        mark=k,
        ink=marks,
        answer=word,
        replaced=text[u:v],
        elsewhere=text[u:v] in residual,
        repeated=residual.count(word) > 1,
    )


def source_pairs():
    table = paper.original("follow-ink/sources")
    resources = paper.receive("sources", s.MATERIAL)
    originals = compose.course(table, "panel")
    records = compose.course(table, "references")
    all_ = capture.inputs()
    bound = list(
        c.consume(
            compose.DEST / "reference.jsonl.gz", resources["private"]["reference"]
        )
    )
    assert len(all_) == len(bound) == 594 and len(originals) == len(records) == 338
    actual = [
        (row, gold)
        for row, gold in zip(all_, bound, strict=True)
        if row["source"] == "four"
    ]
    assert len(actual) == len(originals)
    with compose.archive(s.MATERIAL, "four.zip") as z:
        for i, (text, label, (case, prior)) in enumerate(
            zip(originals, records, actual, strict=True)
        ):
            assert (
                label["key"] == text["key"] == case["key"]
                and case["lang"] == text["lang"]
            )
            assert [q["ask"] for q in text["questions"]] == case["asks"]
            ink = compose.ink(compose.get(z, case["views"]["first"]))
            images = []
            for k in (0, 2, 3):
                old = prior["first"][k]
                box = press.chip(ink, old["rect"])
                assert press.signature(box) == old["key"]
                images.append(box)
            yield i, text, label["sites"], case, images


def main():
    t, b = s.begin("print", *CODE)
    items = []
    targets = []
    by = Counter()
    seen = set()

    def write(f):
        with ZipFile(f, "w") as archive:
            for i, doc, sites, case, pieces in source_pairs():
                family = case["article"]
                for side in (0, 1):
                    image, v = draw(doc, sites, pieces, side)
                    key = compose.put(archive, image)
                    assert key not in seen
                    seen.add(key)
                    items.append(
                        dict(index=i, printing=side, photo=key, asks=case["asks"])
                    )
                    targets.append(
                        dict(
                            index=i,
                            printing=side,
                            photo=key,
                            group=family,
                            lang=case["lang"],
                            source=case["key"],
                            **v,
                        )
                    )
                    by[case["lang"]] += 1
                if not i % 80:
                    print("paired articles", i, flush=True)

    files = {
        DRAW: c.install(s.W / DRAW, write),
        HELD: c.rows(s.W / HELD, items),
        LABELS: c.rows(s.W / LABELS, targets),
    }
    assert len(targets) == len(items) == 676
    for i in range(0, 676, 2):
        assert [v["key"] for v in targets[i]["ink"]] == [
            v["key"] for v in targets[i + 1]["ink"]
        ]
    s.finish(
        "print",
        t,
        b,
        source=s.MATERIAL,
        files=files,
        article_cases=338,
        images=len(items),
        linked=len({x["group"] for x in targets}),
        by_language=by,
        questions=2 * len(items),
        replaced_also_present=sum(x["elsewhere"] for x in targets),
        words_repeated=sum(x["repeated"] for x in targets),
    )


if __name__ == "__main__":
    main()
