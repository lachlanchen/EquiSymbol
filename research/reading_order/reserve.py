"""Commit the article and the two identifiers without seeing any predictions."""

import sys
from pathlib import Path
from zipfile import ZipFile, ZipInfo
from collections import Counter
from research.open_reading import corpus as d, reserve as render
from . import study as s
from .study import c

DATA = Path(".local/public-qa-v1/raw")
FILES = {
    "en": "e4c57d1c9143aaa1c5d265ba5987a65f4e69528d2a98f29d6e75019b10344f29",
    "zh": "691d0b3359bc6b8faa8de931dfdfe21d50a65861ae348e32a0d1a0190b0c8835",
}
SOURCES = "sources.jsonl.gz"
IMAGES = "pictures.zip"
REFERENCES = "references.jsonl.gz"
BIND = [
    s.R / "reserve.py",
    Path("research/open_reading/reserve.py"),
    Path("research/open_reading/corpus.py"),
    *(x[0] for x in render.FACES.values()),
]


def hash_id(label, identifier):
    return c.digest(f"{label}:20270102:{identifier}".encode())


def selected(articles):
    for group, pair in enumerate(zip(articles["en"], articles["zh"], strict=True)):
        a, b = pair
        eligible = []
        for index, (x, y) in enumerate(
            zip(a["paragraphs"], b["paragraphs"], strict=True)
        ):
            ids = [z["id"] for z in x["qas"]]
            if ids != [z["id"] for z in y["qas"]] or len(set(ids)) != len(ids):
                raise ValueError("Questions do not align")
            if len(ids) >= 2:
                eligible.append((hash_id("reading-order", ids[0]), index))
        if not eligible:
            continue
        _, i = min(eligible)
        order = sorted(
            range(len(a["paragraphs"][i]["qas"])),
            key=lambda j: hash_id("question-order", a["paragraphs"][i]["qas"][j]["id"]),
        )[:2]
        yield (
            group,
            i,
            order,
            {
                lang: item["paragraphs"][i]
                for lang, item in zip(("en", "zh"), pair, strict=True)
            },
        )


def make(articles):
    rows, refs = [], []
    seen = set()
    stats = Counter()

    def archive(fp):
        def picture(x, lang):
            value = d.clean(x)
            try:
                image = render.print_page(value, lang)
            except (ValueError, OSError):
                stats["render_error"] += 1
                return None
            key = c.digest(image)
            if key not in seen:
                z.writestr(ZipInfo(key + ".png"), image)
                seen.add(key)
            return key

        with ZipFile(fp, "w") as z:
            for group, index, order, p in selected(articles):
                source = dict(group=group, index=index, order=order)
                ref = dict(group=group)
                for lang, paragraph in p.items():
                    questions = [paragraph["qas"][j] for j in order]
                    pictures = [picture(q["question"], lang) for q in questions]
                    source[lang] = dict(
                        page=picture(paragraph["context"], lang), questions=pictures
                    )
                    refs_lang = [[a["text"] for a in q["answers"]] for q in questions]
                    assert all(refs_lang)
                    ref[lang] = dict(
                        page=paragraph["context"],
                        answers=refs_lang,
                        questions=[q["question"] for q in questions],
                        ids=[q["id"] for q in questions],
                    )
                    stats[lang + "_same_picture"] += int(pictures[0] == pictures[1])
                rows.append(source)
                refs.append(ref)

    images = c.install(s.W / IMAGES, archive)
    assert len(rows) == len(refs) > 0 and len({x["group"] for x in rows}) == len(rows)
    return dict(
        articles=len(rows),
        questions=len(rows) * 2,
        unique=len(seen),
        counts=stats,
        files={
            IMAGES: images,
            SOURCES: c.rows(s.W / SOURCES, rows),
            REFERENCES: c.rows(s.W / REFERENCES, refs),
        },
    )


def main(pin):
    assert pin == s.PLAN
    files = {
        lang: c.check(DATA / ("xquad." + lang + ".json"), key)
        for lang, key in FILES.items()
    }
    t, b = s.begin("reservation", *BIND, *files.values())
    texts = {lang: c.read(p)["data"] for lang, p in files.items()}
    assert len(texts["en"]) == len(texts["zh"]) == 48
    for rows in texts.values():
        spans = [p for a in rows for p in a["paragraphs"]]
        assert len(spans) == 240 and sum(len(x["qas"]) for x in spans) == 1190
    data = make(texts)
    print(
        data["articles"], data["questions"], data["unique"], data["counts"], flush=True
    )
    s.finish("reservation", t, b, **data)


if __name__ == "__main__":
    main(*sys.argv[1:])
