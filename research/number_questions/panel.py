"""Project only the actual passage and question, at full length, for inference."""

from collections import Counter
from zipfile import ZipFile
import sys
from research.paragraph_arithmetic import panel as old, course, grade
from . import study as s
from .study import c


def overlap(data, split):
    seen = course.corpus(split)
    pages = set()
    queries = set()
    both = set()
    for article in seen.values():
        h = grade.clean(article["passage"])
        pages.add(h)
        for q in article["qa_pairs"]:
            t = grade.clean(q["question"])
            queries.add(t)
            both.add((h, t))
    counts = Counter()
    prior = []
    for d in data.values():
        h = grade.clean(d["passage"])
        prior.append(h in pages)
        counts["passages"] += int(h in pages)
        for x in d["qa_pairs"]:
            t = grade.clean(x["question"])
            counts["queries"] += int(t in queries)
            counts["pairs"] += int((h, t) in both)
    return dict(counts), prior


def main(pin):
    t, b = s.start(
        "panel", s.R / "panel.py", s.prev.R / "grade.py", *old.dependencies()
    )
    assert pin == s.SOURCE
    data = s.raw()
    by_split = {k: overlap(data, k) for k in ("train", "dev")}
    img = old.printer("en", "serif")
    labels = {}
    entries = []

    def draw(f):
        with ZipFile(f, "w") as z:
            dest = old.Images(z)

            def add(text):
                if text not in labels:
                    labels[text] = (
                        dest.add(old.old.printq(img, text))
                        if img.supports(text)
                        else None
                    )
                return labels[text]

            for h, (key, row) in enumerate(data.items()):
                page = course.visible(row["passage"])
                pg = add(page)
                for x in row["qa_pairs"]:
                    q = course.visible(x["question"])
                    entries.append(
                        dict(
                            i=len(entries),
                            id=x["query_id"],
                            base=s.qid(x),
                            article=h,
                            name=key,
                            page=page,
                            question=q,
                            printed=pg,
                            query=add(q),
                            unseen=not any(x[1][h] for x in by_split.values()),
                        )
                    )

    pictures = c.install(s.W / "inputs.zip", draw)
    assert len(entries) == len({x["id"] for x in entries}) == 947 and len(data) == 75
    assert len({x["base"] for x in entries}) == 623
    s.finish(
        "panel",
        t,
        b,
        files={
            "inputs.zip": pictures,
            "sources.gz": c.rows(s.W / "sources.gz", entries),
        },
        count=len(entries),
        pages=len(data),
        distinct_questions=len({x["question"] for x in entries}),
        unseen=sum(x["unseen"] for x in entries),
        overlap={k: v[0] for k, v in by_split.items()},
        longest={k: max(len(x[k]) for x in entries) for k in ("page", "question")},
        eligible=sum(bool(x["printed"] and x["query"]) for x in entries),
        images=len(set(labels.values()) - {None}),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
