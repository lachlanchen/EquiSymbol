"""Reserve a small, deterministically selected subset before contacting arXiv."""

import re
from collections import Counter
from research.scientific_reading import papers as old
from research.scientific_reading import study as origin
from . import study as s
from .study import c


def rank(split, key):
    return c.digest(f"Paper-on-desk-v1/{split}/{key}")


def inventory():
    for split, n in s.PHASES:
        _, papers = old.original(split)
        assert len(papers) == (888 if split == "train" else 281)
        for i, k in enumerate(sorted(papers, key=lambda k: (rank(split, k), k))[:n]):
            assert re.fullmatch(r"[0-9]{4}\.[0-9]{4,5}", k)
            yield dict(
                split=split,
                ordinal=i,
                id=c.digest(k),
                arxiv=k,
                url=f"https://arxiv.org/pdf/{k}",
                rank=rank(split, k),
                questions=[c.digest(q["question_id"]) for q in papers[k]["qas"]],
            )
        del papers


def main():
    t, b = s.begin(
        "reserve",
        s.R / "sources.py",
        origin.R / "study.py",
        origin.R / "papers.py",
        c.check(origin.ARCHIVE, origin.SOURCE),
    )
    entries = list(inventory())
    assert len({x["id"] for x in entries}) == 48
    assert Counter(y["split"] for y in entries) == dict(s.PHASES)
    assert len({q for e in entries for q in e["questions"]}) == sum(
        len(e["questions"]) for e in entries
    )
    s.finish(
        "reserve",
        t,
        b,
        cases=entries,
        counts={
            k: sum(len(e["questions"]) for e in entries if e["split"] == k)
            for k, n in s.PHASES
        },
    )


if __name__ == "__main__":
    main()
