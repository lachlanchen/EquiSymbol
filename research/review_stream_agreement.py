"""Bind the inspected pages and drawings. Public evidence contains aggregates only."""

from collections import Counter
import cv2

from research.stream_agreement_sources import (
    P,
    D,
    MANIFEST,
    acquire,
    file,
    propose,
    enrolled,
    read,
    write,
    sha,
)
from research.stream_caption_pages import MANIFEST as PRIOR
from research.train_stream_caption import PIN
from research.train_stream_column import SUBJECTS, references
from research.review_stream_routing import truth
from research.train_stream_routing import SOURCE, ANNOTATIONS

SUPPLIED = "da481be87efaabd0562d619c9b6fef651011f57a2315d81470ab71fdbebd14f4"
REVIEW = "672ff41d8576ea0e3f89158cc94d1a3e6994e3b5b8b98adaa0a3a653cb02c4a5"
FILE = D / "checked.json"
RECEIPT = P / "reference.json"


def link():
    if sha(MANIFEST) != SUPPLIED or sha(FILE) != REVIEW or sha(PRIOR) != PIN:
        raise ValueError("Changed visual review")
    return {
        str(f): sha(f) for f in (P / "study.md", MANIFEST, PRIOR, "research/review_stream_agreement.py")
    }


def pairs():
    records = read(FILE)
    source = enrolled(SUPPLIED)
    assert [r["id"] for r in source] == list(records)
    for r in source:
        q = records[r["id"]]
        assert q["title"] and len(set(q["title"])) == len(q["title"])
        assert q["proposal"] == sha(file(r))
        inputs = read(file(r))
        assert inputs["page"] == r["id"] and inputs["png"] == r["png"]
        values = [(h["box"], label) for h, label in zip(inputs["hits"], q["labels"], strict=True)]
        assert [sum(box[1::2]) for box, s in values] == sorted(set(sum(box[1::2]) for box, s in values))
        yield r, q["title"], values


def labels(pin):
    if not pin or sha(RECEIPT) != pin or link() != read(RECEIPT)["bindings"]:
        raise ValueError("Incorrect caption commitment")
    return list(pairs())


def main():
    if RECEIPT.exists():
        raise FileExistsError(RECEIPT)
    cv2.setNumThreads(1)
    bind = link()
    names = set()
    for split in ("fit", "dev", "test"):
        names.update("".join(references(split, SUBJECTS)))
    names.update("".join(truth(SOURCE, ANNOTATIONS)[1].values()))
    counts = Counter()
    old_titles = 0
    rare = 0
    n = 0
    known = read(PRIOR)["references"]["fit"]["labels"]
    for r, title, hits in pairs():
        picture = acquire(r)
        assert propose(r, picture) == read(file(r))
        old_titles += int(bool(names & set(title)))
        names.update(title)
        n += 1
        for (l0, t, x, y), word in hits:
            assert 0 <= l0 < x <= picture.width and 0 <= t < y <= picture.height
            counts[word] += 1
            rare += int(word not in known)
    write(
        RECEIPT,
        dict(
            bindings=bind,
            checked=REVIEW,
            pages=n,
            marks=sum(counts.values()),
            counts=counts,
            title_recurs=old_titles,
            unknown_strings=rare,
            note="Visual model review. All original columns, candidate overlays, printed names and their captions were checked. All proposed rectangles accepted. Variants count only when explicit in the heading. No outside human review.",
        ),
    )
    print(sha(RECEIPT), n, sum(counts.values()), rare, old_titles)


if __name__ == "__main__":
    main()
