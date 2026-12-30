"""Map archived enrollment to the complete historical reserve by identity."""

from collections import Counter

from research.reading_confirmation import reserve as roster
from research.visual_dialogue import common as c

SOURCE = "0d355be4fb1de43132ba1b929b3d9ec0bc5ab9e5b74eb3f0d838669d6489c759"


def project(docs, originals, responses):
    def indexed(rows):
        out = {r["id"]: r for r in rows}
        if len(out) != len(rows):
            raise ValueError("Ambiguous reading-confirmation ID")
        return out

    named = indexed(docs)
    src = indexed(originals)
    gold = indexed(responses)
    if not (src.keys() == gold.keys() and named.keys() <= src.keys()):
        raise ValueError("Incomplete candidate or enrollment ledger")
    for k in src:
        if gold[k]["key"] != src[k]["key"]:
            raise ValueError("Wrong source collection")
    for k, r in named.items():
        if any(r[q] != src[k][q] for q in ("key", "questions", "passage")):
            raise ValueError("Source changed on a previously registered ID")
    return [gold[k] for k in named]


def targets(docs):
    receipt = c.read(roster.OUT, SOURCE)
    original = c.read(roster.X, receipt["inputs"])
    responses = c.read(roster.Y, receipt["targets"])
    picked = project(docs, original, responses)
    assert len(picked) == 256 and len(responses) == len(original) == 288
    assert Counter(r["key"] for r in original) == {k: 72 for k in roster.NAMES}
    assert Counter(r["key"] for r in picked) == {k: 64 for k in roster.NAMES}
    return picked
