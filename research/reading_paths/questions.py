"""Freeze the independently selected pages and their private answer keys."""

import sys
from . import study as p, roster
from .study import c, ed

LEDGER = "private-questions.json"
REVIEW = "70c4364e158195449923d6e2b6d5a483386942f0fb90507ddd8a1ef9a2c19e51"
ASK = "ask.gz"
KEY = "key.gz"


def main(roster_pin):
    tick, bind = p.begin(
        "questions",
        p.R / "roster.py",
        p.R / "questions.py",
        p.path("roster"),
        p.S / "pages.py",
    )
    from equisymbol.document_eye import pages

    base = p.read("roster", roster_pin)
    fixed = c.read(p.file(base, roster.INCIDENT))
    questions = c.read(p.W / LEDGER, REVIEW)
    assert fixed == base["locations"] and len(fixed) == len(questions) == 72
    cues = []
    answers = []
    for i, (loc, record) in enumerate(zip(fixed, questions, strict=True)):
        assert i == loc["ordinal"] and all(record[k] == v for k, v in loc.items())
        assert record["edition"] == ed.ALL[i // 8]
        text = record["question"]
        assert 1 <= len(text) <= 96 and text.strip() == text
        assert text.endswith("?" if i < 32 else "？")
        # Years in an example are legitimate. Exclude the source page number.
        assert str(record["page"]) not in text
        ink = c.digest(b"".join(pages.bitmap(ch) for ch in text))
        cues.append(dict(i=i, edition=record["edition"], question=text, ink=ink))
        alts = record["answers"]
        assert alts and all(a and a.strip() == a for a in alts)
        answers.append(
            dict(i=i, edition=record["edition"], page=record["page"], answers=alts)
        )
    assert len(set(x["ink"] for x in cues)) == 72
    first = {}
    for r in p.rows(base, roster.HEAD):
        book = r["edition"]
        if book not in first:
            assert r["page"] == base["headers"][book]["first"]
            first[book] = dict(digest=c.digest(r["head"]), page=r["page"], found=True)
    assert tuple(first) == ed.ENGLISH[:3]
    files = {k: c.rows(p.W / k, values) for k, values in ((ASK, cues), (KEY, answers))}
    assert (
        list(c.consume(p.W / ASK, files[ASK])) == cues
        and list(c.consume(p.W / KEY, files[KEY])) == answers
    )
    p.publish(
        "questions",
        tick,
        bind,
        files=files,
        roster=roster_pin,
        review=REVIEW,
        first=first,
        physical="Poppler render, one model review of each nominated question page and the first header in each dictionary.",
        total=len(cues),
        english=32,
        chinese=40,
        max_length=max(len(r["question"]) for r in cues),
        qualified=len(answers),
        unusable=0,
        reviewers_human=0,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
