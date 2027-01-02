"""Commit one masked investigator assessment before loading translation references."""

import sys

from . import study as s, verify as v
from .study import c

INCOMING = "assessment-incoming.json"
VOTES = "assessment.jsonl.gz"
SCALE = {"W": "whole", "P": "partial", "M": "miss"}


def validate(panel, submission):
    assert len(set(x["id"] for x in panel)) == len(panel)
    assert set(submission) == {x["id"] for x in panel}
    out = []
    for item in panel:
        code = submission[item["id"]]
        assert code in SCALE and (item["reply"] or code == "M")
        out.append(dict(id=item["id"], grade=SCALE[code]))
    return out


def main(pin, answers):
    t, b = s.begin(
        "ballot",
        s.R / "ballot.py",
        c.check(s.path("verification"), pin),
        c.check(s.initial.A / "evaluation.md", v.previous.RULES),
    )
    verified = s.read("verification", pin)
    source = list(s.rows(verified, v.BLIND))
    votes = validate(source, c.read(s.W / INCOMING, answers))
    base = c.rows(s.W / VOTES, votes)
    assert votes == list(c.consume(s.W / VOTES, base))
    s.finish(
        "ballot",
        t,
        b,
        verification=pin,
        outputs=verified["outputs"],
        files={VOTES: base},
        key=verified["files"][v.KEY],
        packet=verified["files"][v.BLIND],
        cards=len(votes),
        incoming=answers,
        reviewer="One masked bilingual model review by the investigator. Prior exposure to these sections and to the previous writer, no arm labels, unknown pretraining exposure. Descriptive only.",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
