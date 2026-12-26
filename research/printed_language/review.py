"""Check and seal one masked vote per distinct visible book response."""

import sys
from . import study as s, seal
from research.visual_dialogue import common as c

BALLOT = s.W / "votes.json"
CATEGORIES = {
    "coherent",
    "uncertain",
    "repeats",
    "unrelated",
    "incoherent",
    "unreadable",
    "refusal",
    "explanation",
    "empty",
}


def validate(record, votes):
    if set(votes) != set(record["cards"]) or not votes:
        raise ValueError("Missing or additional vote")
    for k, v in votes.items():
        if (
            set(v) != {"grade", "basis"}
            or v["grade"] not in CATEGORIES
            or not isinstance(v["basis"], str)
            or not 8 <= len(v["basis"].strip()) <= 800
        ):
            raise ValueError("Expected a grade and a short justification for " + k)


def main(pin):
    t = s.begin("review")
    report = s.read("sealed", pin)
    assert report["responses"] == 864 and not report["reference_text_read"]
    seal.validate(report)
    votes = c.read(BALLOT)
    validate(report, votes)
    bound = report["bindings"] | s.bind(s.path("sealed"), s.R / "review.py")
    s.publish(
        "review",
        t,
        bound,
        ballot=c.sha(BALLOT),
        sealed=pin,
        distinct=len(votes),
        unmasked_answers=False,
        reader="One model reviewer, aware of project and thresholds, prior content familiarity unknown. Reader saw only anonymous paired images in shuffled order.",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
