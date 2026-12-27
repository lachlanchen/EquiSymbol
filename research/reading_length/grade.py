"""Join either new writer only after complete replay of both delivery archives."""

from collections import Counter
import sys

from research.reading_on import grade as g
from . import release, study as z
from .study import o

PAIRS = [
    ("length", b)
    for b in ("follow", "jump", "single", "lead", "length/other_q", "length/other_p")
]


def decision(panels):
    def positive(key):
        return all(
            item["paired"][key]["exact"]["interval"][0] > 0 for item in panels.values()
        )

    wins = {b: positive(a + "_" + b) for a, b in PAIRS}
    return dict(
        advantage=all(wins[b] for b in ("follow", "jump", "single")),
        useful=all(wins[b] for b in ("lead", "length/other_q", "length/other_p")),
        positive=wins,
    )


def blocks(values):
    """Positions predictable without a fresh call, from each possible starting point."""
    # This measures certificate coverage. The study still evaluates every position.
    longest = Counter(values)
    return dict(
        letters=len(values),
        forced=len(values) - longest[0],
        two=sum(d >= 2 for d in values),
        four=sum(d >= 4 for d in values),
        eight=sum(d >= 8 for d in values),
        longest=max(values, default=0),
    )


def main(pin, original):
    t, bound = z.begin(
        "result",
        z.R / "grade.py",
        o.R / "grade.py",
        z.path("seal"),
        o.path("seal"),
        *release.INTERNAL,
    )
    answers, bank, roster, sizes = g.closed(
        pin, study=z, restore=release.restore, count=6
    )
    baseline, old_bank, old_roster, old_sizes = g.closed(original)
    assert (
        roster == old_roster and bank == old_bank and answers.keys() == baseline.keys()
    )
    print("Verified", len(answers), "rows times 17 responses", flush=True)
    progress = {}
    for panel in o.PANELS:
        progress[panel] = {}
        for mode in o.MODES:
            key = g.name("length", mode)
            hist = Counter()
            near = 0
            for (p, i), v in answers.items():
                if panel != p:
                    continue
                rec, _, photo, question = v[key]
                assert (photo, question) == baseline[p, i][g.name("follow", mode)][-2:]
                hist.update(rec["horizon"])
                near += rec["near"]
            progress[panel][mode] = dict(
                **blocks(list(hist.elements())), hist=dict(hist), near=near
            )
    for key in baseline:
        assert not baseline[key].keys() & answers[key].keys()
        answers[key].update(baseline[key])
    scores = g.assess(answers, bank, roster)
    panels = g.aggregate(scores, PAIRS, z.SEED, z.FITS)
    for key, panel in panels.items():
        for mode in o.MODES:
            assert (
                progress[key][mode]["letters"]
                == panel["summary"][g.name("length", mode)]["length"]
            )
    g.save(
        t,
        bound,
        pin,
        scores,
        panels,
        dict(**sizes, **old_sizes),
        decision(panels),
        study=z,
        original=original,
        advance=progress,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
