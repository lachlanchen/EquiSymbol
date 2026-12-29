"""Reuse the same Follow writer on every selected passage, including controls."""

from collections import Counter
import sys
import torch
from research.reading_on import write as prior
from . import collection as d, course as k, study as s, release as a
from .study import c, o
from .release import r
from . import discrete

FOLLOW = "8a57e3e2b253fc1b51e86681cfc5ea6e711a43651f33a0b94ca3082b61d276ad"


def tasks(data, picks):
    # Reuse only physically identical ordered pairs. The exchanged selection is
    # written in response to the recipient's question, just as in the other arms.
    agenda = {}
    for row, rec in zip(data.rows, picks, strict=True):
        selection = data.choice(row, rec)
        query = row["q"]
        for key in d.ALL:
            line = row["windows"][selection[key]]
            agenda[line, query] = key == "original" or agenda.get((line, query), False)
    return agenda


@torch.inference_mode()
def main(pin):
    t, b = s.begin(
        "write",
        s.R / "write.py",
        s.R / "discrete.py",
        s.path("pickup"),
        o.path("follow"),
        o.R / "write.py",
        *a.SOURCES,
        *k.SOURCES,
        gpu=True,
    )
    roster, data, picks = d.load_cases(pin)
    original = s.W / "first-write.gz"
    if original.exists():
        c.check(original, discrete.FIRST)
        c.check(s.W / "calls.gz", discrete.FIRST)
        c.check(s.W / "repeat.gz", discrete.REPLAY)
    assert roster["rows"] == len(data.rows)
    state = o.read("follow", FOLLOW)
    assert state["roster"] == s.ROSTER and state["preflight"] == k.PRE
    torch.set_float32_matmul_precision("highest")
    start = o.s.energy()
    room = k.base()
    path = o.W / "follow.safetensors"
    writers = dict(follow=room.writer("follow", path, state["files"][path.name]))
    requests = tasks(data, picks)
    keys = list(requests)
    costs = Counter()
    answers = {}
    for i in range(0, len(keys), prior.GROUP):
        parts = keys[i : i + prior.GROUP]
        jobs = [
            (
                dict(mode="normal" if requests[(p, q)] else "page"),
                data.ink(p),
                data.ink(q),
            )
            for p, q in parts
        ]
        outputs = prior.predict(room, writers, jobs, costs)
        for k0, dst in zip(parts, outputs, strict=True):
            answers[k0] = dst["arms"]
        if i % 500 == 0:
            print(i, len(keys), dict(costs), flush=True)
    responses = []
    for row, rec in zip(data.rows, picks, strict=True):
        selection = data.choice(row, rec)
        arms = {}
        for key in d.ALL:
            line = row["windows"][selection[key]]
            outcome = answers[line, row["q"]]
            arms["write_" + key] = outcome["follow"]
            if key == "original":
                arms["transfer"] = outcome["quotation"]
            if key in s.NAMES:
                first = r.lead(data.ink(line))
                arms["lead_" + key] = r.simple(
                    first, (0, len(first) // 128), "boundary"
                )
            if key in d.CASES:
                chosen = rec[key]
                phrase = data.ink(a.quotation(row, rec, key))
                arms["say_" + key] = r.simple(
                    phrase,
                    (chosen["start"], chosen["end"]),
                    "interval",
                    window=chosen["window"],
                )
        assert set(arms) == set(a.METHODS)
        responses.append(dict(id=row["id"], chosen=selection, arms=arms))
    board = k.limit(o.s.measure(start))
    if original.exists():
        files = {
            "calls.gz": discrete.FIRST,
            "repeat.gz": discrete.REPLAY,
            "meter.gz": c.rows(s.W / "meter.gz", responses),
        }
        checked = discrete.report(s.W, files)
    else:
        files = {"calls.gz": c.rows(s.W / "calls.gz", responses)}
        checked = None
    s.publish(
        "write",
        t,
        b,
        files=files,
        pickup=pin,
        source=roster["reserve"],
        comparison_to_first=checked,
        answer=FOLLOW,
        questions=len(responses),
        outputs=len(responses) * len(a.METHODS),
        real_calls=len(answers),
        writer_conditions=len(responses) * len(d.ALL),
        board=board,
        seconds=costs,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
