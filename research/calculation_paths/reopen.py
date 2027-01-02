"""Check every opened image, feedback action, glyph width and selected index."""

from collections import Counter
from math import isfinite
import sys
from zipfile import ZipFile

from equisymbol.paired_stream import PairedStrip
from equisymbol.phrase_ink.alphabet import MAX_MARKS
from equisymbol.written_numbers.forms import Form
from equisymbol.calculation_paths import choice
from research.written_numbers.reopen import recover, inspect
from . import study as s, panel, observe, emit
from .study import c


def sample(tape, a, read):
    actions = a["actions"]
    trace = a["trace"]
    out = a["output"]
    eos = a["stop"] == "eos"
    assert trace and a["stop"] in ("eos", "limit")
    assert (len(actions) == MAX_MARKS) == (not eos) and len(actions) <= MAX_MARKS
    packet = read(out) if out else None
    if out:
        sheet = PairedStrip.loads(packet)
        assert sheet.original == sheet.reading
        assert (
            list(tape.observed(packet)) == actions
            and tape.ink.display(packet) == a["text"]
        )
    else:
        assert not actions and not a["text"]
    replay = tape.abc.recover(tape.ink, packet, a["widths"])
    assert len(replay) + int(eos) == len(trace)
    marks = []
    for step, (key, top, p, peak, decision) in enumerate(trace):
        assert 0 <= key == decision < tape.abc.count and 0 <= top < tape.abc.count
        assert isfinite(p) and isfinite(peak) and 0 < p <= 1 and 0 < peak <= 1
        assert (not key) == (eos and step == len(trace) - 1)
        if key:
            assert replay[step] == key
            feedback, cell = tape.abc.feedback(tape.ink, key)
            assert feedback == key
            marks.extend(cell)
    assert marks == actions


def main(pin):
    t, b = s.begin(
        "reopen",
        *emit.CODE,
        "research/written_numbers/reopen.py",
        s.R / "reopen.py",
        c.check(s.path("emit"), pin),
    )
    d = s.read("emit", pin)
    o = s.read("observe", d["observe"])
    base = s.read("panel", o["panel"])
    assert o["panel"] == d["panel"]
    tape = emit.old.course.previous.tapes()
    form = Form(tape, "work")
    stats = {k: Counter() for k in d["stats"]}
    audit = Counter()
    seen = set()
    with ZipFile(s.file(base, panel.PIXELS)) as photos, ZipFile(
        s.file(o, observe.SHOTS)
    ) as ink, ZipFile(s.file(d, emit.INK)) as z:

        def read(key):
            seen.add(key + ".eqr")
            return panel.contents(z, key, "eqr")

        source_members = set()
        for i, (q, v, row) in enumerate(
            zip(
                s.rows(base, panel.QUESTIONS),
                s.rows(o, observe.OBSERVED),
                s.rows(d, emit.REPLIES),
                strict=True,
            )
        ):
            assert (
                row["ordinal"] == i
                and q["key"] == row["key"] == v["key"]
                and row["view"] == v["view"]
            )
            assert q["source"] == c.digest(q["text"])
            audit["crops"] += inspect(tape, q, v, photos, ink)
            audit["requests"] += 1
            source_members.add(v["typed"] + ".eqr")
            if v["view"]:
                source_members.add(v["view"] + ".eqr")
                marks = tape.observed(panel.contents(ink, v["view"], "eqr"))
                p = form.plan(marks) if marks else None
            else:
                p = None
            if p is None or not p.within:
                assert (
                    not row["paths"]
                    and row["choice"] is None
                    and row["ordinary"] is None
                )
                audit["missing"] += 1
                continue
            assert (
                row["input"] == len(p.line)
                and row["blocked"] == p.unknown
                and row["status"] == "read"
            )
            assert len(row["paths"]) == choice.SLOTS
            assert choice.choose(row["paths"]) == row["choice"]
            recover(tape, row["ordinary"], read)
            emit.add(stats["ordinary"], row["ordinary"])
            for j, a in enumerate(row["paths"]):
                sample(tape, a, read)
                emit.add(stats["paths"], a)
                if j == 0:
                    assert all(k == top for k, top, *_ in a["trace"])
            a = row["ordinary"]
            vote = row["paths"][row["choice"]["index"]]
            reference = row["paths"][0]
            audit.update(
                queries=1,
                replies=1 + choice.SLOTS,
                choice_matches=int(vote["output"] == reference["output"]),
                ordinary_same=int(
                    (reference["output"], reference["stop"]) == (a["output"], a["stop"])
                ),
                ordinary_actions=int(
                    [step[0] for step in reference["trace"]]
                    == [step[0] for step in a["trace"]]
                ),
            )
        assert (
            set(z.namelist()) == seen and len(z.namelist()) == len(seen) == d["members"]
        )
        assert set(ink.namelist()) == source_members and len(ink.namelist()) == len(
            source_members
        )
    assert (
        stats == d["stats"]
        and audit["requests"] == s.COUNT
        and audit["queries"] == d["eligible"]
    )
    print(audit, flush=True)
    s.finish(
        "reopen",
        t,
        b,
        emit=pin,
        observe=d["observe"],
        panel=d["panel"],
        stats=stats,
        audit=audit,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
