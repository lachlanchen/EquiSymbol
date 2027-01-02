"""Verify observed streams, new controls, terminal answers and drawing feedback."""

from collections import Counter
import sys
from zipfile import ZipFile
from research.direct_questions import study as prior, emit as reference, panel
from research.written_numbers.reopen import recover
from . import study as s, emit
from .study import c

CODE = [*emit.CODE, "research/written_numbers/reopen.py", s.R / "reopen.py"]


def same(x, y):
    if x is None or y is None:
        return (x == y,) * 4
    return (
        x["text"] == y["text"] and x["output"] == y["output"],
        x["stop"] == y["stop"],
        x["actions"] == y["actions"]
        and x["widths"] == y["widths"]
        and [w[0] for w in x["trace"]] == [w[0] for w in y["trace"]],
        x == y,
    )


def main(pin):
    t, b = s.begin("reopen", *CODE, c.check(s.path("emit"), pin))
    doc = s.read("emit", pin)
    base, last, checks, camera, grade = emit.links(doc["prior"])
    assert doc["weights"] == last["weights"] and doc["reference"] == grade["emit"]
    old, new = emit.tapes()
    assert emit.alphabet.manifest(old, new) == doc["inventory"]
    a, d, moved, plan = emit.paired(camera, old, new)
    assert len(plan) == base["groups"] == doc["groups"]
    controls = iter(
        q for q in prior.rows(base, reference.REPLIES) if q["model"] == "trained"
    )
    stream = iter(s.rows(doc, emit.REPLIES))
    count = Counter()
    parity = Counter()
    totals = {}
    seen = set()
    with ZipFile(s.file(doc, emit.INK)) as z, ZipFile(
        prior.file(base, reference.INK)
    ) as r:

        def read(k):
            seen.add(k + ".eqr")
            return panel.contents(z, k, "eqr")

        def ref(k):
            return panel.contents(r, k, "eqr")

        for arm in emit.ARMS:
            wider = arm in ("output", "both")
            tape = new if wider else old
            ctr = totals[arm] = Counter()
            for meta, p in d if arm in ("input", "both") else a:
                row = next(stream)
                assert (
                    row["model"] == arm
                    and all(row[k] == x for k, x in meta.items())
                    and row["answers"].keys() == p.keys()
                )
                ans = row["answers"].get("ask")
                if arm == "original":
                    prev = next(controls)
                    assert all(prev[k] == x for k, x in meta.items())
                    control = prev["answers"].get("ask")
                    if control:
                        recover(old, control, ref)
                    ok = same(ans, control)
                    parity["requests"] += 1
                    for k, eq in zip(
                        ("surface", "stop", "sequence", "all_fields"), ok, strict=True
                    ):
                        parity[k] += int(eq)
                if not ans:
                    count["absent"] += 1
                    continue
                recover(tape, ans, read)
                ctr.update(
                    input=len(p["ask"].line),
                    issued=1,
                    empty=int(ans["output"] is None),
                    decisions=len(ans["trace"]),
                    marks=len(ans["actions"]),
                )
                ctr[ans["stop"]] += 1
                count["verified"] += 1
                count["returned"] += len(ans["actions"])
                count["decisions"] += len(ans["trace"])
            assert dict(ctr) == doc["counts"][arm]["counts"]
        assert (
            not next(stream, None)
            and not next(controls, None)
            and len(seen) == len(z.namelist()) == doc["members"]
            and seen == set(z.namelist())
        )
    assert (
        count["verified"] == doc["trials"]
        and count["verified"] + count["absent"] == doc["requests"] == 8 * s.COUNT
    )
    print(parity, count, flush=True)
    s.finish("reopen", t, b, emit=pin, parity=parity, counts=count, totals=totals)


if __name__ == "__main__":
    main(*sys.argv[1:])
