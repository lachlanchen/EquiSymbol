"""Reconstruct every training action through both resolutions of the same source."""

import sys
from collections import Counter
from equisymbol.visual_dialogue import volume, field_alphabet as m, reading
from research.visual_dialogue import common as c
from research.inline_glyphs import choose, prepare as cache, traces
from research.page_alphabet import project as earlier
from . import study as s


def data(pin):
    rec = s.read("data", pin)
    rows = list(c.consume(s.FIT, rec["projection"]))
    assert len(rows) == rec["cases"] == 12288
    return rows


def step(bank, q):
    actions = []
    for piece in q["pieces"]:
        i = piece["address"] - 1
        assert bank.action(i).cells[0].digest == piece["mark"]
        a = i if piece["picture"] else i + m.N
        j, shown, _ = bank.transfer(a)
        if a >= m.N:
            assert reading.channel(shown).spelling() == piece["text"]
        actions.append(j)
    actions.append(bank.transfer(m.END)[0])
    assert len(actions) <= m.CAP
    return actions


def main():
    start = s.begin("data")
    pre = s.earlier.read("prefix", s.PREFIX)
    parent = s.earlier.read("fit-page", s.PARENT)
    assert parent["prefix"] == s.PREFIX
    c.check(s.earlier.weights("page"), parent["weights"])
    bound = parent["bindings"] | s.bind(
        s.R / "project.py", s.earlier.path("prefix"), s.earlier.path("fit-page")
    )
    rows = choose.source(s.REQUESTS, "fit")
    assert len(rows) == 3072
    ledger = []
    totals = Counter()
    with volume.library() as book, cache.Data(s.PLANES) as planes:
        _, order = earlier.order(planes.turns)
        assert order == pre["order"] == parent["order"]
        for i, r in enumerate(rows):
            sheet = traces.supplied(book, r)
            motor = m.Bank.open(sheet)
            totals["available"] += sum(motor.available[m.N : m.END])
            totals["printed"] += motor.sources
            totals["originals"] += motor.count
            # Test the inverse on *all* eligible resolutions, also the unused ones.
            for j, ok in enumerate(motor.available):
                if ok:
                    a, cells, packet = motor.transfer(j)
                    assert a == j
                    totals["bank_bytes"] += len(packet)
                    totals["bank_cells"] += len(cells)
            assert len(r["questions"]) == 4
            for j, q in enumerate(r["questions"]):
                v = planes.turns[4 * i + j]
                assert (v["index"], v["j"], v["rank"], v["count"]) == (
                    i,
                    j,
                    r["rank"],
                    motor.count,
                )
                actions = step(motor, q)
                assert len(actions) <= len(v["y"])
                totals["picture"] += sum(a < m.N for a in actions)
                totals["fine"] += sum(m.N <= a < m.END for a in actions)
                totals["stops"] += 1
                totals["old"] += len(v["y"])
                totals["new"] += len(actions)
                ledger.append(
                    dict(
                        index=i,
                        j=j,
                        rank=r["rank"],
                        count=motor.count,
                        mask=motor.available,
                        y=actions,
                    )
                )
            if (i + 1) % 384 == 0:
                print(i + 1, totals["new"], flush=True)
        assert len(ledger) == len(planes.turns) == 12288
    assert totals["new"] == totals["picture"] + totals["fine"] + totals["stops"]
    s.publish(
        "data",
        start,
        bound,
        prefix=s.PREFIX,
        parent=s.PARENT,
        order=order,
        train=s.REQUESTS,
        projection=c.rows(s.FIT, ledger),
        totals=dict(totals),
        cases=len(ledger),
        groups=len(rows),
        pools=Counter(r["pool"] for r in rows),
    )


if __name__ == "__main__":
    assert len(sys.argv) == 1
    main()
