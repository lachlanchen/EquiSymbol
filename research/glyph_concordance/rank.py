"""Four ranking rules on the same fully closed note corpus."""

import sys
from collections import Counter
from time import monotonic
from research.visual_dialogue import common as c
from research.page_centering import write as earlier
from equisymbol.visual_dialogue import glyph_concordance as g
from . import study as s

MODES = ("hybrid", "single", "reverse", "note")


def items(voices):
    rows = {}
    for r in c.consume(s.GLYPHS, voices["keys"]):
        k = r["pair"], r["slot"]
        assert k not in rows
        rows[k] = dict(r, keys=tuple(bytes.fromhex(v) for v in r["keys"]))
    assert len(rows) == voices["replayed"] == 960
    return rows


def records():
    earlier_rank = s.centered.read("rank", s.PANEL)
    return earlier.ranks(earlier_rank)


def pages(ledger):
    groups = {name: [] for name in s.FAMILIES}
    for i in range(320):
        pairs = [ledger[i, j] for j in (0, 1)]
        lib = pairs[0]["library"]
        assert all(
            p["library"] == lib and p["index"] == len(groups[lib]) for p in pairs
        )
        groups[lib].append(i)
    assert list(map(len, groups.values())) == [128, 128, 64]
    return groups


def score(table, q, visual, key):
    return table.select(
        q[::-1] if key == "reverse" else q,
        visual,
        width=1 if key == "single" else g.ORDER,
        bonus=key != "note",
    )


def main(pin):
    t = s.begin("rank")
    data = s.read("channels", pin)
    x = items(data)
    ledger = records()
    groups = pages(ledger)
    rows = []
    meta = {}
    for name, which in groups.items():
        assert all(x[i, j]["library"] == name for i in which for j in (-1, 0, 1))
        tick = monotonic()
        bank = g.Concordance(x[i, -1]["keys"] for i in which)
        clocks = Counter(index=monotonic() - tick)
        for i in which:
            for j in (0, 1):
                prior = ledger[i, j]["adjusted"]
                visual = prior["scores"]
                q = x[i, j]["keys"]
                result = {}
                for mode in MODES:
                    tick = monotonic()
                    v = score(bank, q, visual, mode)
                    clocks[mode] += monotonic() - tick
                    result[mode] = v.record()
                rows.append(
                    dict(
                        pair=i,
                        slot=j,
                        library=name,
                        index=ledger[i, j]["index"],
                        previous=prior["winner"],
                        votes=result,
                        question=x[i, j]["packet"],
                    )
                )
        meta[name] = dict(
            positions=sum(map(len, bank.documents)),
            postings=bank.postings,
            types=len(bank.posts),
            times=dict(clocks),
            charge=bank.edit_bound,
        )
        print(name, bank.postings, dict(clocks), flush=True)
        del bank
    assert len(rows) == 640
    paths = data["bindings"] | s.bind(
        s.R / "rank.py", s.path("channels"), s.centered.R / "write.py"
    )
    s.publish(
        "rank",
        t,
        paths,
        channels=pin,
        baseline=s.PANEL,
        ledger=c.rows(s.RANK, rows),
        measurements=meta,
        cases=len(rows),
        modes=list(MODES),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
