"""Independent sign, exposure, threshold and paired-interval reconstruction."""

from base64 import b64decode
from collections import Counter
import sys

import numpy as np

from equisymbol.visual_dialogue import reading
from research.visual_dialogue import common as c
from . import study as s


def main(pin):
    tick = s.begin("recount")
    result = s.read("result", pin)
    written = s.read("write", result["write"])
    data = s.read("data", written["data"])
    b = result["bindings"] | s.bind(s.path("result"), s.R / "recount.py")
    answers = {r["id"]: r for r in c.consume(s.RAW, written["raw"])}
    controls = []
    moves = Counter()
    for t in c.consume(s.TARGETS, data["targets"]):
        r = answers.pop(t["id"])
        a, d = r["first"]
        e, f = r["second"]
        margin = a + f - d - e
        assert margin / 2 == r["margin"]
        letter = reading.channel(
            reading.opaque(b64decode(r["carrier"], validate=True))
        ).spelling()
        assert letter == ("AB"[margin <= 0])
        topic, family, lang, want = (
            t["collection"],
            t["family"],
            t["language"],
            t["book"],
        )
        for name, x in (("book_last", f - e), ("book_first", a - d), ("both", margin)):
            controls.append((name, topic, family, lang, want, x > 0, x == 0))
            if name != "both" and (margin > 0) != (x > 0):
                moves[topic, name, "gain" if (margin > 0) == want else "loss"] += 1
    assert not answers and len(controls) == 3 * result["total"]
    assert data["absent"] == result["absent"]
    allow = benefit = True

    def count(rows):
        return {
            name: dict(
                n=len(section),
                book=sum(r[5] for r in section),
                ties=sum(r[6] for r in section),
                correct=sum(r[4] == r[5] for r in section),
            )
            for name in ("both", "book_last", "book_first")
            for section in [[u for u in rows if u[0] == name]]
        }

    for topic in sorted({r[1] for r in controls}):
        selection = [r for r in controls if r[1] == topic]
        total = count(selection)
        assert result["requests"][topic] == total
        if topic == "order":
            for lang in ("en", "zh"):
                group = count([r for r in selection if r[3] == lang])
                assert result["order"][lang] == group and group["both"]["n"] == 256
                allow &= group["both"]["book"] >= 231
        elif topic in ("sign", "word"):
            family = sorted({r[2] for r in selection})
            n = len(family)
            score = result["primary"][topic]
            assert n == score["n"] >= 16 and len(selection) == 12 * n
            for pos, name in ((True, "book"), (False, "ordinary")):
                assert score["halves"][name] == count(
                    [r for r in selection if r[4] == pos]
                )
            wrong = {(r[0], r[2]) for r in selection if r[4] != r[5]}
            groups = {m: [int((m, k) not in wrong) for k in family] for m in total}
            assert score["correct"] == {k: sum(v) for k, v in groups.items()}
            allow &= sum(groups["both"]) / n >= 0.75
            indices = np.random.Generator(np.random.PCG64(1200796)).choice(
                n, (10000, n)
            )
            for alt in ("book_first", "book_last"):
                d = [a - b for a, b in zip(groups["both"], groups[alt], strict=True)]
                delta = np.take(d, indices).sum(axis=1) / n
                lo, hi = (float(v) for v in np.percentile(delta, [2.5, 97.5]))
                check = dict(
                    gains=d.count(1), losses=d.count(-1), delta=sum(d) / n, ci=[lo, hi]
                )
                assert score["comparisons"][alt] == check
                benefit &= lo > 0
        else:
            assert topic in ("arc", "mgsm", "ifeval")
            allow &= total["both"]["book"] / total["both"]["n"] <= 0.05
    assert allow == result["eligible"] and benefit == result["advantage"]
    s.publish(
        "recount",
        tick,
        b,
        result=pin,
        replies=len(controls) // 3,
        eligible=allow,
        advantage=benefit,
        movements={"/".join(k): v for k, v in sorted(moves.items())},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
