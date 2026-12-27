"""Does the pointer itself detect the missing subject?"""

import sys
import math
from collections import defaultdict
from equisymbol.visual_dialogue import ink
from . import study as s
from .study import p, c


def check(q, r, t):
    assert all(0 <= x <= 1 + 1e-12 for x in (q, r, t))
    score = q * (1 - r) * (1 - t)
    bound = max(q - r, 0.0) + max(q - t, 0.0)
    assert score - 4 / 27 <= bound + 1e-12
    return score, bound


def main(pin):
    t, b = s.begin(
        "attention",
        s.R / "attention.py",
        s.A / "attention.md",
        s.A / "proof.json",
        "research/formal/AbsentPoint.lean",
        s.path("recount"),
        s.A / "outcomes.jsonl.gz",
    )
    meta = c.read(s.A / "proof.json")
    key = "research/formal/AbsentPoint.lean"
    assert meta["modules"][key]["source"] == b[key]
    tested = s.read("recount", pin)
    result = s.read("result", tested["result"])
    release = s.read("sealed", result["sealed"])
    raw = {}
    for k, h in release["pins"].items():
        entry = s.read("write-" + k, h)
        raw[k] = {
            z["key"]: z
            for z in c.consume(s.W / k / "answers.jsonl.gz", entry["ledger"])
        }
    observed = {}
    coordinates = defaultdict(list)
    for r in c.consume(s.A / "outcomes.jsonl.gz", result["ledger"]):
        split = r["split"]
        label = f'{r["index"]}-{r["view"]}'
        path = s.B if split == "fresh" else p.BANK
        strip = p.m.unroll(
            ink.photo(c.check(path / (label + ".png"), r["source"]).read_bytes())
        )
        n = len(strip.lines)
        assert n <= 12 and sum(u.length for u in strip.lines) <= 2048 - 16 - 12 * n + n
        for k, a in r["arms"].items():
            y = raw[k].pop(split + "-" + label)
            dx, dy = y["displacement"]
            align = strip.focus(2044 + 8 * dx, 16 + 8 * dy)
            if dx >= -0.5:
                assert align is None
            if a["margin_mode"]:
                assert a["margin_empty"] == (align is None)
            if align is None and y["margin_mass"] > 0.5:
                assert not a["issued"] and a["margin_majority"]
            coordinates[split, k].append((dx, align is None))
            if r["view"] != "serif" and split == "fresh" and r["direction"] != "absent":
                obs = observed.setdefault(
                    (r["lang"], k, r["group"], r["direction"]), {}
                )
                field = "erased" if r["view"] == "erased" else str(r["family"] % 2)
                record = (
                    a["margin_mass"],
                    align is None,
                    a["hit"],
                    a["issued"],
                    a["margin_majority"],
                )
                assert obs.setdefault(field, record) == record
    assert all(not x for x in raw.values())
    led = []
    for (lang, k, g, d), vals in observed.items():
        a, left, r = [vals[v] for v in ("erased", "0", "1")]
        score, bound = check(a[0], left[0], r[0])
        led.append(
            dict(
                lang=lang,
                arm=k,
                group=g,
                direction=d,
                q=a[0],
                r=left[0],
                t=r[0],
                score=score,
                change=bound,
                lower=max(0.0, score - 4 / 27),
                outside=a[1],
                null=a[4],
                certified=score > 4 / 27 + 1e-10,
                complete=left[2] and r[2] and not a[3],
            )
        )
    stats = {}
    for lang in ("en", "zh"):
        stats[lang] = {}
        for arm in s.ARMS:
            z = [r for r in led if r["arm"] == arm and r["lang"] == lang]
            assert len(z) == 2 * result["performance"]["fresh"][lang]["groups"]
            stats[lang][arm] = dict(
                n=len(z),
                excess=sum(r["certified"] for r in z),
                outside=sum(r["outside"] for r in z),
                null=sum(r["null"] for r in z),
                complete=sum(r["complete"] for r in z),
                both=sum(r["certified"] and r["complete"] for r in z),
                means={
                    x: math.fsum(r[x] for r in z) / len(z)
                    for x in ("q", "r", "t", "score", "change", "lower")
                },
            )
    s.publish(
        "attention",
        t,
        b,
        recount=pin,
        stats=stats,
        ledger=c.rows(s.A / "triplets.jsonl.gz", led),
        coordinates={
            split + "-" + k: dict(
                n=len(rows),
                within=sum(dx >= -0.5 for dx, _ in rows),
                outside=sum(x for _, x in rows),
                minimum=min(x for x, _ in rows),
            )
            for (split, k), rows in coordinates.items()
        },
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
