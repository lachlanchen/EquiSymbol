"""Recount in a separate path from stored strips, without any of the writer."""

import re
import sqlite3
import sys
import unicodedata

import numpy as np

from radial.ilm.tokens import lexicon
from radial.stream_exchange import loads

from . import study as s, pairs
from .study import c


def number(value):
    value = unicodedata.normalize("NFKC", value).strip()
    if value.endswith("%"):
        value = value[:-1].rstrip()
    left, point, after = value.partition(".")
    parts = left.split(",")
    if len(parts) > 1 and (len(parts[0]) > 3 or any(len(y) != 3 for y in parts[1:])):
        return None
    if not all(
        re.fullmatch("[0-9]+", part) for part in parts + ([after] if point else [])
    ):
        return None
    return "".join(parts) + point + after


def mark(gold, row):
    path = s.OUTPUT / str(row["id"]) / row["arm"] / "answer.eqg"
    packet = c.check(path, row["files"]["answer.eqg"]).read_bytes()
    alphabet = lexicon()
    tape = alphabet.read(loads(packet, alphabet))
    assert not any(sum(v) for v in tape.errors)
    if row["stop"] not in ("close", "stop"):
        return 0
    marks = [alphabet.known(cell) for cell in tape.cells.cells]
    if None in marks:
        return 0
    result = number("".join(marks))
    slot = row["item"] if row["variant"] == 0 else 1 - row["item"]
    return int(result is not None and result == gold[row["page"]][slot])


def main(pin):
    t = s.begin("recount")
    result = s.read("result", pin)
    sealed = s.read("closed", result["sealed"])
    bound = s.bind(
        s.path("result"), s.path("closed"), s.R / "recount.py", s.R / "pairs.py"
    )
    expected = {
        (r["page"], r["language"], r["item"], r["variant"], r["arm"]): int(r["correct"])
        for r in c.consume(s.A / "hits.jsonl.gz", result["hits"])
    }
    gold = {v[0]: tuple(number(w) for w in v[-2:]) for v in pairs.ROWS}
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE q(p,g,j,v,a,y,k,u, PRIMARY KEY (p,g,j,v,a))")
    for r in c.consume(s.TRACE, sealed["rows"]):
        key = (r["page"], r["language"], r["item"], r["variant"], r["arm"])
        hit = mark(gold, r)
        assert hit == expected.pop(key)
        db.execute(
            "INSERT INTO q VALUES (?,?,?,?,?,?,?,?)",
            (*key, hit, int(np.prod(r["grids"][0])), r["elapsed"]),
        )
    assert not expected
    db.execute(
        "CREATE VIEW pair AS SELECT a,p,g,j,min(y) b FROM q GROUP BY a,p,g,j HAVING count(*)=2"
    )
    values = {}
    totals = {}
    for name, stat in result["statistics"].items():
        n, m, k, u = db.execute(
            "SELECT sum(y*(1-v)),sum(y*v),sum(k),sum(u) FROM q WHERE a=?", (name,)
        ).fetchone()
        assert (n, m, k) == (
            stat["original"],
            stat["edited"],
            stat["positions"],
        ) and abs(u - stat["seconds"]) < 1e-8
        counts = db.execute(
            "SELECT p,sum(b),sum(b*(g='en')),sum(b*(g='zh')) FROM pair WHERE a=? GROUP BY p HAVING count(*)=4 ORDER BY p",
            (name,),
        ).fetchall()
        assert counts == [
            (r["page"], r["both"], r["both_en"], r["both_zh"]) for r in stat["by_page"]
        ]
        assert len(counts) == len(gold)
        for i, g in enumerate(("en", "zh"), 2):
            assert stat[g] == sum(v[i] for v in counts)
            assert stat["all_four_" + g] == sum(v[i] == 2 for v in counts)
        values[name] = np.array([r[1] for r in counts])
        assert int(values[name].sum()) == stat["both"]
        totals[name] = [n, m, stat["both"]]
    rng = np.random.default_rng(1261231)
    indices = rng.choice(len(gold), (10000, len(gold)), replace=True)
    for key, row in result["contrast"].items():
        delta = values["packed"] - values[key]
        sample = delta[indices].sum(axis=1) / (4 * len(gold))
        assert np.max(abs(np.quantile(sample, [0.025, 0.975]) - row["ci"])) < 1e-12
        assert delta.sum() / (4 * len(gold)) == row["diff"]
    assert result["favourable"] == (
        len(gold) >= 12
        and values["packed"].mean() > 2
        and result["contrast"]["ink"]["ci"][0] > 0
        and result["contrast"]["large"]["ci"][0] > -0.05
    )
    s.publish(
        "recount",
        t,
        bound,
        result=pin,
        cells=sealed["answers"],
        totals=totals,
        favourable=result["favourable"],
        intervals=len(result["contrast"]),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
