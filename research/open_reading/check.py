"""Second derivation from private outputs and targets. Publish aggregates only."""

from collections import defaultdict
import re
import sqlite3
import string
import sys
from unicodedata import category, normalize

import numpy as np
from rapidfuzz.distance import Indel

from . import study as s
from .study import c


def parts(txt, lang):
    x = (
        normalize("NFKC", txt)
        .lower()
        .translate(str.maketrans("‐‑–—−‘’“”", "-----''\"\""))
    )
    if lang == "en":
        plain = "".join(ch for ch in x if ch not in string.punctuation)
        return tuple(re.sub(r"\b(?:the|an|a)\b", " ", plain).split())
    return tuple(
        ch for ch in x if not ch.isspace() and not category(ch).startswith("P")
    )


def score(reply, refs, lang):
    y = parts(reply, lang)
    z = [parts(x, lang) for x in refs]
    assert all(z)
    # Edit on sorted units counts precisely the unmatched multiset members.
    return (
        int(any(y == w for w in z)),
        max(Indel.normalized_similarity(sorted(y), sorted(w)) for w in z),
    )


def main(pin):
    t, b = s.begin("check", s.R / "check.py", c.check(s.path("score"), pin))
    result = s.read("score", pin)
    panel = s.read("reservation", result["reservation"])
    outputs = s.read("outputs", result["outputs"])
    db = sqlite3.connect(":memory:")
    db.execute(
        "CREATE TABLE ans (pid,side,mode,completed,answer,packet,PRIMARY KEY(pid,side,mode))"
    )
    for row in s.rows(outputs, "predictions.jsonl.gz"):
        ok = int(row["status"] == "chosen")
        assert ok == int(bool(row.get("answer")))
        db.execute(
            "INSERT INTO ans VALUES (?,?,?,?,?,?)",
            (
                row["pid"],
                row["side"],
                row["arm"],
                ok,
                row.get("answer", ""),
                row.get("packet"),
            ),
        )
    refs = {
        (d["pid"], i): v
        for d in s.rows(panel, "answers.jsonl.gz")
        for i, v in enumerate(d["values"])
    }
    db.execute(
        "CREATE TABLE facts(lang,article,pid,side,mode,completed,exact,f1,PRIMARY KEY(pid,side,mode))"
    )
    seen = set()
    for sample in s.rows(result, "scores.jsonl.gz"):
        pid = sample["pid"]
        side = sample["side"]
        query = refs[pid, side]
        assert query["id"] == sample["query"]
        seen.add((pid, side))
        for arm, ok, answer, packet in db.execute(
            """
            SELECT mode,completed,answer,packet FROM ans WHERE pid=? AND side=?
            UNION ALL SELECT 'companion',completed,answer,packet FROM ans
            WHERE pid=? AND side=1-? AND mode='print'
        """,
            (pid, side, pid, side),
        ):
            hit, f = score(answer, query["gold"], sample["lang"])
            prior = sample["arms"][arm]
            assert (
                hit == prior["exact"]
                and abs(f - prior["f1"]) < 1e-13
                and packet == prior["packet"]
            )
            assert bool(ok) == (prior["unavailable"] is None)
            db.execute(
                "INSERT INTO facts VALUES (?,?,?,?,?,?,?,?)",
                (sample["lang"], sample["group"], pid, side, arm, ok, hit, f),
            )
    assert seen == set(refs)
    detail = {}
    for lang in ("en", "zh"):
        p = result["estimates"][lang]
        agg = {}
        by = defaultdict(dict)
        for mode, n, complete, right, f1 in db.execute(
            """
           SELECT mode, COUNT(*), SUM(completed), SUM(exact), AVG(f1)
             FROM facts WHERE lang=? GROUP BY mode
        """,
            (lang,),
        ):
            prior = p["arms"][mode]
            (both,) = db.execute(
                """
              SELECT SUM(a.exact*b.exact)
              FROM facts a JOIN facts b USING(pid,mode,lang)
              WHERE a.side=0 AND b.side=1 AND a.lang=? AND a.mode=?
            """,
                (lang, mode),
            ).fetchone()
            assert n == p["n"] and right == prior["exact"] and both == prior["both"]
            assert (
                n - complete == sum(prior["failures"].values())
                and abs(f1 - prior["f1"]) < 1e-13
            )
            agg[mode] = dict(n=n, complete=complete, exact=right, both=both, f1=f1)
        for mode, art, n, diff in db.execute(
            """
           SELECT a.mode,a.article, COUNT(*),SUM(b.exact-a.exact)
           FROM facts a JOIN facts b USING(lang,article,pid,side)
           WHERE a.lang=? AND b.mode='print' GROUP BY a.article,a.mode
        """,
            (lang,),
        ):
            by[art][mode] = (n, diff)
        assert len(by) == p["titles"]
        keys = sorted(by)
        rng = np.random.Generator(np.random.PCG64(30270203))
        draw = rng.integers(len(by), size=(10000, len(by)))
        matrix = np.vstack([np.bincount(row, minlength=len(keys)) for row in draw])
        checks = {}
        for k in ("typed", "companion", "donor"):
            n, d = (matrix @ np.array([by[a][k] for a in keys])).T
            x = sorted(d / n)

            def percentile(pct):
                i, v = divmod((len(x) - 1) * pct, 1000)
                return float((x[i] * (1000 - v) + x[i + 1] * v) / 1000)

            limits = [percentile(25), percentile(975)]
            assert np.allclose(limits, p["printed_minus"][k]["ci"], atol=1e-13, rtol=0)
            checks[k] = limits
        ok = (
            len(by) >= 24
            and p["n"] >= 96
            and agg["print"]["exact"] >= p["n"] * 0.30
            and min(checks[i][0] for i in ("companion", "donor")) > 0
        )
        assert ok == p["quantitative_pass"]
        detail[lang] = dict(groups=len(by), arms=agg, ci=checks, eligible=ok)
    assert all(a["eligible"] for a in detail.values()) == result["quantitative_pass"]
    s.finish("check", t, b, score=pin, rows=len(refs) * 4, results=detail)


if __name__ == "__main__":
    main(*sys.argv[1:])
