"""Independent SQL reconstruction of upper counts, ties and per-arm errors."""

import sqlite3
from contextlib import closing
from time import perf_counter
import sys

from research.glyph_law.quotation import ceiling as study
from research.glyph_law.quotation import data, compare
from research.glyph_law import inputs
from research.stream_exam_kit import load_rows
from research.stream_legend import write, sha

DEST = study.PUBLIC / "recount.json"


def totals(db, rows, invariant=True):
    # Only integer indices and the identity of the visible source enter this join.
    db.executescript("""
    CREATE TABLE item(uid TEXT PRIMARY KEY, family INTEGER, visible TEXT,
      position INTEGER, first INTEGER, second INTEGER, missing INTEGER, bad INTEGER);
    CREATE TABLE reply(uid TEXT, system TEXT, exact INTEGER, placed INTEGER,
      valid INTEGER, PRIMARY KEY(uid,system));
    """)
    for e in rows:
        db.execute(
            "insert into item values (?,?,?,?,?,?,?,?)",
            (
                e["id"],
                e["page"],
                e.get("visible"),
                e["pos"],
                e.get("first"),
                e.get("after"),
                int(e["missing"]),
                int(not e["missing"] and (not e["fits"] or not e["singleton"])),
            ),
        )
        for arm, r in e.get("records", {}).items():
            db.execute(
                "insert into reply values (?,?,?,?,?)",
                (
                    e["id"],
                    arm,
                    r["success"],
                    r.get("placed", 0),
                    int(r["comparable"] and r["valid"] and r["replay"]),
                ),
            )
    # LIFT = 1, HALT = 2 in the fixed event alphabet.
    db.execute("""CREATE VIEW usable AS SELECT *, (first=1 AND second=2) AS can
                   FROM item WHERE missing=0""")

    def query(q):
        return db.execute(q).fetchone()

    n, fam, missing, bad = query(
        "SELECT count(*),count(distinct family),sum(missing),sum(bad) FROM item"
    )
    a, b, c = query(
        "SELECT count(*) filter(where first!=1), count(*) filter(where first=1 and second!=2),count(*) filter(where can) FROM usable"
    )
    (four,) = query("SELECT count(*) FROM (select family FROM usable GROUP BY family HAVING sum(can)=4)")
    groups, different, conflicts, cap = query("""
      WITH interval AS (SELECT visible,position,min(first) AS lo,max(first) AS hi,
         min(second)!=max(second) AS conflict,sum(can) AS eligible
         FROM usable GROUP BY visible,position),
      per_input AS (SELECT visible, count(*)>1 AS different,
         (min(lo)!=max(hi) OR max(conflict)) AS unstable, max(eligible) AS best
         FROM interval GROUP BY visible)
      SELECT count(*),coalesce(sum(different),0),coalesce(sum(unstable),0),coalesce(sum(best),0) FROM per_input
    """)
    (mismatch,) = query("SELECT count(*) FROM reply WHERE valid=0")
    by_arm = {
        k: dict(exact=x, right_first=r, missed_feasible=m)
        for k, x, r, m in db.execute("""SELECT system,sum(exact),sum(placed),sum(can AND exact=0)
           FROM reply JOIN usable USING(uid) GROUP BY system""")
    }
    counts = dict(
        rows=n,
        pages=fam,
        missing=missing,
        bad_position=bad,
        first_failure=a,
        stop_failure=b,
        feasible=c,
        gate_mismatches=mismatch,
        all_four_feasible=four,
        groups=groups,
        different_answers=different,
        gate_conflicts=conflicts,
    )
    ok = bool(invariant and not (missing or bad or mismatch or conflicts))
    return dict(counts=counts, verified=ok, ceiling=cap if ok else None, writers=by_arm)


def report(pin):
    start = perf_counter()
    cg = inputs.bounds(4, False)
    if DEST.exists():
        raise FileExistsError(DEST)
    record = data.checked(study.RESULT, pin)
    assert record["registration"] == study.PLAN and record["code"] == sha(study.__file__)
    parent = data.checked(compare.RESULT, record["comparison"])
    rows = list(load_rows(study.LEDGER, record["ledger"]))
    assert len(rows) == len({r["id"] for r in rows}) == 1440
    stats = {}
    for category, study_value in record["statistics"].items():
        key, flag = category.rsplit("/", 1)
        bucket = [r for r in rows if r["track"] == key and r["blank"] == int(flag == "blank")]
        assert len(bucket) == 8 * (52 if key == "original/en" else 64)
        with closing(sqlite3.connect(":memory:")) as db:
            v = totals(db, bucket, parent["invariant"])
        assert v == study_value, (category, v, study_value)
        for arm, numbers in v["writers"].items():
            src = parent["statistics"][key]["arms"][arm][flag]
            assert numbers["exact"] == src["pictures"] + src["exchange"]
        stats[category] = v["ceiling"]
    assert len(stats) == 6
    cost = inputs.receipt(cg, start)
    assert cost["seconds"] < 1800 and not cost["swap_bytes"]
    write(DEST, dict(result=pin, rows=len(rows), ceiling=stats, code=sha(__file__), cost=cost))
    print("terminal", sha(DEST), flush=True)


if __name__ == "__main__":
    report(*sys.argv[1:])
