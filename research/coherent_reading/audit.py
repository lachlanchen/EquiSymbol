"""Independent SQL aggregation from the persisted applications and answer grades."""

import sqlite3
import sys
from . import grade as assess, study as s, emit
from .study import c


def audit(db, results, valid, tilt):
    def get(sql, *args):
        return db.execute(sql, args).fetchall()

    rows = 0
    limits = {}
    check = []
    for key, lang_key in (
        ("upright", "en"),
        ("upright", "zh"),
        ("traditional", "tc"),
        ("tilted", "en"),
        ("tilted", "zh"),
        ("support", "en"),
        ("support", "zh"),
        ("support", "external"),
        ("museum", "en"),
        ("museum", "tc"),
        ("museum", "sc"),
    ):
        where = " from visits where panel=? and lang=? and donor=?"
        for donor in [0, 1] if key == "museum" else [0]:
            vals = key, lang_key, donor
            if key == "museum":
                meta = results["natural"][lang_key]["other" if donor else "correct"]
            elif key == "support":
                meta = results["support"][lang_key]
            elif key == "tilted":
                meta = results["rotated"][lang_key]
            else:
                meta = results["fixed"][lang_key]
            n, legal, correct, offered, kept, declines, other = get(
                """select count(*),sum(available),sum(hit),sum(show),sum(hit*show),
               sum((1-yes)*(1-show)*available),sum(other)"""
                + where,
                *vals,
            )[0]
            rows += n
            assert (n, legal, correct, offered, kept, correct - kept) == tuple(
                meta[k] for k in ("n", "available", "exact", "shown", "kept", "lost")
            )
            paired = None
            if lang_key != "external":
                v = get(
                    """select article,count(*),min(case when yes=0 then available*(1-show)
                    when panel='support' then hit*show else hit end)"""
                    + where
                    + " group by article",
                    *vals,
                )
                assert all(y == 2 for _, y, _ in v)
                paired = sum(p for _, _, p in v)
                assert meta["pairs" if key == "support" else "both"] == paired
            if key == "tilted":
                assert meta["other"] == other
                check.append(
                    correct >= 29
                    and correct > other
                    and correct > {"en": 0, "zh": 3}[lang_key]
                )
            if key == "support":
                assert (
                    declines == meta["declines"]
                    and (kept + declines) / n == meta["balanced"]
                )
            limits[key, lang_key, donor] = (correct, kept, paired)
    assert rows == 1814
    fixed = [
        limits[k, m, 0]
        for k, m in (("upright", "en"), ("upright", "zh"), ("traditional", "tc"))
    ]
    retention = all(20 * y >= 17 * x and x > 0 for x, y, _ in fixed[:2])
    exact = [z[0] for z in fixed]
    museum = [limits["museum", k, 0][0] for k in ("en", "sc", "tc")]
    other = sum(limits["museum", k, 1][0] for k in ("en", "sc", "tc"))
    assert results["museum"] == dict(actual=sum(museum), other=other, n=48)
    criteria = dict(
        pixel_and_repeat=valid,
        traditional=exact[2] >= 110,
        keep_reading=all(x >= y for x, y in zip(exact, [192, 150, 122], strict=True)),
        tilt=(not tilt) or all(check),
        museum=min(museum) >= 6 and sum(museum) >= max(30, 20 + other),
    )
    extra = dict(english=limits["support", "en", 0][2] >= 64, keep=retention)
    direct = all(criteria.values())
    decision = dict(
        direct=direct,
        checks=criteria,
        extra=extra,
        optional=direct and all(extra.values()),
    )
    assert decision == results["decision"]
    return decision, len(limits), rows


def main(pin):
    t, b = s.begin(
        "audit",
        s.R / "audit.py",
        s.R / "grade.py",
        s.R / "emit.py",
        c.check(s.path("score"), pin),
    )
    results = s.read("score", pin)
    verified = s.read("verification", results["verification"])
    state = s.read("export", results["export"])
    raw = s.read("outputs", results["source"])
    s.file(raw, emit.PICTURES)
    conn = sqlite3.connect(":memory:")
    conn.execute(
        """create table visits (idx primary key,panel,lang,donor,article,available,hit,yes,show,other)"""
    )
    for j, (r, q) in enumerate(
        zip(s.rows(raw, emit.LOG), s.rows(results, assess.DETAIL), strict=True)
    ):
        u = q["case"]
        assert q["index"] == j == r["index"] and r["case"] == u
        legal = "result" in r
        assert legal is q["available"] and r.get("layer") == q["response"]
        offer = legal and r["result"]["support"] >= state["cut"]
        assert offer is q["show"]
        panel = u["part"]
        lang = "tc" if panel == "traditional" else u.get("source", u["lang"])
        assert lang == q["tag"]
        conn.execute(
            "insert into visits values(?,?,?,?,?,?,?,?,?,?)",
            (
                j,
                panel,
                lang,
                u.get("donor", 0),
                u.get("pair", u.get("pid")),
                legal,
                q["exact"],
                q["yes"],
                offer,
                q["companion"],
            ),
        )
    d, groups, n = audit(conn, results, verified["all_checks"], state["tilt"])
    conn.close()
    print(d, flush=True)
    s.finish("audit", t, b, score=pin, panels=groups, checked=n, decision=d)


if __name__ == "__main__":
    main(*sys.argv[1:])
