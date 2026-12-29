"""Second reconstruction from issued addresses and original resolved boxes."""

from collections import defaultdict
import sqlite3
import sys
import numpy as np

from equisymbol.document_eye import field_station
from research.printed_fields import reserve as source
from . import study as h
from .study import c, base as f

MODES = ("agreement", "edit", "unique")


def inside(rect, normalized, size):
    if not normalized or not rect:
        return False
    w, h = size
    a, b, x, y = normalized
    left, top, right, bottom = rect
    return 2 * round(w * a) <= left + right < 2 * round(w * x) and 2 * round(
        h * b
    ) <= top + bottom < 2 * round(h * y)


def decide(task, positive, key, rec, size):
    row = rec["entry"]
    ready = rec["stop"] == "complete"
    issued = bool(row)
    if not positive:
        return dict(returned=issued, complete=ready, success=not issued)
    same = bool(row and row["sheet"] == key["page"])
    title = same and inside(row["head"], key["box"], size)
    out = dict(returned=issued, complete=ready, page=same, head=title, success=title)
    if task == "date":
        code = (rec["output"] or {}).get("tag")
        exact = ready and code["text"] == key["code"]
        tag = same and inside(row["tag"], key["tag"], size)
        out.update(mark=tag, exact=exact, success=title and tag and exact)
    return out


def inventory(k, report):
    store = set()
    with source.records(k).open() as fp:
        import json

        for v in map(json.loads, fp):
            w = v.get("headword") or ""
            if w:
                store.add(w.lower())
    path = c.check(source.roster.database(k), report["headers"][k]["database"])
    with sqlite3.connect("file:" + str(path) + "?mode=ro&immutable=1", uri=True) as db:
        store.update(
            x.lower()
            for (x,) in db.execute("SELECT head FROM text WHERE kind='entry'")
            if x
        )
    return store


def inspect_queries(keys, queries):
    import re

    primary, report = f.history()
    banned, seen = source.old_pages(primary, report)
    old = f.get("sources", h.SOURCE)
    for r in f.rows(old, f.TRAIN) + f.rows(old, f.FAMILIES):
        banned[r["key"]].add(r["page"])
        seen.add(r["word"])
    terms = {k: inventory(k, report) for k in h.NAMES}
    pairs = defaultdict(set)
    eligible = {}
    for k in h.NAMES:
        eligible[k] = {(r["page"], r["word"]): r for r in source.examples(k, report)}
    groups = defaultdict(list)
    for i, (key, q) in enumerate(zip(keys, queries, strict=True)):
        groups[key["idx"]].append((key, q))
        k = key["key"]
        assert k == q["book"] and q["id"] == key["id"] == i
        raw = eligible[k][key["page"], key["word"]]
        assert key["page"] not in banned[k] and all(key[a] == v for a, v in raw.items())
        assert key["real"] == key["word"]
        assert key["group"] in h.GROUP and key["face"] in h.FORM
        w = key[key["group"]]
        assert re.fullmatch("[a-z]{5,16}", w) and w not in seen
        assert (w in terms[k]) == (key["group"] == "real")
        if key["group"] == "other_book":
            assert any(w in v for t, v in terms.items() if k != t)
        if key["group"] == "near":
            real = key["real"]
            assert len(w) == len(real)
            if key["variant"] == "transposition":
                assert any(
                    w == real[:j] + real[j + 1] + real[j] + real[j + 2 :]
                    for j in range(len(w) - 1)
                )
            else:
                assert sum(a != b for a, b in zip(real, w, strict=True)) == 1
        assert (
            w == key["text"] if q["task"] == "entry" else "‘" + w + "’" in key["text"]
        )
        pairs[k, key["page"]].add((key["slot"], key["word"], key["code"]))
    all_words = set()
    for rows in groups.values():
        n = 12 if rows[0][0]["key"] == "ayto" else 6
        assert (
            len(rows) == len({(a["face"], a["group"], q["task"]) for a, q in rows}) == n
        )
        words = {a[a["group"]] for a, _ in rows}
        assert len(words) == 3 and not words & all_words
        all_words.update(words)
    for (k, _), cases in pairs.items():
        n = 2 if k == "ayto" else 1
        assert (
            len(cases) == len({z[0] for z in cases}) == len({z[2] for z in cases}) == n
        )
    return len(groups), len(pairs)


def join(db, queries, keys, grades, issues, dims):
    db.execute(
        "CREATE TABLE trial(book TEXT,task TEXT,face TEXT,method TEXT,g TEXT,p INTEGER,w INTEGER,reply INTEGER,ok INTEGER,verbatim INTEGER)"
    )
    for i, (q, k, r, emitted) in enumerate(
        zip(queries, keys, grades, issues, strict=True)
    ):
        assert emitted["q"] == q
        b, task, fm, group, page = (
            q["book"],
            q["task"],
            k["face"],
            k["group"],
            k["page"],
        )
        assert [
            r[a] for a in ("id", "book", "task", "face", "group", "page", "slot")
        ] == [i, b, task, fm, group, page, k["slot"]]
        for name in MODES:
            answer = emitted["answers"][name]
            val = decide(task, group == "real", k, answer, dims[b, page])
            assert val == r["arms"][name] and answer["elapsed"] == r["seconds"][name]
            db.execute(
                "INSERT INTO trial VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    b,
                    task,
                    fm,
                    name,
                    group,
                    page,
                    k["slot"],
                    int(val["returned"]),
                    int(val["success"]),
                    int(val.get("exact", False)),
                ),
            )
    return db.execute("SELECT COUNT(*) FROM trial").fetchone()[0]


def check(db, params, state):
    panel = {}
    for name in MODES:
        values = state["counts"][name]
        args = params + (name,)
        loc = " FROM trial WHERE book=? AND task=? AND face=? AND method=?"
        for group in h.GROUP:
            r = values[group]
            agg = db.execute(
                "SELECT count(*),sum(reply),sum(ok)" + loc + " AND g=?", args + (group,)
            ).fetchone()
            assert agg == (r["n"], r["returned"], r["success"])
            count = sum(
                row[0]
                for row in db.execute(
                    "SELECT min(ok)" + loc + " AND g=? GROUP BY p", args + (group,)
                )
            )
            assert count == r["all_on_page"]
        if params[1] == "date":
            yes = sum(
                row[0]
                for row in db.execute(
                    "SELECT min(verbatim)" + loc + " AND g='real' GROUP BY p", args
                )
            )
            assert yes == values["pairs_exact"]
        vals = [
            v
            for (v,) in db.execute(
                "SELECT avg(ok)" + loc + " GROUP BY p ORDER BY p", args
            )
        ]
        assert len(vals) == state["pages"]
        panel[name] = np.array(vals)
        assert abs(np.mean(vals) - values["balanced"]) < 1e-12
    rng = np.random.Generator(np.random.PCG64(512131))
    sampled = rng.choice(state["pages"], size=(10000, state["pages"]))
    for key, x in state["paired"].items():
        left, right = key.split("-")
        delta = panel[left] - panel[right]
        low, high = np.percentile(np.take(delta, sampled).mean(1), [2.5, 97.5])
        np.testing.assert_allclose(
            [delta.mean(), low, high],
            [x["difference"], x["lower"], x["upper"]],
            atol=1e-14,
            rtol=0,
        )
    u = state["counts"]["unique"]
    real = u["real"]
    status = (
        real["success"] / real["n"] >= 0.7
        and real["success"] / max(real["returned"], 1) >= 0.95
        and max(u[k]["returned"] / u[k]["n"] for k in ("near", "other_book")) <= 0.1
        and state["paired"]["unique-agreement"]["lower"] > 0
    )
    assert status == state["pass_all"]
    return status


def main(pin):
    t, bind = h.open_stage(
        "check",
        h.R / "check.py",
        h.path("result"),
        h.path("seal"),
        h.path("sources"),
        h.path("responses"),
        f.path("check"),
        f.R / "reserve.py",
        f.S / "field_station.py",
    )
    final = h.get("result", pin)
    seal = h.get("seal", final["seal"])
    panel = h.get("sources", seal["sources"])
    results = h.get("responses", seal["responses"])
    assert seal["checked"] and results["sources"] == seal["sources"]
    assert final["replicates"] == 10000 and final["seed"] == 512131
    keys, qs = h.rows(panel, h.KEY), h.rows(panel, h.QUESTIONS)
    words, pages = inspect_queries(keys, qs)
    _, directory, state = field_station.records(h.CHECK)
    dims = {}
    for k, book in directory["books"].items():
        field = k + ".eqfields"
        volume = field_station.d.Directory.load(
            field_station.PRIVATE / field, directory["files"][field], book["pdf"], state
        )
        for i, p in enumerate(volume.details, 1):
            dims[k, i] = p["size"]
    with sqlite3.connect(":memory:") as db:
        count = join(
            db, qs, keys, h.rows(final, "credit.gz"), h.rows(results, h.ANSWERS), dims
        )
        decisions = {}
        contrasts = 0
        for k, tasks in final["panels"].items():
            decisions[k] = {}
            for task, cases in tasks.items():
                passed = []
                for name in h.FORM:
                    if not cases[name]["pages"]:
                        passed.append(False)
                        continue
                    passed.append(check(db, (k, task, name), cases[name]))
                    contrasts += 3
                decisions[k][task] = (
                    all(passed)
                    and panel["books"][k]["pages"]
                    >= dict(ayto=48, **{"jin-root": 20, "jin-affix": 12})[k]
                )
    assert count == len(qs) * 3 and decisions == final["decision"]
    h.publish(
        "check",
        t,
        bind,
        result=pin,
        sources=seal["sources"],
        seal=final["seal"],
        real_terms=words,
        pages=pages,
        questions=len(qs),
        decisions=count,
        intervals=contrasts,
        checked=True,
        decision=decisions,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
