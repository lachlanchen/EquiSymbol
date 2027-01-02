"""Second count from the original grades, references and archived action packets."""

from collections import defaultdict, Counter
from math import isclose
from zipfile import ZipFile
import sys
import numpy as np
from equisymbol.paired_stream import PairedStrip
from equisymbol.ink_translation.addresses import pixels
from research.open_reading import check
from research.coherent_reading import grade as old
from . import study as s, camera, course, grade, emit
from .study import c


def reconsider(mode, a, positive, gold, lang):
    if not a:
        return (0, 0, 0.0, 0)
    declined = len(a["decisions"]) == 1 and a["decisions"][0]["action"] == 0
    answer = bool(a["packet"] and a["decisions"][-1]["action"] == 0)
    if positive and answer:
        exact, f = check.score(a["text"], gold, lang)
    else:
        exact, f = 0, 0.0
    return int(answer), int(declined), f, int(exact if positive else declined)


def answers():
    doc = s.xq.read("reservation", s.IDENTITY["xquad"])
    xq = {
        row["group"]: row["en"]["answers"]
        for row in s.xq.rows(doc, "references.jsonl.gz")
    }
    printed, queries, museum = old.goal()

    def find(row):
        k = row["part"]
        if k == "support":
            query = queries[row["uid"]]
            return query["yes"], query["gold"]
        if k == "xquad":
            return True, xq[row["group"]][row["side"]]
        if k == "museum":
            return True, museum[row["id"], row["side"]]["answers"]
        return True, printed[row["pid"], row["side"]]

    return find


def verify_estimates(result, rows):
    supports = list(dict.fromkeys(z[0] for z in rows))
    y = np.asarray([r[2] for r in rows])
    tags = list(result["outcomes"])
    i = tags.index(grade.PICK)
    table = np.array([[row[3][k][3] for k in tags] for row in rows])
    true_scores = []
    all_values = []
    rng = np.random.default_rng(s.SEED)
    w = rng.multinomial(len(supports), [1 / len(supports)] * len(supports), size=10000)
    idx = np.array([supports.index(r[0]) for r in rows], dtype=np.int64)
    for f in (True, False):
        ix = y == f
        if np.any(ix):
            m = w[:, idx[ix]]
            all_values.append(m @ table[ix] / m.sum(1, keepdims=True))
            true_scores.append(table[ix].mean(0))
    pts = np.mean(all_values, axis=0)
    obs = np.mean(true_scores, axis=0)
    err = 0
    for j, k in enumerate(tags):
        hold = result["outcomes"][k]
        assert isclose(obs[j], hold["balanced"], abs_tol=1e-13)
        a = [x[3][k] for x in rows]
        hits = table[y, j].sum()
        assert hits == hold["exact"] and table[~y, j].sum() == hold["refused"]
        assert hold["shown"] == sum(x[0] for x in a)
        assert isclose(
            sum(t[2] for t in a) / sum(y), hold["positive_f1"], abs_tol=1e-12
        )
        if hold["both"] is not None:
            failures = {rows[t][1] for t, u in enumerate(table[:, j]) if not u}
            assert hold["both"] == len(rows) // 2 - len(failures)
        col = pts[:, i] if k == grade.PICK else pts[:, i] - pts[:, j]
        interval = result["confidence"] if k == grade.PICK else result["contrasts"][k]
        mean = obs[i] if k == grade.PICK else obs[i] - obs[j]
        low, high = np.percentile(col, [2.5, 97.5])
        err = max(
            err,
            abs(mean - interval["mean"]),
            abs(low - interval["low"]),
            abs(high - interval["high"]),
        )
    assert err < 1e-12
    return dict(
        rows=len(rows),
        groups=len(supports),
        replayed=int(table.size),
        intervals=len(tags),
        error=float(err),
    )


def main(pin):
    t, b = s.begin(
        "audit", *grade.CODES, s.R / "audit.py", c.check(s.path("score"), pin)
    )
    score = s.read("score", pin)
    result = s.read("outputs", score["outputs"])
    plates = s.read("camera", score["camera"])
    prev = s.camera.read("score", s.IDENTITY["control_score"])
    prior = {x["index"]: x for x in s.camera.rows(prev, "grades.jsonl.gz")}
    find = answers()
    tap = course.tapes()
    tally = defaultdict(list)
    observations = defaultdict(Counter)
    writes = 0
    with ZipFile(s.file(result, emit.FILES)) as store, ZipFile(
        s.file(plates, camera.INK)
    ) as art:
        for doc, line in zip(
            s.rows(result, emit.BOOK), s.rows(score, grade.DETAIL), strict=True
        ):
            key = line["panel"]
            id_ = doc["index"]
            assert id_ == line["index"]
            q = doc["case"]
            yes, expected = find(q)
            assert line["positive"] == yes
            lang = "en" if q["lang"] == "en" else "zh"
            g = {}
            if id_ in prior:
                a = prior[id_]
                assert a["yes"] == yes and a["case"] == q
                for k, publish in (("forced", a["available"]), ("accepted", a["show"])):
                    stop = int(a["available"] and not publish)
                    ok = int(a["exact"] and publish) if yes else stop
                    g[k] = int(publish), stop, a["f1"] if publish else 0.0, ok
            else:
                assert q["part"] == "xquad"
            for k in emit.CONDITIONS:
                a = doc["arms"].get(k)
                if a and a["packet"]:
                    blob = store.read(a["packet"] + ".eqr")
                    assert (
                        c.digest(blob) == a["packet"]
                        and tap.ink.display(blob) == a["text"]
                    )
                    writes += 1
                g[k] = reconsider(k, a, yes, expected, lang)
            for k, (show, stop, f, ok) in g.items():
                h = line["stats"][k]
                assert (show, stop, ok) == (
                    h["show"],
                    h["decline"],
                    h["ok"],
                ) and isclose(f, h["f1"], abs_tol=1e-12)
            group = q.get("group", q.get("id"))
            pair = q.get("pair", q.get("id", q.get("pid", group)))
            assert group == line["group"] and pair == line["pair"]
            tally[key].append((group, pair, yes, g))
            count = observations[key]
            count["all"] += 1
            if yes:
                count["positive"] += 1
                if doc["page"]:
                    pic = PairedStrip.loads(art.read(doc["page"] + ".eqr"))
                    symbols = tap.ink.inverse
                    body = "".join(
                        tap.ink.names[symbols[pixels(z)]]
                        if pixels(z) in symbols
                        else "\ufffc"
                        for z in pic.reading.cells
                    )
                    present = any(a and a in body for a in expected)
                    count["literal_present"] += int(present)
                    count["literal_present_exact"] += int(
                        present and g["trained_page"][3]
                    )
                count["trained_free_declined"] += g["trained_free"][1]
                count["extra_declines"] += g["trained_page"][1] - g["trained_free"][1]
            for k in ("trained_free", "frozen_page", "accepted", "forced"):
                if k in g:
                    delta = g["trained_page"][3] - g[k][3]
                    label = "positive_" if yes else "negative_"
                    count[
                        label
                        + k
                        + ("_won" if delta > 0 else "_lost" if delta < 0 else "_same")
                    ] += 1
    assert set(tally) == set(score["panels"]) and sum(map(len, tally.values())) == 1910
    tests = {k: verify_estimates(score["panels"][k], v) for k, v in tally.items()}
    print(
        "recount",
        writes,
        sum(v["replayed"] for v in tests.values()),
        max(v["error"] for v in tests.values()),
        flush=True,
    )
    s.finish(
        "audit",
        t,
        b,
        score=pin,
        outputs=score["outputs"],
        verification=score["verification"],
        reopened=writes,
        transitions={k: dict(z) for k, z in observations.items()},
        checks=tests,
        decision=score["decision"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
