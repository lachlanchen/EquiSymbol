"""Second page/stop/score calculation with source IDs and a histogram bootstrap."""

from collections import defaultdict
import re
import sys
from unicodedata import normalize

import numpy as np
from research.visual_dialogue import common as c
from . import study as s, grade, draw, pairs, train


def clean(text):
    return re.sub(r"\s+", "", text or "")


def original(held, training, authenticated):
    seen = set()
    original = {}
    docs = c.read(pairs.ORIGINAL / "cmrc2018_train.json", pairs.FILES["train"])["data"]
    for doc in docs:
        article = c.digest("twins-1200793/" + c.normalize(doc["title"]))
        for p in doc["paragraphs"]:
            for q in p["qas"]:
                original.setdefault(q["id"], []).append((article, p["context"], q))

    def scan(row, x, y):
        assert x["source"] == y["source"]
        key = x["source"]
        assert key not in seen
        seen.add(key)
        assert any(
            title == row["article"]
            and p == row["passage"]
            and q["question"] == x["question"]
            and (y["offset"], y["answer"])
            in [(a["answer_start"], a["text"]) for a in q["answers"]]
            for title, p, q in original[key]
        )

    for row in training:
        for q in row["examples"]:
            scan(row, q, q)
    trainset = {r["article"] for r in training}
    titles = []
    for (row, words), meta in zip(held, authenticated, strict=True):
        titles.append(row["article"])
        assert meta["id"] == row["id"]
        for q, word, a in zip(row["examples"], words, meta["answers"], strict=True):
            assert word == a["answer"]
            scan(row, q, a)
    assert titles == sorted(set(titles)) and trainset.isdisjoint(titles)
    return len(seen)


def audit_cost(closure):
    f = s.read("fit", closure["fit"])
    d = s.read("data", f["data"])
    p = s.read("pairs", d["pairs"])
    trainrows = list(c.consume(pairs.FITTING, p["files"][pairs.FITTING.name]))
    assert p["fitting"] == len(trainrows)
    q = f["totals"]
    assert q["images"] == 8 * len(trainrows) and q["labels"] == 2 * d["info"]["labels"]
    rows = list(c.consume(s.BODY / train.MOVES, f["curve"]))
    assert rows[0]["first_exact"] and len(rows) == f["steps"] == 2 * (
        (len(trainrows) + 3) // 4
    )
    for arm in s.FITS:
        c.check(train.e.file(arm), f["updates"][arm]["sha"])
        for step in (32,):
            assert rows[step - 1]["after_warmup"][arm]["changed"]
    assert sum(r["questions"] for r in rows) == q["questions"]
    assert sum(r["labels"] for r in rows) == q["labels"]
    assert sum(r["tokens"] for r in rows) == q["tokens"]

    def cost(d):
        return dict(
            wall=d["cost"]["wall_s"],
            peak=d["gpu"]["allocated_peak"],
            board_joules=d["gpu"].get("whole_board_j"),
        )

    work = {"fit": cost(f)}
    for arm in s.ARMS:
        release = s.read("write-" + arm, closure["arms"][arm])
        work[arm] = cost(release)
        work[arm]["total"] = sum(x["model_s"] for x in release["results"].values())
        work[arm]["reused"] = sum(len(x["reused"]) for x in release["results"].values())
    return trainrows, work


def interval(hits, rival):
    n = len(hits)
    dif = np.subtract(hits, rival, dtype=np.int64)
    idx = np.random.default_rng(1200792).choice(n, size=(10000, n))
    count = np.bincount(dif[idx].sum(1) + n, minlength=2 * n + 1)
    cumul = np.cumsum(count)

    def one(p):
        j = p * 9999
        a = int(j)
        start = np.searchsorted(cumul, a, side="right") - n
        end = np.searchsorted(cumul, a + 1, side="right") - n
        return (start + (j - a) * (end - start)) / n

    return dict(
        lower=float(one(0.0125)),
        upper=float(one(0.9875)),
        gain=int((dif > 0).sum()),
        loss=int((dif < 0).sum()),
        delta=float(dif.sum() / n),
    )


def count(report, native, answers, held, pool, labels):
    checks = defaultdict(int)
    n = len(held)
    news = {int(r[0]): (r[2], r[4]) for r in labels if len(r) == 5}
    assert len(news) == 32
    primary = {a: np.zeros((n, 2, 2), bool) for a in s.ARMS}
    news_views = defaultdict(dict)
    pilot_views = defaultdict(dict)
    raw = defaultdict(dict)
    for a, t in zip(native, answers, strict=True):
        panel = t["panel"]
        arm = t["arm"]
        assert a["panel"] == panel and a["arm"] == arm
        st = a["stop"] in c.STOP
        assert t["stopped"] == st and (st or a["steps"] == 128)
        assert 1 <= a["steps"] <= 128
        legible = a["clear"]
        assert not legible or len(a["answer"]) == a["size"]
        ok = st and legible and a["size"] <= 128
        assert ok == t["eligible"]
        if panel == "reserved":
            i, j = divmod(a["row"], 4)
            q, z = divmod(j, 2)
            assert a["case"] == held[i][0]["id"] and a["layout"] == draw.LAYOUTS[z]
            assert a["question"] == q and a["packet"] == t["packet"]
            good = ok and clean(a["answer"]) == clean(held[i][1][q])
            primary[arm][i, q, z] = good
        elif panel == "pilot":
            f, ident = a["case"].split("__")
            key = ident[:7]
            view = ident[8:]
            good = ok and clean(a["answer"]) == clean(pool[key]["answer"])
            pilot_views[arm, f, view][key] = good
        else:
            assert panel == "news"
            u, q, v = a["case"].split("-", 2)
            key = normalize(
                "NFC", news[int(u)][int(q) ^ int(v.endswith("swap"))]
            ).strip(" ")
            good = ok and normalize("NFC", a["answer"]).strip(" ") == key
            news_views[arm, v][u, int(q)] = good
        assert good == t["complete" if panel == "pilot" else "exact"]
        checks[panel] += 1
        raw[arm, panel][a["row"]] = a
    flags = {}
    for a, score in report["scores"].items():
        grid = primary[a]
        flags[a] = grid.all((1, 2))
        res = score["reserved"]
        assert (
            int(flags[a].sum()) == res["four"]
            and int(grid.all(2).sum()) == res["matched_questions"]
        )
        assert list(np.bincount(grid.sum((1, 2)), minlength=5)) == res["histogram"]
        for j, face in enumerate(draw.LAYOUTS):
            d = res["views"][face]
            g = grid[:, :, j]
            assert (
                g.sum() == d["exact"]
                and g.all(1).sum() == d["pair"]
                and list(g.sum(0)) == d["by_question"]
            )
            for v in ("normal", "question_blank", "passage_blank"):
                r = score["pilot"]["groups"][face + "/" + v]
                pick = pilot_views[a, face, v]
                assert len(pick) == 32 and sum(pick.values()) == r["complete"]
                assert (
                    sum(pick["qa_" + k] for k in grade.pilot.PRIOR[face])
                    == r["previous"]
                )
                assert (
                    sum(
                        pick[f"qa_{k:02d}_a"] and pick[f"qa_{k:02d}_b"]
                        for k in range(1, 17)
                    )
                    == r["paired"]
                )
        for v, counts in score["news"]["views"].items():
            r = news_views[a, v]
            assert len(r) == 64 and sum(r.values()) == counts["exact"]
            assert (
                sum(all(r[str(u), q] for q in (0, 1)) for u in news) == counts["pairs"]
            )
        for label, views in (
            ("typed", ("type", "type_swap")),
            ("printed", ("intact", "swap")),
        ):
            assert (
                sum(
                    all(news_views[a, v][str(u), q] for v in views for q in (0, 1))
                    for u in news
                )
                == score["news"][label]["four"]
            )
        assert score["news_floor"] == (
            score["news"]["printed"]["four"] >= 16
            and all(
                sum(news_views[a, k].values()) <= 8
                for k in ("no_article", "no_question")
            )
        )
    for name, effect in report["effects"].items():
        a, b = name.split("-")
        fresh = interval(flags[a], flags[b])
        for key, value in fresh.items():
            assert abs(effect[key] - value) < 1e-13
        safe = int(primary[a][:, :, 1].sum()) >= int(primary[b][:, :, 1].sum())
        passed = fresh["lower"] > 0 and (b != "plane" or safe)
        assert (
            effect["passed"] == passed
            and effect["proportional_retained"] == safe
            and effect["reliable"] == (passed and report["scores"][a]["news_floor"])
        )
        for panel in checks:
            changes = report["changed"][name + "/" + panel]
            x, y = raw[a, panel], raw[b, panel]
            assert x.keys() == y.keys() and len(x) == changes["n"]
            for k in changes.keys() - {"n"}:
                assert sum(x[i][k] != y[i][k] for i in x) == changes[k]
    return dict(checks)


def main(pin):
    start = s.begin("recount")
    report = s.read("result", pin)
    closure, native, held, pool, reports, labels = grade.inputs(report["sealed"], True)
    training, cost = audit_cost(closure)
    source_pin = s.read("data", closure["data"])["pairs"]
    stored = s.read("pairs", source_pin)["files"][pairs.ANSWERS.name]
    source = original(held, training, c.consume(pairs.ANSWERS, stored))
    rows = list(c.consume(grade.LEDGER, report["private"]))
    assert len(rows) == report["answers"] == closure["responses"]
    groups = count(report, native, rows, held, pool, labels)
    b = report["bindings"] | s.bind(s.path("result"), s.R / "recount.py")
    s.publish(
        "recount",
        start,
        b,
        result=pin,
        passed=True,
        source_questions=source,
        groups=groups,
        pages=len(held),
        answers=len(rows),
        costs=cost,
        intervals=len(report["effects"]),
        checks="All paths and heads replayed using the shared ink decoder. Publisher addresses, final text, page and switch scores recomputed independently.",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
