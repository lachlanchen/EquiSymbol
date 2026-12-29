"""Recount stable ranks by comparison, score whole outputs and redo every contrast."""

from statistics import mean
import sys
import numpy as np

from research.reading_shelf import recount as earlier
from . import study as p, questions, roster, score, write, rank
from .study import b, ed


def verify_case(row, matrix, width, lo):
    firsts = {}
    for v, key in zip(matrix, p.METHODS, strict=True):
        info = row["methods"][key]
        x = v[:width]
        pos = row["target"] - lo
        assert len(x) == width and 0 <= pos < width
        top = int(np.argmax(x))
        place = int(
            1 + np.count_nonzero(x > x[pos]) + np.count_nonzero(x[:pos] == x[pos])
        )
        tie = bool(np.count_nonzero(x == x[top]) > 1)
        assert info == dict(
            first=lo + top,
            rank=place,
            tied=tie,
            supported=bool(np.isfinite(x[pos])),
            unique=bool(not tie and np.isfinite(x[top])),
        )
        firsts[key] = lo + top
    return firsts


def verify_answer(reply, actual, truth):
    assert reply["i"] == actual["i"] - 456 == truth["i"]
    for key, d in actual["reading"].items():
        logical = reply["addresses"]["any" if actual["scope"] == "global" else key]
        observed = reply["physical"][logical["identity"]]["item"]["record"]
        assert (
            observed["question"] == reply["ink"]
            and observed["view"] == logical["identity"]
        )
        reply_text = observed["answer"]
        norm = earlier.clean(reply_text["text"] or "")
        hit = bool(
            norm
            and reply_text["stop"] in ("stop", "close")
            and reply_text["valid"]
            and norm in list(map(earlier.clean, truth["answers"]))
        )
        if key != "other" and key != "specified":
            assert logical["offset"] == actual["methods"][key]["first"]
        assert d["answer"] == hit and logical["offset"] == d["address"]
        assert d["joint"] == bool(hit and d["address"] == actual["target"])
        assert d["valid"] == reply_text["valid"] and d["stop"] == reply_text["stop"]


def group(summary, data, intervals=True):
    assert len(data) == summary["n"]
    for k in p.METHODS:
        ranks = [r["methods"][k] for r in data]
        m = summary["methods"][k]
        assert all(
            m["top" + str(n)] == sum(r["rank"] <= n for r in ranks) for n in (1, 5, 10)
        )
        assert abs(m["mrr"] - mean(1 / r["rank"] for r in ranks)) < 1e-14
        assert all(
            m[a] == sum(r[b] for r in ranks)
            for a, b in [
                ("ties", "tied"),
                ("supported", "supported"),
                ("unique", "unique"),
            ]
        )
        assert m["firsts"] == len({r["first"] for r in ranks})
    for k, v in summary["reading"].items():
        x = [r["reading"][k] for r in data]
        assert v["n"] == len(x) and v["wrong_page_correct"] == sum(
            r["answer"] and not r["joint"] for r in x
        )
        assert all(sum(r[a] for r in x) == v[a] for a in ("valid", "answer", "joint"))
        assert v["stopped"] == sum(r["stop"] in ("stop", "close") for r in x)
    if not intervals:
        return 0
    for k, v in summary.get("by_book", {}).items():
        group(v, [r for r in data if r["book"] == k], False)
    for k, v in summary.get("by_language", {}).items():
        group(v, [r for r in data if (r["book"] in ed.ENGLISH) == (k == "en")], False)
    tested = 0
    rng = np.random.default_rng(512103)
    books = list(dict.fromkeys(r["book"] for r in data))
    counts = [sum(r["book"] == k for r in data) for k in books]
    assert [k for k, n in zip(books, counts, strict=True) for _ in range(n)] == [
        r["book"] for r in data
    ]
    samples = []
    offset = 0
    for n in counts:
        samples.append(rng.integers(0, n, (10000, n)) + offset)
        offset += n
    ix = np.concatenate(samples, axis=1)
    for event in ("rank", "answer", "joint"):

        def y(key):
            if event == "rank":
                return np.array([r["methods"][key]["rank"] == 1 for r in data], int)
            return np.array([r["reading"][key][event] for r in data], int)

        for pair, rep in summary.get(event, {}).items():
            a, b0 = pair.split("-")
            d = y(a) - y(b0)
            ordered = np.sort(d[ix].sum(1)) / len(d)
            ends = np.interp([0.025, 0.975], np.linspace(0, 1, 10000), ordered)
            assert (
                np.max(np.abs(ends - rep["lo_hi"])) < 1e-12 and rep["delta"] == d.mean()
            )
            assert rep["gains"] == int((d == 1).sum()) and rep["losses"] == int(
                (d == -1).sum()
            )
            tested += 1
    return tested


def main(pin):
    t, bind = p.begin(
        "check",
        p.R / "check.py",
        p.R / "questions.py",
        p.R / "score.py",
        p.R / "rank.py",
        p.R / "roster.py",
        p.R / "write.py",
        p.path("result"),
        p.path("rank"),
        p.path("questions"),
        p.path("roster"),
        p.path("write"),
        p.path("parity"),
        b.path("seal"),
        "research/reading_shelf/recount.py",
    )
    report = p.read("result", pin)
    current = p.read("write", report["write"])
    frozen = p.read("rank", current["rank"])
    tasks = p.read("questions", frozen["questions"])
    fresh = p.rows(tasks, questions.KEY)
    headers = p.rows(p.read("roster", tasks["roster"]), roster.HEAD)
    source = p.rows(report, score.FILE)
    calls = p.rows(current, write.LEDGER)
    assert len(source) == 2144
    photos = b.read("seal", frozen["web"])
    _, units = b.collection(photos["roster"])
    from research.reading_library import questions as prev

    prior = b.read("questions", p.QUESTIONS)
    edition = b.read("editions", p.VOLUMES)
    locations = (
        list(b.rows(prior, prev.KEY))
        + list(b.rows(edition, ed.HEADINGS))
        + fresh
        + headers
    )
    matrices = p.arrays(frozen, rank.DATA)
    intervals = outputs = 0
    for k in ("within", "global", "web"):
        rows = [r for r in source if r["scope"] == k]
        m = matrices[k]
        for i, (r, x) in enumerate(zip(rows, m, strict=True)):
            assert r["i"] == i
            if k == "web":
                assert r["target"] == units[i]["page"]
                verify_case(r, x, 512, 0)
                continue
            loc = locations[i]
            lo, hi = frozen["starts"][loc["edition"]]
            assert r["book"] == loc["edition"] and r["target"] == lo + loc["page"] - 1
            if k == "within":
                verify_case(r, x, hi - lo, lo)
            else:
                verify_case(r, x, 5657, 0)
            if 456 <= i < 528:
                verify_answer(calls[i - 456], r, fresh[i - 456])
                outputs += len(r["reading"])
        if k == "web":
            intervals += group(report["summary"][k], rows)
        else:
            for label, start, end in [
                ("old_questions", 0, 72),
                ("old_headers", 72, 456),
                ("questions", 456, 528),
                ("headers", 528, 816),
            ]:
                intervals += group(report["summary"][k][label], rows[start:end])
    assert outputs == 720 == current["logical"]
    info = report["summary"]["within"]
    decision = report["decision"]
    e = all(
        info["headers"]["rank"][k]["lo_hi"][0] > 0
        for k in ("chain-full", "chain-bigram")
    )
    q = all(
        info["questions"]["joint"][k]["lo_hi"][0] > 0
        for k in ("chain-full", "chain-bigram")
    )
    en = info["headers"]["by_book"]
    qa = info["questions"]["by_language"]
    assert (
        decision["entry"] == e
        and decision["reading"] == q
        and decision["general"] == (e and q)
    )
    assert decision["recommend_headings"] == (
        e and min(r["methods"]["chain"]["top1"] for r in en.values()) > 48
    )
    assert decision["recommend_reading"] == (
        q
        and qa["en"]["reading"]["chain"]["joint"] > 16
        and qa["zh"]["reading"]["chain"]["joint"] > 20
    )
    assert decision["photograph_retention"] == (
        report["summary"]["web"]["rank"]["chain-full"]["lo_hi"][0] > -0.01
    )
    p.publish(
        "check",
        t,
        bind,
        result=pin,
        logical=outputs,
        rank_records=len(source) * len(p.METHODS),
        intervals=intervals,
        decision=decision,
        parity=current["parity"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
