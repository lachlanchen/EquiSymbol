"""Recount the complete quotation decision from source coordinates and released answer streams."""

from collections import defaultdict
from math import isclose
import sys
import numpy as np

from research.answer_runs import study as base, grade as a, emit as o
from research.reading_order import reserve
from research.open_reading import check
from research.letter_parts import study as more, check as print_check
from . import study as s, grade, reopen
from .study import c


def corpus(old):
    entry = base.xq.read("reservation", base.IDENTITY["xquad"])
    x = {
        r["group"]: r["en"]["answers"] for r in base.xq.rows(entry, reserve.REFERENCES)
    }
    gold = (*a.earlier.goal(), x)
    for row in base.rows(old, o.BOOK):
        v = row["case"]
        allow, g = a.gold_of(v, gold)
        yield (
            row["index"],
            a.panel_id(v),
            v["id"] if v["part"] == "museum" else v["group"],
            allow,
            g,
            v["lang"],
            None,
        )


def additional(letters):
    result = more.read("result", letters)
    end = more.read("reopen", result["reopen"])
    pop = more.read("population", end["population"])
    camera = more.read("capture", end["capture"])
    spread = more.read("print", camera["print"])
    data = {r["rank"]: r for r in more.rows(pop, "requests.gz")}
    tags = {r["rank"]: r["gold"] for r in more.rows(pop, "keys.gz")}
    strip = {
        (r["rank"], r["face"]): r["trail"]
        for r in more.rows(camera, "strips.gz")
        if r["kind"] == "p" and r["mode"] == "parts"
    }
    pos = {
        (r["rank"], r["face"]): r["centres"]["p"]
        for r in more.rows(spread, "locations.gz")
    }
    item = more.read("replies", end["answers"])
    i = 0
    for r in more.rows(item, "decisions.gz"):
        if r["mode"] != "parts":
            continue
        idx = r["rank"]
        z = (idx, r["face"])
        trail = strip[z]
        yield (
            i,
            r["lang"],
            idx,
            True,
            tags[idx],
            r["lang"],
            (data[idx]["p"], pos[z], trail["cuts"] if trail else None),
        )
        i += 1
    assert i == 768


def comparisons(record, positive, gold, lang, geometry):
    text = record["text"]
    complete = record["stop"] == "eos"
    answer = int(bool(complete and record["packet"]))
    reject = int(bool(complete and not record["packet"]))
    loc = None
    if geometry is not None:
        plain = print_check.squash(text)
        score = max(print_check.wordscore(g, plain) for g in gold)
        exact = int(plain in gold and answer)
        loc = 0
        if exact:
            a, b = record["interval"]
            page, centres, rectangles = geometry
            loc = print_check.measure(page, plain, rectangles[a:b], centres)
    else:
        exact, score = (
            check.score(text, gold, "en" if lang == "en" else "zh")
            if positive and answer
            else (0, 0.0)
        )
    summary = dict(
        exact=int(exact),
        ok=int(exact if positive else reject),
        show=answer,
        decline=reject,
        wrong=answer * int(not positive),
        limit=int(record["stop"] == "limit"),
        failure=int(record["stop"] is None),
        raw=int(bool(positive and answer and text in gold)),
        f1=float(score),
        glyphs=len(text),
        unread=text.count("\ufffc"),
        local=record["local"],
        quoted=int(record["local"] > 0),
    )
    if loc is not None:
        summary["located"] = loc
    summary.update(
        copied=summary["exact"] * summary["quoted"],
        exact_raw_copy=summary["raw"] * summary["quoted"],
    )
    return summary


def independent(rows, out):
    groups = list(dict.fromkeys(v["group"] for v in rows))
    keep = {g: i for i, g in enumerate(groups)}
    assert out["groups"] == len(groups) and out["rows"] == len(rows)
    n = len(groups)
    at = np.random.default_rng(s.SEED).integers(0, n, (10000, n))
    weight = np.zeros((10001, n), dtype=np.int64)
    weight[0] = 1
    for i, draw in enumerate(at):
        weight[i + 1] = np.bincount(draw, minlength=n)
    addresses = [keep[v["group"]] for v in rows]
    totals = weight @ np.bincount(addresses, minlength=n)
    worst = 0.0
    checked = 0
    for name in out["answers"]:
        for what, where in (
            ("answers", rows),
            ("only_affected", [v for v in rows if v["anonymous"]]),
        ):
            d = out[what][name]
            assert d["n"] == len(where)
            if not where:
                continue
            for k in where[0]["answers"][name]:
                assert isclose(
                    sum(v["answers"][name][k] for v in where), d[k], abs_tol=1e-9
                )
            buckets = defaultdict(list)
            for r in where:
                buckets[r["pair"]].append(r)
            pp = [
                l0
                for l0 in buckets.values()
                if len(l0) == 2 and all(x["positive"] for x in l0)
            ]
            assert d["pairs"] == len(pp)
            assert (
                sum(min(x["answers"][name]["exact"] for x in y) for y in pp)
                == d["both"]
            )
    for peer, comparisons in out["against"].items():
        for k, saved in comparisons.items():
            vec = np.asarray(
                [v["answers"]["shared"][k] - v["answers"][peer][k] for v in rows]
            )
            assert (
                int((vec > 0).sum()) == saved["gain"]
                and int((vec < 0).sum()) == saved["loss"]
            )
            v = weight @ np.bincount(addresses, weights=vec, minlength=n) / totals
            stats = [v[0], *np.percentile(v[1:], [2.5, 97.5])]
            diff = float(
                np.max(
                    np.abs(
                        np.subtract(stats, [saved[k] for k in ("delta", "low", "high")])
                    )
                )
            )
            worst = max(worst, diff)
            checked += 1
    assert worst < 1e-12
    return checked, worst


def main(pin):
    t, b = s.begin(
        "check",
        s.R / "grade.py",
        s.R / "check.py",
        more.R / "check.py",
        base.R / "grade.py",
        "research/open_reading/check.py",
        c.check(s.path("result"), pin),
    )
    doc = s.read("result", pin)
    verified = s.read("reopen", doc["reopen"])
    old = base.read("outputs", verified["earlier"])

    def sources():
        yield from corpus(old)
        yield from additional(doc["letters"])

    records = defaultdict(list)
    n = 0
    for source, x, v in zip(
        sources(), s.rows(verified, reopen.DATA), s.rows(doc, grade.DATA), strict=True
    ):
        j, name, g, yes, gold, lang, geometry = source
        assert (j, name, g, yes) == (v["index"], v["name"], v["group"], v["positive"])
        assert x["index"] == j and x["active"] == v["anonymous"]
        for k, answer in x["arms"].items():
            recount = comparisons(answer, yes, gold, lang, geometry)
            saved = v["answers"][k]
            assert set(saved) == set(recount)
            assert all(
                isclose(saved[a], b0, abs_tol=1e-11) for a, b0 in recount.items()
            )
            n += 1
        records[name].append(v)
    assert n == 5 * 2678 and set(records) == set(doc["panels"])
    checks = [independent(v, doc["panels"][k]) for k, v in records.items()]
    intervals = sum(k[0] for k in checks)
    gap = max(k[1] for k in checks)
    a0 = doc["panels"]["traditional"]["against"]
    primary = a0["barrier"]["exact"]["low"] > 0 and a0["frozen"]["exact"]["low"] > 0
    allowed = a0["free"]["exact"]["low"] > -0.03
    other = {}
    for lang in ("vi", "de", "es"):
        table = doc["panels"][lang]["answers"]
        other[lang] = all(
            table["shared"][k] > table["barrier"][k]
            and table["shared"][k] >= max(table["frozen"][k], table["free"][k]) - 7
            for k in ("exact", "located")
        )
    proposed = dict(
        learned=primary,
        noninferior=allowed,
        transfer=other,
        all_pass=primary and allowed and all(other.values()),
    )
    assert proposed == doc["decision"]
    print(n, intervals, gap, proposed, flush=True)
    s.finish(
        "check",
        t,
        b,
        result=pin,
        answers=n,
        intervals=intervals,
        worst=gap,
        confirmed=proposed,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
