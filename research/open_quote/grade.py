"""Apply the existing answer conventions to complete, reopened drawings."""

from collections import Counter, defaultdict
import sys
import numpy as np

from research.answer_runs import study as first, audit, grade as prior, emit as base
from research.full_script import study as named, grade as wider
from research.letter_parts import study as latin, grade as writing
from . import study as s, reopen, emit
from .study import c

MAIN = "traditional"
DATA = "comparison.gz"
SET = reopen.SET
PICK = "shared"
OTHER = [k for k in SET if k != PICK]
DRAWS = 10000


def features(arm, gold, positive, score):
    value = arm["text"]
    say = arm["status"] == "answer"
    same = say and positive and value in gold
    own = arm["local"]
    return dict(
        show=int(say),
        decline=int(arm["status"] == "declined"),
        failure=int(arm["error"] is not None),
        limit=int(arm["stop"] == "limit"),
        ok=score["ok"],
        exact=score["exact"],
        raw=int(same),
        f1=score["f1"],
        wrong=int(say and not positive),
        glyphs=arm["glyphs"],
        local=own,
        unread=arm["unread"],
        quoted=int(own > 0),
        copied=int(own > 0 and score["exact"]),
        exact_raw_copy=int(own > 0 and same),
    )


def former(rows, opened, pin):
    score = named.read("score", pin)
    assert score["responses"] == opened["named"]
    standard = first.read("outputs", opened["earlier"])
    lookup = audit.answers()
    for j, (r, v, p) in enumerate(
        zip(
            rows,
            first.rows(standard, base.BOOK),
            named.rows(score, wider.DETAIL),
            strict=True,
        )
    ):
        assert j == r["index"] == v["index"] == p["index"]
        obj = v["case"]
        yes, gold = lookup(obj)
        assert yes == p["positive"] and prior.panel_id(obj) == p["panel"]
        item = {}
        for mode in SET:
            response = r["arms"][mode]
            result = prior.grade_line(
                None if response["error"] else response,
                gold,
                yes,
                p["lang"],
                "trained_page",
            )
            if mode in ("barrier", "named"):
                assert (
                    result
                    == p["stats"]["trained_page" if mode == "named" else "previous"]
                )
            item[mode] = features(response, gold, yes, result)
        yield dict(
            group=p["group"],
            pair=p["pair"],
            positive=yes,
            name=p["panel"],
            index=j,
            anonymous=r["active"],
            answers=item,
        )


def printed(rows, opened, pin):
    result = latin.read("result", pin)
    _, options, camera, pages, pop = writing.opened(result["reopen"])
    assert (
        result["rows"] == options["total"]
        and opened["letters"] == latin.read("reopen", result["reopen"])["answers"]
    )
    text = {v["rank"]: v for v in latin.rows(pop, writing.pp.r.PAGES)}
    gold = {v["rank"]: v["gold"] for v in latin.rows(pop, writing.pp.r.REFS)}
    trace = {
        (v["rank"], v["face"]): v
        for v in latin.rows(camera, writing.capture.TRACES)
        if v["mode"] == "parts" and v["kind"] == "p"
    }
    points = {
        (v["rank"], v["face"]): v["centres"]["p"]
        for v in latin.rows(pages, writing.pp.CENTRES)
    }
    keys = (v for v in latin.rows(result, writing.DATA) if v["mode"] == "parts")
    for j, (r, v) in enumerate(zip(rows, keys, strict=True)):
        assert j == r["index"]
        rank, face = v["rank"], v["face"]
        q = text[rank]
        assert v["lang"] == q["lang"] and q["title"] == v["title"]
        page = trace[rank, face]
        cuts = page["trail"]["cuts"] if page["trail"] else None
        item = {}
        for mode in SET:
            a = r["arms"][mode]
            record = dict(
                mode="parts", reply=a if not a["error"] else None, missing=a["error"]
            )
            qa, _ = writing.language(
                record, gold[rank], q["p"], page["labels"], points[rank, face], cuts
            )
            if mode == "named":
                assert qa == v["qa"]
            item[mode] = dict(
                **features(a, gold[rank], True, {**qa, "ok": qa["exact"]}),
                located=qa["located"],
            )
        yield dict(
            group=rank,
            pair=rank,
            face=face,
            positive=True,
            name=v["lang"],
            index=j,
            anonymous=r["active"],
            answers=item,
        )


def grouped(rows, field):
    sets = defaultdict(list)
    for i, r in enumerate(rows):
        sets[r[field]].append(i)
    return list(sets.values())


def totals(rows):
    out = {}
    pairs = [
        v
        for v in grouped(rows, "pair")
        if len(v) == 2 and all(rows[i]["positive"] for i in v)
    ]
    for k in SET:
        n = Counter()
        for v in rows:
            a = v["answers"][k]
            assert a["show"] + a["decline"] + a["limit"] + a["failure"] == 1
            n.update(a)
        n["positive"] = sum(int(r["positive"]) for r in rows)
        n["positive_f1"] = n["f1"] / n["positive"] if n["positive"] else None
        n["n"] = len(rows)
        n["pairs"] = len(pairs)
        n["both"] = sum(all(rows[i]["answers"][k]["exact"] for i in p) for p in pairs)
        out[k] = dict(n)
    return out


def compare(rows):
    groups = grouped(rows, "group")
    point = totals(rows)
    n = len(groups)
    gen = np.random.Generator(np.random.PCG64(s.SEED))
    draw = gen.integers(n, size=(DRAWS, n))
    count = np.array([len(g) for g in groups])[draw].sum(1)
    full = {}
    for other in OTHER:
        methods = {}
        for metric in (
            ("ok", "exact", "located") if "located" in point[PICK] else ("ok", "exact")
        ):
            d = [r["answers"][PICK][metric] - r["answers"][other][metric] for r in rows]
            by = np.asarray([sum(d[i] for i in g) for g in groups])
            low, high = np.quantile(by[draw].sum(1) / count, [0.025, 0.975])
            methods[metric] = dict(
                delta=sum(d) / len(d),
                low=float(low),
                high=float(high),
                gain=d.count(1),
                loss=d.count(-1),
            )
        full[other] = methods
    active = [v for v in rows if v["anonymous"]]
    return dict(
        groups=n,
        rows=len(rows),
        exposed=len(active),
        answers=point,
        only_affected=totals(active),
        against=full,
    )


def decision(sheets, languages):
    group = sheets[MAIN]
    assert (
        group["groups"] == 123
        and group["rows"] == 246
        and group["answers"]["barrier"]["exact"] == 109
        and group["answers"]["named"]["exact"] == 182
    )
    diff = group["against"]
    gains = all(diff[k]["exact"]["low"] > 0 for k in ("barrier", "frozen"))
    retained = diff["free"]["exact"]["low"] > -0.03
    transfer = {}
    for lang in languages:
        v = sheets[lang]
        assert v["groups"] == 128 and v["rows"] == 256
        transfer[lang] = all(
            v["against"][arm][q]["delta"] > (0 if arm == "barrier" else -0.03)
            for q in ("exact", "located")
            for arm in ("barrier", "frozen", "free")
        )
    return dict(
        learned=gains,
        noninferior=retained,
        transfer=transfer,
        all_pass=gains and retained and all(transfer.values()),
    )


def main(pin, earlier, letters):
    t, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "reopen.py",
        first.R / "grade.py",
        first.R / "audit.py",
        latin.R / "grade.py",
        named.R / "grade.py",
        "tests/test_open_metrics.py",
        c.check(s.path("reopen"), pin),
        c.check(named.path("score"), earlier),
        c.check(latin.path("result"), letters),
    )
    opened = s.read("reopen", pin)
    rows = list(s.rows(opened, reopen.DATA))
    before = list(former(emit.bind(rows, "earlier"), opened, earlier))
    extra = list(printed(emit.bind(rows, "letters"), opened, letters))
    assert len(before) == 1910 and len(extra) == 768
    by = defaultdict(list)
    for item in before + extra:
        by[item["name"]].append(item)
    results = {k: compare(v) for k, v in by.items()}
    languages = sorted({v["name"] for v in extra})
    assert len(languages) == 3
    for k in (MAIN, *languages):
        print(
            k,
            {name: sub["exact"] for name, sub in results[k]["answers"].items()},
            results[k]["against"]["barrier"]["exact"],
            flush=True,
        )
    answer = decision(results, languages)
    print(answer, flush=True)
    files = {DATA: c.rows(s.W / DATA, before + extra)}
    s.finish(
        "result",
        t,
        b,
        reopen=pin,
        first=earlier,
        letters=letters,
        files=files,
        languages=languages,
        panels=results,
        decision=answer,
        rows=len(before + extra),
        seed=s.SEED,
        draws=DRAWS,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
