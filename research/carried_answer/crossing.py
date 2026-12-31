"""Follow the visible intermediate, keeping each recipient question fixed."""

from __future__ import annotations

import sys
from collections import Counter
from zipfile import ZipFile

import numpy as np

from research.answer_bridge import check as trusted

from . import acquire, emit, freeze, grade, population, select, study as s
from .study import c

SPEC = "a8c8a8aa387074e9bc045b7af6f35e7131ddf375a9591ca9deaf3685c2721b33"
POPULATION = "ac69053af91a2b98397f5772c98eb920b818fafeff40a05dcd8e2a1fe3137789"
OPTICAL = "f291bc4e7c41d5e120d9150be572dee50793de9960ad0d32f393b8f10f3a078c"
SALT = 30270425
LEDGER = "switches.gz"


def transfer(*, labels, intact, exchange, first, called, tokens):
    """Index final answers by recipient. Label 0 is its own target, 1 is its partner's."""
    if not labels[0] or not labels[1] or labels[0] == labels[1]:
        raise ValueError("Expected different answers on the shared page")
    pairs = list(zip((intact, exchange), called, tokens, strict=True))
    for outcome, attempted, packet in pairs:
        if not (attempted or not packet) or outcome and not packet:
            raise ValueError("Unmatched response")

    def score(v):
        return labels.index(v) if v in labels else 2

    a, b = score(intact), score(exchange)
    changed = tokens[0] != tokens[1]
    complete = all(called)
    fine = complete and changed
    coarse = complete and (a != b)
    follows = a == 0 and b == 1
    assert follows <= coarse <= fine
    return dict(
        n=1,
        first=int(first),
        via=int(a == 0),
        exchanged=int(b == 0),
        exchanged_donor=int(b == 1),
        own_follow=int(follows),
        own_fixed=int(a == b == 0),
        changed=int(changed),
        complete=int(complete),
        fine=int(fine),
        coarse=int(coarse),
        complete_donor=int(complete and b == 1),
        blocked=int(not called[0]),
        blocked_after=int(not called[1]),
        declined=int(called[0] and not tokens[0]),
        declined_after=int(called[1] and not tokens[1]),
        unrecognized=int(bool(tokens[0]) and a == 2),
        unrecognized_after=int(bool(tokens[1]) and b == 2),
    )


def paired(x, y):
    def both(k):
        return x[k] * y[k]

    followed = both("own_follow")
    stable = both("own_fixed")
    first = both("first")
    assert followed + stable <= both("via")
    return dict(
        n=1,
        first=first,
        via=both("via"),
        joint=both("both"),
        complete=both("complete"),
        follows=followed,
        fixed=stable,
        strict=first * followed,
    )


def totals(data):
    out = Counter()
    for d in data:
        out.update(d)
    return dict(out)


def inclusion(targets, prompts):
    """Restore the exact two ordered paragraphs without guessing their boundary."""
    names = {k["original"] for k in targets}
    sub = {
        row["_id"]: select.extract(row, Counter())
        for row in acquire.documents("dev")
        if row["_id"] in names
    }
    assert len(names) == len(sub) == len(prompts)
    for i, (q, t) in enumerate(zip(prompts, targets, strict=True)):
        r = sub[t["original"]]
        mate = sub[targets[i ^ 1]["original"]]
        group = (r, mate) if i % 2 == 0 else (mate, r)
        raw = list(population.requests(group))[i % 2]
        assert all(q[k] == v for k, v in raw.items())
        assert q["i"] == t["i"] == i and q["id"] == t["id"] == s.key("case", r["id"])
        assert r["relation"] == mate["relation"]
        assert all(
            r[k] == t[k] for k in ("relation", "entity", "final", "kind", "aliases")
        )
        yield (
            "right_present" if r["entity"] in r["second"] else "right_absent",
            "page_present" if r["entity"] in q["second"] else "page_absent",
            r["kind"],
            "second" if i % 2 else "first",
        )


def input_checks(ink, question, rows, other, arm):
    """Only the prefix can change. Verify the physical input for every call."""
    page = set()
    answers = {}
    for op, source in (("via", rows), ("exchanged", other)):
        result = rows[op][arm]
        k = freeze.prior.bridge(result, source["first"][arm].get("event"))
        if k:
            freeze.splice(ink, k, result, question)
        if "error" in result:
            assert "event" not in result
            continue
        assert k and result["submitted"] == result["prompt"]
        page.add((result["page"], result["proposed"]))
        answers[k] = result
    assert len({raw for raw, _ in page}) <= 1
    if (
        len(answers) == 1
        and "error" not in rows["via"][arm]
        and "error" not in rows["exchanged"][arm]
    ):
        assert rows["via"][arm] == rows["exchanged"][arm]
    return page


def read_one(raw, meta, ref, other, arm, open_reply, proposed_changed):
    def operation(k):
        return raw["rows"][k][arm]

    def extract(k):
        key, text = open_reply(operation(k).get("event"))
        return key, trusted.normalize(text or "")

    a, b = extract("via"), extract("exchanged")
    first = extract("first")[1] == trusted.normalize(ref["entity"])
    label = trusted.normalize(ref["final"])
    r = transfer(
        labels=[label, trusted.normalize(other["final"])],
        intact=a[1],
        exchange=b[1],
        called=["event" in operation(k) for k in ("via", "exchanged")],
        first=first,
        tokens=(a[0], b[0]),
    )
    r.update(
        both=int(first * r["via"]),
        proposal=int(proposed_changed),
        direct=int(extract("direct")[1] == label),
    )
    assert r["proposal"] <= r["complete"]
    assert all(
        meta["score"][k] == r[k]
        for k in ("first", "via", "exchanged", "direct", "both", "changed")
    )
    return r


def one_set(name, reader, ink, labels, buckets, logs, marks, report):
    out = []
    pages = set()
    for i, (log, mark) in enumerate(zip(logs, marks, strict=True)):
        j = i ^ 1
        assert log["id"] == mark["id"] == labels[i]["id"]
        assert (
            log["i"] == mark["i"] == i
            and name == "wiki_" + log["view"] == "wiki_" + mark["view"]
        )
        cols = {}
        if not i % 2:
            pages.clear()
        for arm in s.ARMS:
            observed = input_checks(
                ink, log["question"], log["rows"], logs[j]["rows"], arm
            )
            pages.update(raw for raw, _ in observed)
            assert len(pages) <= 1
            cols[arm] = read_one(
                log,
                mark["fields"][arm],
                labels[i],
                labels[j],
                arm,
                reader,
                len(observed) > 1,
            )
            if name == "wiki_typed":
                assert cols[arm]["proposal"] == 0
        out.append(dict(set=name, i=i, groups=buckets[i], values=cols))
    assert len(out) == report["n"] == 192
    summary = {}
    criteria = sorted({g for labels_ in buckets for g in labels_})
    flags = []
    for arm in s.ARMS:
        rows = [z["values"][arm] for z in out]
        sub = {
            g: totals(z["values"][arm] for z in out if g in z["groups"])
            for g in criteria
        }
        all_ = totals(rows)
        assert all_["n"] == sum(v["n"] for v in sub.values()) // 4
        assert (
            all_["own_follow"]
            <= all_["coarse"]
            <= all_["fine"]
            <= all_["complete"]
            <= all_["n"]
        )
        assert all_["via"] == report["table"][arm]["via"]
        ps = [paired(x, y) for x, y in zip(rows[::2], rows[1::2], strict=True)]
        p = totals(ps)
        assert p["n"] == 96 and p["joint"] == report["table"][arm]["pairs"]["both"]
        assert 2 * p["strict"] <= 2 * p["follows"] <= all_["own_follow"]
        flags.append(np.array([z["strict"] for z in ps], dtype=np.int8))
        summary[arm] = dict(pairs=p, questions=all_, groups=sub)
    before, after = flags
    assert s.ARMS == ("incoming", "carry")
    draws = np.random.Generator(np.random.PCG64(SALT)).integers(96, size=(10000, 96))
    dif = after - before
    effect = dict(
        wins=int((dif == 1).sum()),
        losses=int((dif == -1).sum()),
        estimate=float(dif.mean()),
        interval=np.percentile(dif[draws].mean(axis=1), [2.5, 97.5]).tolist(),
    )
    return out, dict(scores=summary, strict=effect)


def main(pin):
    t, b = s.begin(
        "crossing",
        c.check(s.A / "crossing.md", SPEC),
        c.check(s.A / "reading-changes.md", OPTICAL),
        s.path("check"),
        s.path("result"),
        s.path("freeze"),
        s.path("read"),
        s.path("population"),
        s.R / "crossing.py",
        s.R / "freeze.py",
        s.R / "verify.py",
        s.R / "grade.py",
        s.R / "population.py",
        s.R / "select.py",
        s.R / "acquire.py",
        s.R / "emit.py",
        "research/answer_bridge/check.py",
        "research/answer_bridge/freeze.py",
        "tests/test_carry_crossing.py",
    )
    check = s.read("check", pin)
    result = s.read("result", check["result"])
    assert (
        check["verified"]
        and result["verified"]
        and result["qualifies"] == check["qualifies"]
    )
    d, pop, labels = grade.targets(result["freeze"])
    assert d["weight"] == check["weights"] and d["population"] == POPULATION
    req = list(s.rows(pop, population.DEV))
    emit.inputs(req)
    groups = list(inclusion(labels["wiki"], req))
    assert len(groups) == 192 and sum("right_present" in g for g in groups) == 150
    marks = list(s.rows(result, grade.ITEMS))
    logs = list(s.rows(d, emit.link.LOG))
    assert len(marks) == len(logs) == 604
    out = []
    reports = {}
    with ZipFile(s.file(d, emit.link.INK)) as z:
        reader = trusted.read(z)
        ink = freeze.prior.Ink(z)
        for j, name in enumerate(("wiki_pictured", "wiki_typed")):
            where = slice(192 * j, 192 * (j + 1))
            table, summary = one_set(
                name,
                reader,
                ink,
                labels["wiki"],
                groups,
                logs[where],
                marks[where],
                result["scores"][name],
            )
            reports[name] = summary
            out.extend(table)
            assert ink.count["splices"] == sum(
                x["counts"]["splices"]
                for k, x in s.read("freeze", result["freeze"])["checks"].items()
                if k in reports
            )
            print(name, summary["strict"], flush=True)
        ink.ink.cache_clear()
    files = {LEDGER: c.rows(s.W / LEDGER, out)}
    assert c.cost(t)["wall_s"] < 2700
    s.finish(
        "crossing",
        t,
        b,
        verified=True,
        check=pin,
        scores=reports,
        files=files,
        splices=ink.count["splices"],
        seed=SALT,
        draws=10000,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
