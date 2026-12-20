"""Score the emitted ink after joint authentication. The pair is the unit of success."""

from collections import Counter, defaultdict
import sys
import numpy as np
from . import close as z
from .close import a, c, d, p

RESULT = d.E / "result.json"
GRADES = d.W / "checked.jsonl.gz"
NEGATIVE = ("ordinary", "word", "sign", "facts", "general")
LANG = ("en", "zh")
DRAWS = 10000
VIEWS = z.VIEWS
TASKS = ("auto", "explicit", "provided")
PRIMARY = ("clear", "move", "shorter")


def references(release):
    # Called only after the caller has authenticated both question ledgers,
    # the two signed sequences on every opened page, and all hidden grants.
    result = {}
    with d.v.library() as book:
        for name, root, card, pin, inputs in (
            ("fresh", d.D, d.SOURCE, release["source"], d.panel(release["source"])),
            (
                "reused",
                d.old.DATA,
                d.old.OUT,
                d.consultation.LAST,
                d.old.inputs(d.consultation.LAST),
            ),
        ):
            packet = c.read(card, pin)
            keys = c.consume(
                root / "references.jsonl.gz", packet["files"]["references"]
            )
            for row, target in zip(inputs, keys, strict=True):
                page = book.lookup(row["title"])
                table, _ = d.v.table(book, page)
                key = row["rank"]
                if (
                    key != target["rank"]
                    or key in result
                    or [r.ink.digest for r in table.rows] != row["rows"]
                ):
                    raise ValueError("Wrong entry")
                views = d.old.pages.views(table, key)
                if set(views) != set(VIEWS):
                    raise ValueError("Layout discrepancy")
                for k, u in views.items():
                    if (
                        d.old.history.photograph(u, k) != row["images"][k]
                        or [u.rows[i - 1].ink.digest for i in d.old.pages.positions(u)]
                        != target["originals"][k]
                    ):
                        raise ValueError("Originals no longer reconstruct")
                result[key] = (row, target)
    return result


def one(r, doc, name, correct, reference, allowed):
    active = doc["views"].get(name)
    p = active["replies"][int(r["reverse"])] if active else None
    ok = bool(p is not None and p["stop"] == "stop")
    match = ok and reference == p["marks"]
    return dict(
        good=bool(allowed and correct and match),
        raw=bool(allowed and match),
        unordered=bool(
            allowed and correct and ok and Counter(reference) == Counter(p["marks"])
        ),
        marked=bool(allowed and ok and p["marks"]),
        empty=bool(allowed and ok and not p["marks"]),
        sha=p["payload"] if p and allowed else None,
    )


def grade_question(x, emitted, streams, gold):
    catalogue, target = gold
    if catalogue["rank"] != x["rank"] or catalogue["title"] != x["subject"]:
        raise ValueError("Mismatched subject")
    # A separately supplied correct page is a diagnostic only.
    known = streams[emitted["supplied"]]
    if known["subject"] != x["subject"] or any(
        known["views"][k]["replies"][0]["sheet"] != h
        for k, h in catalogue["images"].items()
    ):
        raise ValueError("Wrong picture for the supplied-page diagnostic")
    rev = x["task"] == 2
    result = {}
    for k, r in emitted["choices"].items():
        opened = streams[r["slot"]]
        ok = bool(opened["subject"] == catalogue["title"])
        detail = {}
        for slot in TASKS:
            automatic = slot == "auto"
            given = slot == "provided"
            details = {}
            for name, ref in target["originals"].items():
                answer = ref[::-1] if rev else ref
                details[name] = one(
                    r,
                    known if given else opened,
                    name,
                    ok or given,
                    answer,
                    r["asked"] or not automatic,
                )
            detail[slot] = details
        result[k] = dict(
            opened=opened["status"],
            title=ok,
            chosen=r["asked"],
            direction=rev == r["reverse"],
            scores=detail,
        )
    return dict(
        i=x["i"],
        rank=x["rank"],
        group=x["group"],
        tag=x["tag"],
        lang=x["language"],
        reverse=rev,
        answers=result,
    )


def paired(rows, arm, route, layout, key="good"):
    out = defaultdict(dict)
    for r in rows:
        address = (r["rank"], r["lang"])
        d0 = out[address]
        if r["reverse"] in d0:
            raise ValueError("Repeated instruction")
        d0[r["reverse"]] = r["answers"][arm]["scores"][route][layout][key]
    ranks = list(dict.fromkeys(row["rank"] for row in rows))
    if len(out) != len(ranks) * 2 or any(set(v) != {False, True} for v in out.values()):
        raise ValueError("The two directions must stay together")
    return np.array(
        [[all(out[key, s].values()) for s in LANG] for key in ranks], np.int32
    )


def compare(candidate, baseline, idx):
    diff = candidate - baseline
    if diff.ndim != 2 or idx.shape[1] != len(diff):
        raise ValueError("Bad pairing")
    body = diff.mean(axis=1)
    sample = body[idx].mean(1)
    return dict(
        gains=int((diff > 0).sum()),
        losses=int((diff < 0).sum()),
        delta=float(diff.mean()),
        ci=np.percentile(sample, [2.5, 97.5]).tolist(),
    )


def results(rows, *, fresh):
    n = len(rows) // 4
    out = {}
    for k in z.ARMS:
        source = [r["answers"][k] for r in rows]
        operations = {}
        for op in TASKS:
            tally = {}
            for view in VIEWS:
                a0 = paired(rows, k, op, view)
                values = [s["scores"][op][view] for s in source]
                tally[view] = dict(
                    total=int(a0.sum()),
                    joint=int(a0.min(axis=1).sum()),
                    pairs=dict(zip(LANG, a0.sum(axis=0).tolist(), strict=True)),
                    questions={
                        key: sum(a[key] for a in values)
                        for key in ("good", "raw", "unordered", "empty", "marked")
                    },
                )
            operations[op] = tally
        out[k] = dict(
            status=Counter(s["opened"] for s in source),
            head=sum(s["title"] for s in source),
            routed=sum(s["chosen"] for s in source),
            direction=sum(s["direction"] for s in source),
            operations=operations,
        )
    indices = np.random.default_rng(d.SEED).integers(n, size=(DRAWS, n))
    wording = None
    if fresh:
        tags = np.array([s["tag"] for s in rows[::4]])
        assert len(tags) == n and set(tags) == set(range(16))
        wording = np.random.default_rng(d.SEED).integers(16, size=(DRAWS, 16))
    deltas = {}
    for route in ("auto", "explicit"):
        pairs = {k: paired(rows, k, route, "clear") for k in z.ARMS}
        values = {}
        for cand, ref in (
            ("meaning", "photo"),
            ("meaning", "convolution"),
            ("photo", "convolution"),
            ("meaning", "local"),
            ("photo", "local"),
        ):
            x, y = pairs[cand], pairs[ref]
            evidence = compare(x, y, indices)
            if fresh:
                group = np.stack([(x - y)[tags == q].mean(axis=0) for q in range(16)])
                evidence["by_form"] = group.tolist()
                evidence["wording"] = compare(group, np.zeros_like(group), wording)
            values[cand + "-" + ref] = evidence
        deltas[route] = values
    return dict(families=n, readers=out, deltas=deltas)


def ordinary(requests, decisions):
    rates = {}
    for name in NEGATIVE:
        results = [
            v for r, v in zip(requests, decisions, strict=True) if r["group"] == name
        ]
        if not results:
            raise ValueError("Non-history control absent")
        div = {
            k: sum(v["actions"][k]["action"] != "ordinary" for v in results)
            for k in ("convolution", *p.ROUTES)
        }
        rates[name] = dict(
            n=len(results),
            oversize=sum(not x["compact"] for x in results),
            diverted=div,
        )
    return rates


def decide(positive, negative):
    choices = {}
    for route in ("auto", "explicit"):

        def gain(key):
            return positive["deltas"][route][key]["ci"][0] > 0

        eligible = {}
        for mode in p.ROUTES:
            scores = positive["readers"][mode]["operations"][route]
            limits = {
                name + "/" + lang: score["pairs"][lang] * 2 > positive["families"]
                for name, score in scores.items()
                if name in PRIMARY
                for lang in LANG
            }
            if route == "auto":
                limits["improves"] = gain(mode + "-convolution")
                limits.update(
                    {k: 20 * r["diverted"][mode] <= r["n"] for k, r in negative.items()}
                )
            eligible[mode] = dict(conditions=limits, passed=all(limits.values()))
        candidate = None
        if eligible["meaning"]["passed"] and (
            not eligible["photo"]["passed"] or gain("meaning-photo")
        ):
            candidate = "meaning"
        elif eligible["photo"]["passed"]:
            candidate = "photo"
        choices[route] = dict(
            candidate=candidate, arms=eligible, predictive_gain=gain("meaning-photo")
        )
    return choices


def grade(pin):
    start = c.start()
    if RESULT.exists() or GRADES.exists():
        raise FileExistsError(RESULT)
    info, src, rec, emitted, streams = z.release(pin)
    gold = references(info)
    rows = [
        grade_question(
            src[chosen["i"]], chosen, streams, gold[src[chosen["i"]]["rank"]]
        )
        for chosen in emitted
    ]
    scored = {
        name: results([s for s in rows if s["group"] == name], fresh=name == "fresh")
        for name in a.ORDERS
    }
    negative = ordinary(src, rec)
    release = decide(scored["fresh"], negative)
    source = c.pins([d.R / "score.py"])
    doc = dict(
        freeze=pin,
        bindings=source,
        positive=scored,
        negative=negative,
        criteria=release,
        ledger=c.rows(GRADES, rows),
        cost=c.cost(start),
    )
    print("scores", c.save(RESULT, doc), release, flush=True)


if __name__ == "__main__":
    grade(*sys.argv[1:])
