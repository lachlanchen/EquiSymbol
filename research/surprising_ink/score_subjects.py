"""Join after joint closure and resample the two sources of variation separately."""

from collections import Counter, defaultdict
import sys
from itertools import product
import numpy as np
from research.pictured_catalogue.assess import reference
from research.visible_subject import study as old
from . import readback, study as s, transfer as t, emit
from .study import c

SEED = 1200435
B = 10000
LANG = ("en", "zh")
OPTS = ("forward", "reverse")
COLS = (
    "subject",
    "available",
    "complete",
    "unavailable",
    "named_missing",
    "false_picture",
)


def grade(question, response, marks):
    expected = marks[::-1] if question["reverse"] else marks
    goal = question["title"]
    full = bool(question["present"])
    pages = {u["name"]: u for u in response["pages"]}

    def inspect(vote):
        name = vote["name"]
        page = pages[name]
        match = name == goal
        reply = page["reply"]
        offered = bool(reply and reply["marks"])
        if match and (page["status"] != ("opened" if full else "missing")):
            raise ValueError("Changed catalogue")
        if match and full and question["captioned"] != reply["sheet"]:
            raise ValueError("Changed pictured reference")
        complete = (
            full
            and match
            and offered
            and reply["marks"] == expected
            and reply["stop"] == "stop"
        )
        named = not full and match and page["status"] == "missing" and not offered
        return dict(
            subject=match,
            available=full,
            complete=complete,
            unavailable=not full,
            named_missing=named,
            false_picture=not full and offered,
            shown=offered,
            wrong_picture=offered and not match,
            abstain=name is None,
        )

    cells = response["line"]["cells"]
    visual = "".join(cell["name"] or "\ufffd" for cell in cells)
    return {
        k: question[k]
        for k in ("id", "ordinal", "form", "language", "reverse", "serif", "present")
    } | dict(
        read=response["line"]["accepts"],
        exact_line=visual == question["wording"],
        observed=goal in visual,
        direction=response["direction"]["reverse"] == question["reverse"],
        actions={arm: inspect(response["arms"][arm]) for arm in t.METHODS},
    )


def checks(answer, meta, root, stage):
    columns = readback.outputs(answer, stage)
    bank = {row["id"]: row for row in columns}
    cols = []
    source = "references.jsonl.gz"
    cache = {}
    with t.v.volume.library() as book:
        stock = set(t.v.m.titles(book))
        for word in c.consume(root / source, meta["files"][source]):
            outcome = bank.pop(word["id"])
            pictures = t.ink.snapshot(
                word["wording"], serif=word["serif"], damage=word["damage"]
            )
            if (
                word["present"] != (word["title"] in stock)
                or t.ink.visual_hash(pictures) != outcome["rgb"]
            ):
                raise ValueError("Changed source")
            if word["title"] not in cache:
                cache[word["title"]] = reference(word, book) if word["present"] else []
            cols.append(grade(word, outcome, cache[word["title"]]))
    n = meta["pairs"] if root == old.FRAMES else meta["transfer"]["pairs"]
    frame = list(product(range(n), LANG, [True, False], [True, False]))
    assert len(cache) == 2 * n and not bank and len(cols) == len(frame)
    assert {
        (v["ordinal"], v["language"], v["present"], v["reverse"]) for v in cols
    } == set(frame)
    return cols


def counts(rows):
    stats = {}
    for k in t.METHODS:
        votes = Counter()
        for row in rows:
            votes.update(row["actions"][k])
        stats[k] = {key: int(n) for key, n in votes.items()}
    return dict(
        n=len(rows),
        routed=sum(x["read"] for x in rows),
        observed=sum(x["observed"] for x in rows),
        direction=sum(x["direction"] for x in rows),
        exact_line=sum(x["exact_line"] for x in rows),
        arms=stats,
    )


def boot(rows, column):
    parts = defaultdict(list)
    for x in rows:
        parts[x[column]].append(x)
    values = []
    for group in sorted(parts):
        a = parts[group]
        zh = [r for r in a if r["language"] == "zh"]
        if len(zh) * 2 != len(a):
            raise ValueError("Unbalanced group")
        values.append(
            [len(zh)]
            + [sum(x["actions"][arm]["subject"] for x in zh) for arm in t.METHODS]
        )
    data = np.asarray(values, dtype=np.int32)
    rng = np.random.Generator(np.random.PCG64(SEED))
    n = len(parts)
    draw = rng.integers(n, size=(B, n), dtype=np.int32)
    all_counts = data[draw].sum(axis=1)
    obs = data.sum(0)
    rates = all_counts[:, 1:] / all_counts[:, :1]
    j = t.METHODS.index("meaning")
    out = {}
    for k, key in enumerate(t.METHODS):
        if k == j:
            continue
        mask = [
            (row["actions"]["meaning"]["subject"], row["actions"][key]["subject"])
            for row in rows
            if row["language"] == "zh"
        ]
        gain = mask.count((True, False))
        loss = mask.count((False, True))
        assert gain - loss == int(obs[j + 1] - obs[k + 1])
        low, high = np.percentile(rates[:, j] - rates[:, k], [2.5, 97.5])
        out[key] = dict(
            gain=gain,
            loss=loss,
            delta=(gain - loss) / int(obs[0]),
            low=float(low),
            high=float(high),
        )
    return dict(
        units=n,
        comparisons=out,
        sample_sha256=c.digest(all_counts.astype("<i8").tobytes()),
    )


def totals(rows):
    paired = {k: boot(rows, k) for k in ("ordinal", "form")}
    by_language = {}
    by_order = {}
    joint = {}
    for lang in LANG:
        subset = [x for x in rows if x["language"] == lang]
        by_language[lang] = counts(subset)
        by_order[lang] = {
            key: counts([r for r in subset if r["reverse"] == bool(j)])
            for j, key in enumerate(OPTS)
        }
    a = counts(rows)
    by_pair = defaultdict(list)
    for x in rows:
        by_pair[x["ordinal"]].append(x)
    for arm in t.METHODS:
        good = {i: [r["actions"][arm] for r in group] for i, group in by_pair.items()}
        joint[arm] = dict(
            available_all=sum(
                all(x["complete"] for x in values if x["available"])
                for values in good.values()
            ),
            unavailable_all=sum(
                all(x["named_missing"] for x in values if x["unavailable"])
                for values in good.values()
            ),
            all_eight=sum(
                all(x["named_missing"] or x["complete"] for x in values)
                for values in good.values()
            ),
        )
        for term in COLS:
            assert a["arms"][arm][term] == sum(
                by_order[code][k]["arms"][arm][term] for code in LANG for k in OPTS
            )
    return dict(
        pairs=len(by_pair),
        pooled=a,
        language=by_language,
        orders=by_order,
        joint=joint,
        paired=paired,
    )


def assess(stats):
    evidence = all(
        stats["paired"][unit]["comparisons"][key]["low"] > 0
        for unit in ("ordinal", "form")
        for key in ("coordinate", "unigram")
    )
    base = stats["pooled"]["arms"]
    hit = base["meaning"]
    preserve = all(
        hit[q] >= base[arm][q]
        for arm in t.q.POINTS
        for q in ("complete", "named_missing")
    )
    rare = hit["unavailable"] > 0 and hit["false_picture"] * 20 <= hit["unavailable"]
    covers = stats["pairs"] >= 64
    return dict(
        qualified=covers,
        transfer=evidence,
        retention=preserve,
        limits_false_illustrations=rare,
        recommend=covers and evidence and preserve and rare,
    )


def main(pin):
    start = s.begin("transfer-result")
    q, b = s.load("readings", pin)
    assert q["passed"]
    record, p = s.load("transfer", q["transfer"])
    s.check(record["files"], t.FOLDER)
    a, _, prior, fresh, _ = t.studies(record["recount"])
    b.update(
        a
        | p
        | s.bindings(s.P / "score_subjects.py", "research/pictured_catalogue/assess.py")
    )
    by = {}
    files = {}
    for tag, home, meta in (
        ("earlier", old.FRAMES, prior),
        ("fresh", emit.ORIGINAL, fresh),
    ):
        rows = checks(record, meta, home, tag)
        if q["checked"][tag]["inputs"] != len(rows):
            raise ValueError("Incomplete cohort")
        by[tag] = totals(rows)
        name = "subjects-" + tag + ".jsonl.gz"
        files[name] = c.rows(s.W / name, rows)
        print(tag, by[tag]["language"]["zh"]["arms"]["meaning"], flush=True)
    s.finish(
        "transfer-result",
        start,
        b,
        readings=pin,
        reports=by,
        decision=assess(by["fresh"]),
        files=files,
        seed=SEED,
        draws=B,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
