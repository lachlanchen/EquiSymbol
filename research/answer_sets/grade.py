"""Whole sets and their parts, retaining unrealizable and failed cases."""

from collections import Counter, defaultdict
import gzip
import math

import numpy as np
import orjson

from . import pictures as p, seal as check, sources as source, study as s
from .study import c

PAST = {
    "first": (
        "survival-answers.json.gz",
        "156319bdc704302ad0ad510a9c4e280f4f5feba37b69aa6eb2579046c2215511",
    ),
    "confirmation": (
        "survival-confirm-answers.json.gz",
        "8dc8bd212350071dadf1cc74cc4c4ae8ec82b797cc8258c13f4975aab419b618",
    ),
}
LEDGER = "scores.jsonl.gz"
DRAWS = 10000
ACTIONS = ("pooled", "address", "single")
NEW = ("first", "pooled")
MODES = p.VIEWS
STATS = ("exact", "f1")


def controls():
    data = {}
    for prior, (f, h) in PAST.items():
        with gzip.open(c.check(source.PREVIOUS / f, h), "rb") as stream:
            for x in orjson.loads(stream.read()):
                if x["condition"] != "original" or x["mode"] != "count":
                    continue
                name = str(x["id"])
                assert name not in data
                data[name] = dict(x, prior=prior)
    assert len(data) == 544
    return data


def historical(x, y, original):
    if not x["prior"]:
        return None
    a = original[y["raw_id"]]
    assert x["prior"] == a["prior"] and x["language"] == a["lang"]
    sampled = [x["passage"][i:j] for i, j in a["spans"]]
    assert sampled == a["parts"]
    result = score(sampled, y["refs"])
    assert all(
        result[k] == a[k] for k in ("exact", "f1", "matched", "emitted", "expected")
    )
    return result


def score(outputs, refs):
    # Each untranscribed item occupies a real slot that cannot equal a word.
    proposed = Counter(None if t is None else source.norm(t) for t in (outputs or []))
    m = sum(proposed.values())

    def compare(r):
        gold = set(map(source.norm, r))
        n = len(gold)
        hit = len(gold.intersection(proposed))
        f = 2 * hit / (m + n) if m + n else float(outputs is not None)
        return (m == n == hit and outputs is not None, f, hit, m, n)

    exact, f1, tp, emitted, expected = max(map(compare, refs))
    return dict(
        exact=bool(exact),
        f1=f1,
        matched=tp,
        emitted=emitted,
        expected=expected,
        refused=outputs == [],
        error=outputs is None,
        unreadable=proposed.get(None, 0),
    )


def bundle(items, passage, refs):
    out = {}
    for action in ACTIONS:
        part = (
            None
            if items is None
            else [x for x in items if action == "pooled" or x[action]]
        )
        visible = None if part is None else [x["text"] for x in part]
        projected = (
            None
            if part is None
            else ["".join(passage[i] for i in x["source"]) for x in part]
        )
        a = score(visible, refs)
        b = score(projected, refs)
        out[action] = dict(
            a,
            projected_exact=b["exact"],
            projected_f1=b["f1"],
            projection_miss=a["exact"] and not b["exact"],
            reading_miss=b["exact"] and not a["exact"],
        )
    return out


def block(x, r):
    sets = [set(map(source.norm, y)) for y in r["refs"]]
    counts = list(map(len, sets))
    places = [
        [len(source.occurrences(x["passage"], word)) for word in dict.fromkeys(y)]
        for y in r["refs"]
    ]
    return dict(
        id=x["id"],
        group=x["group"],
        language=x["language"],
        collection=x["collection"],
        expanded=x["expanded"],
        prior=x["prior"],
        multiple=min(counts) > 1,
        parts=min(counts),
        alternatives=len(sets),
        visible=any(all(y) for y in places),
        repeated=any(n > 1 for y in places for n in y),
        printable=all(x["printable"].values()),
        clipped=x["full"] > len(x["passage"]) or x["asked"] > len(x["question"]),
    )


def archive(pin):
    d = s.read("seal", pin)
    assert d["verified"] and list(sorted(d["runs"])) == list(NEW)
    check.paths(d["runs"])
    book = s.read("pictures", d["pictures"])
    cfg = s.read("roster", d["roster"])
    assert book["roster"] == d["roster"]
    pages = list(s.rows(book, p.INDEX))
    return d, cfg, pages


def enumerate_cases(d, cfg, pages):
    # First reference access requires the completed dual-arm archive.
    streams = {k: iter(s.rows(d, check.payload(k))) for k in NEW}
    old = controls()
    answered = list(s.rows(cfg, source.REF))
    assert len(pages) == len(answered) == cfg["questions"]
    tables = []
    for x, r in zip(pages, answered, strict=True):
        assert r["id"] == x["id"] and x["group"] == source.token(x, "passage")
        tables.append(
            dict(
                block(x, r),
                conditional=historical(x, r, old),
                scores={k: {} for k in NEW},
            )
        )
    assert sum(x["conditional"] is not None for x in tables) == 544
    for item, passage, _ in p.pairs(pages):
        i = item["ordinal"]
        r = answered[i]
        assert item["id"] == r["id"]
        for arm in NEW:
            row = next(streams[arm])
            assert all(row[k] == v for k, v in item.items())
            tables[i]["scores"][arm][item["mode"]] = bundle(
                row["items"], passage["passage"], r["refs"]
            )
    assert all(next(seq, None) is None for seq in streams.values())
    return tables


def populations(x):
    lang = x["language"]
    many = x["multiple"]
    tags = [lang + "/all", lang + "/type-" + x["collection"]]
    if x["expanded"]:
        tags.append(lang + "/expanded")
    if not x["parts"]:
        tags.append(lang + "/empty")
    if x["prior"]:
        tags.append(lang + "/old-" + ("many" if many else "singleton"))
    if many:
        tags.extend(
            [
                lang + "/many",
                lang + "/many-" + (x["prior"] or "new"),
                lang + "/many-" + ("repeated" if x["repeated"] else "once"),
                lang + "/many-" + ("visible" if x["visible"] else "unavailable"),
                lang + "/many-" + ("unclipped" if not x["clipped"] else "clipped"),
                lang + "/many-" + ("printable" if x["printable"] else "unprinted"),
                lang + "/many-" + ("5plus" if x["parts"] >= 5 else str(x["parts"])),
                lang + "/multiple-" + x["collection"],
            ]
        )
    return tags


def merge(scores):
    n = len(scores)
    assert n > 0
    hits = sum(x["matched"] for x in scores)
    numerics = {
        k: math.fsum(x[k] for x in scores) / n
        for k in ("f1", "projected_f1")
        if k in scores[0]
    }
    total = {k: sum(x[k] for x in scores) for k in scores[0] if k not in numerics}
    return dict(
        **numerics,
        **total,
        accuracy=total["exact"] / n,
        precision=hits / total["emitted"] if total["emitted"] else None,
        recall=hits / total["expected"] if total["expected"] else None,
    )


def selection(x, arm, view="clean", action="pooled"):
    return x["conditional"] if arm == "conditional" else x["scores"][arm][view][action]


def contrasts(old):
    yield "pooled-first", ("pooled",), ("first",)
    for arm in NEW:
        for a in ("address", "single"):
            yield arm + "-" + a, (arm,), (arm, "clean", a)
        for m in ("question", "passage", "typed", "jpeg"):
            yield arm + "-" + m, (arm,), (arm, m)
        if old:
            yield arm + "-conditional", (arm,), ("conditional",)


def paired(rows, old, draws=DRAWS):
    comp = list(contrasts(old))
    cols = [(a, b, k) for _, a, b in comp for k in STATS]
    values = np.array(
        [
            [
                float(selection(x, *a)[k]) - float(selection(x, *b)[k])
                for a, b, k in cols
            ]
            for x in rows
        ]
    )
    mapping = {}
    original = np.array([mapping.setdefault(x["group"], len(mapping)) for x in rows])
    m = len(mapping)
    counts = np.bincount(original, minlength=m)
    sums = np.zeros((m, len(cols)))
    np.add.at(sums, original, values)
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    sims = []
    for i in range(0, draws, 100):
        idx = rng.integers(m, size=(min(100, draws - i), m))
        sims.append(sums[idx].sum(axis=1) / counts[idx].sum(axis=1, keepdims=True))
    ci = np.quantile(np.concatenate(sims), [0.025, 0.975], axis=0, method="linear").T

    def one(j):
        v = values[:, j]
        return dict(
            delta=math.fsum(v) / len(rows),
            gains=int((v > 0).sum()),
            losses=int((v < 0).sum()),
            ci=ci[j].tolist(),
        )

    return {
        name: {k: one(2 * j + i) for i, k in enumerate(STATS)}
        for j, (name, _, _) in enumerate(comp)
    }


def report(rows, label):
    old = all(x["prior"] for x in rows)
    full = label.split("/")[1] in (
        "many",
        "old-many",
        "many-first",
        "many-confirmation",
        "expanded",
        "all",
        "empty",
        "old-singleton",
        "many-new",
    )
    data = {}
    for arm in NEW:
        data[arm] = {
            mode: {
                action: merge([selection(x, arm, mode, action) for x in rows])
                for action in (ACTIONS if full else ("pooled",))
            }
            for mode in (MODES if full else ("clean",))
        }
    return dict(
        n=len(rows),
        groups=len({x["group"] for x in rows}),
        conditional=merge([x["conditional"] for x in rows]) if old else None,
        scores=data,
        comparisons=paired(rows, old) if full else None,
    )


def verdict(reports):
    candidates = {}
    effects = {}
    for lang in ("en", "zh"):
        view = reports[lang + "/many"]
        effects[lang] = view["comparisons"]["pooled-first"]["exact"]["ci"][0] > 0
    for arm in NEW:
        terms = {}
        for lang in ("en", "zh"):
            many = reports[lang + "/many"]
            assert many["n"] == {"en": 653, "zh": 1038}[lang]
            terms[lang + "/f1"] = many["scores"][arm]["clean"]["pooled"]["f1"] >= 0.35
            for side in ("single", "passage", "question"):
                terms[lang + "/" + side] = (
                    many["comparisons"][arm + "-" + side]["f1"]["ci"][0] > 0
                )
            for group in ("old-many", "many-first", "many-confirmation"):
                ref = reports[lang + "/" + group]
                assert (
                    ref["n"]
                    == {"old-many": 256, "many-first": 160, "many-confirmation": 96}[
                        group
                    ]
                )
                terms[lang + "/" + group] = (
                    ref["comparisons"][arm + "-conditional"]["exact"]["ci"][0] > 0
                )
        blank = reports["en/empty"]
        assert blank["n"] == 653
        terms["empty"] = blank["scores"][arm]["clean"]["pooled"]["accuracy"] >= 0.5
        candidates[arm] = dict(checks=terms, passed=all(terms.values()))
    return dict(
        training=effects,
        candidates=candidates,
        preferred=next(
            (arm for arm in reversed(NEW) if candidates[arm]["passed"]), None
        ),
    )


def main(pin):
    t, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "seal.py",
        s.R / "sources.py",
        s.path("seal"),
        *[c.check(source.PREVIOUS / f, h) for f, h in PAST.values()],
    )
    d, cfg, pages = archive(pin)
    tables = enumerate_cases(d, cfg, pages)
    groups = defaultdict(list)
    for i, x in enumerate(tables):
        for k in populations(x):
            groups[k].append(i)
    out = {k: report([tables[i] for i in v], k) for k, v in sorted(groups.items())}
    decision = verdict(out)
    files = {LEDGER: c.rows(s.W / LEDGER, tables)}
    print("decision", decision, flush=True)
    s.finish(
        "result",
        t,
        b,
        seal=pin,
        reports=out,
        files=files,
        decision=decision,
        draws=DRAWS,
        seed=s.SEED,
        study_bytes=sum(x.stat().st_size for x in s.W.rglob("*") if x.is_file()),
    )


if __name__ == "__main__":
    import sys

    main(*sys.argv[1:])
