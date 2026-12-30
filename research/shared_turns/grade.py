"""Judge only after verifying every answer, including missed calls and substitutions."""

from collections import Counter, defaultdict
import sys

import numpy as np

from research.reading_conversation import study as t, score as previous
from research.turn_memory import grade as tm, link
from . import study as s, seal, roster as src, emit as e
from .study import c

REPS = 10000
TABLE = "scores.gz"
PANELS = ("en", "zh", "coqa", "archive")
COMP = "companion"


def authenticate(pin, native, companion):
    closure = s.read("seal", pin)
    assert closure["verified"]
    runs = seal.runs(closure["runs"])
    cohort = s.read("roster", runs["joint"]["roster"])
    sources = list(s.rows(cohort, src.SOURCE))
    assert all(
        r["i"] == i and r["group"] == src.heading(r) for i, r in enumerate(sources)
    )
    assert (
        len(sources) == cohort["pages"]
        and sum(len(r["questions"]) for r in sources) == cohort["turns"]
    )
    assert all(set(closure["audit"][a]) == set(e.modes(a)) for a in runs)
    a, b = tm.s.read("check", native), t.read("check", companion)
    assert a["verified"] and b["stories"] == 100 and b["votes"] == 1200
    small, big = tm.s.read("result", a["result"]), t.read("result", b["result"])
    earlier = tm.ready(small["seal"])
    stories, old = previous.opened(big["seal"])
    loc, images = link.inputs(stories)
    answers, scorer = tm.references(earlier)
    assert len(loc) == 100 and len(images) == 400
    return runs, sources, small, big, earlier, loc, images, answers, scorer


def booklet(sources):
    index = {
        (a["language"], *a["index"]): a
        for lang in s.old.LANG
        for a in src.q.source(lang, False)
    }
    for r in sources:
        doc = index[(r["lang"], *r["index"])]
        assert all(r[k] == v for k, v in src.projection(doc).items())
        yield doc["qas"]


def expected(tag):
    if tag in PANELS[:2]:
        return tuple(
            a if k == "clean" else a + "_" + k
            for a in e.POLICIES
            for k in e.modes(a)
            if k not in e.EXTRA and (tag == "en" or k != "alone")
        )
    return ("words", *s.ARMS, *((COMP,) if tag == "archive" else ()))


def admitted(r):
    return r["failure"] is None and bool((r.get("text") or "").strip())


def classify(qa, lang):
    texts = [x["text"].strip() for x in qa.get("answers", []) if x["text"].strip()]
    if lang == "en":
        if not texts:
            return None, []
        decline = 2 * texts.count("CANNOTANSWER") > len(texts)
        texts = [x for x in texts if x != "CANNOTANSWER"]
    elif lang == "zh":
        label = str(qa["is_impossible"]).lower()
        assert label in ("true", "false")
        decline = label == "true"
    else:
        raise ValueError("Unsupported roster")
    return decline, texts


def symbols(x, k):
    return tm.d.norm(x).split() if k == "en" else list(src.q.norm(x))


def match(a, b):
    if not a or not b:
        return (0.0, 0.0)
    total = sum((Counter(a) & Counter(b)).values())
    return (2 * total / (len(a) + len(b)), float(a == b))


def exchange_scores(qa, lang, r):
    refusal, targets = classify(qa, lang)
    usable = admitted(r)
    predictions = bool(usable and r["reject"])
    meta = dict(
        usable=usable,
        negative=refusal,
        reject=predictions,
        refs=len(targets),
        missing=refusal is None
        or (not refusal and not any(symbols(t, lang) for t in targets)),
    )
    pt = (0.0, 0.0)
    if not meta["missing"] and usable:
        if refusal:
            pt = (float(predictions),) * 2
        elif not predictions:
            pred = symbols(r["text"], lang)
            pt = max((match(pred, symbols(t, lang)) for t in targets), default=pt)
    return dict(**meta, f1=pt[0], em=pt[1])


def row(panel, label, group, i, turn, **values):
    return dict(panel=panel, label=label, group=group, i=i, turn=turn, **values)


def fresh(runs, sources):
    qas = list(booklet(sources))
    for k, d in runs.items():
        for mode in e.modes(k):
            if mode in e.EXTRA:
                continue
            label = k if mode == "clean" else k + "_" + mode
            for r in seal.rows(d, mode):
                i, j = r["i"], r["turn"]
                z = sources[i]
                donor = z["donor"] if mode == "substitute" else i
                assert r["source"] == donor and r["query"] == c.digest(
                    z["questions"][j]
                )
                assert r["media"] == sources[donor]["images"].get(
                    "jpeg" if mode == "jpeg" else "clean"
                )
                assert z["lang"] == r["scope"]
                yield row(
                    r["scope"],
                    label,
                    z["group"],
                    i,
                    j,
                    **exchange_scores(qas[i][j], r["scope"], r),
                )


def retention(runs, small, big, earlier, loc, images, answers, scorer):
    inverse = {j: i for i, j in loc.items()}
    assert len(inverse) == 100
    reference = {}
    for r in tm.s.rows(small, tm.TABLE):
        if r["arm"] == "words" and r["mode"] in ("archive", "clean"):
            key = (r["mode"], r["index"], r["turn"])
            assert key not in reference
            reference[key] = r
    assert len(reference) == 8383
    for mode in e.EXTRA:
        old = "clean" if mode == "coqa" else mode
        number = 0
        streams = [
            tm.seal.rows(earlier["words"], old),
            *(seal.rows(runs[k], mode) for k in s.ARMS),
        ]
        for r, *records in zip(*streams, strict=True):
            i, j = r["index"], r["turn"]
            a = answers[i]
            if mode == "archive":
                assert images[loc[i], j] == (r["media"], r["query"])
            prev = reference[old, i, j]
            assert prev["valid"] == admitted(r)
            for k, p in zip(("words", *s.ARMS), [r, *records], strict=True):
                if k != "words":
                    assert (p["i"], p["turn"], p["scope"]) == (i, j, r["domain"])
                    assert (r["media"], r["query"]) == (p["media"], p["query"])
                assert a["domain"] == r["domain"] and p["source"] == i
                usable = admitted(p)
                metrics = tm.metrics(
                    scorer.compute_turn_score(a["id"], 1 + j, p.get("text") or ""),
                    usable,
                )
                if k == "words":
                    assert all(abs(metrics[z] - prev[z]) < 1e-12 for z in metrics)
                yield row(
                    mode, k, i, i, j, domain=a["domain"], usable=usable, **metrics
                )
            number += 1
        assert number == (7983 if mode == "coqa" else 400)
    for r in t.rows(big, previous.ROWS):
        if r["mode"] == "intact":
            i = inverse[r["i"]]
            assert answers[i]["domain"] == r["domain"]
            yield row(
                "archive",
                COMP,
                i,
                i,
                r["turn"],
                domain=r["domain"],
                f1=r["f1"],
                em=r["em"],
                usable=bool(r["usable"]),
            )


def material(opened):
    runs, pages, *verified = opened
    yield from fresh(runs, pages)
    yield from retention(runs, *verified)


def mean(data):
    return sum(data) / len(data) if data else None


def summary(rows):
    if not rows:
        return None
    counts = dict(
        groups=len({r["group"] for r in rows}),
        pages=len({r["i"] for r in rows}),
        n=len(rows),
        usable=sum(r["usable"] for r in rows),
        f1=mean([r["f1"] for r in rows]),
        em=mean([r["em"] for r in rows]),
    )
    if "negative" in rows[0]:
        declines = [r for r in rows if r["negative"]]
        answers = [r for r in rows if r["negative"] is False]
        refused = sum(r["reject"] for r in rows)
        joint = sum(r["reject"] for r in declines)
        counts.update(
            negatives=len(declines),
            answers=len(answers),
            missing=sum(r["missing"] for r in rows),
            declined=refused,
            right_declines=joint,
            recall=joint / len(declines) if declines else None,
            precision=joint / refused if refused else None,
            positive_f1=mean([r["f1"] for r in answers]),
            positive_em=mean([r["em"] for r in answers]),
        )
    return counts


def describe(rows):
    out = {
        "all": summary(rows),
        "first": summary([r for r in rows if not r["turn"]]),
        "later": summary([r for r in rows if r["turn"]]),
    }
    if "domain" in rows[0]:
        out["by_source"] = {
            k: summary([r for r in rows if r["domain"] == k]) for k in tm.GROUPS
        }
    return out


def plan(panel):
    if panel in e.EXTRA:
        for k in s.ARMS:
            yield k, "words"
            if panel == "archive":
                yield k, COMP
        yield "shared", "tagged"
    else:
        for k in s.ARMS:
            yield k, "joint"
            yield k, k + "_substitute"
            yield k, k + "_jpeg"
            if panel == "en":
                yield k, k + "_alone"
        yield "shared", "tagged"
        yield "shared_jpeg", "tagged_jpeg"


def resample(base):
    identities = list(dict.fromkeys(r["group"] for r in base))
    idx = {a: j for j, a in enumerate(identities)}
    w = np.fromiter((idx[r["group"]] for r in base), dtype=np.int64)
    if "domain" in base[0]:
        domains = {r["group"]: r["domain"] for r in base}
        draw = link.sample([domains[k] for k in identities], tm.GROUPS, s.SEED, REPS)
    else:
        rng = np.random.Generator(np.random.PCG64(s.SEED))
        draw = rng.integers(len(idx), size=(REPS, len(idx)))
    patterns = np.zeros(draw.shape, dtype=np.int16)
    for q in range(draw.shape[0]):
        patterns[q] = np.bincount(draw[q], minlength=len(idx))
    return w, patterns.astype("f8")


def contrast(x, y, weights, later):
    def tag(r):
        return (r["i"], r["turn"], r["group"])

    assert list(map(tag, x)) == list(map(tag, y))
    idx, w = weights
    dif = np.array([a["f1"] - b["f1"] for a, b in zip(x, y, strict=True)])
    admit = np.asarray([not later or bool(z["turn"]) for z in x])
    diff = dif[admit]
    if not len(diff):
        return None
    cnt = np.bincount(idx[admit], minlength=w.shape[1])
    sums = np.bincount(idx[admit], weights=diff, minlength=w.shape[1])
    n = w @ cnt
    vals = (w @ sums)[n > 0] / n[n > 0]
    return dict(
        n=len(diff),
        groups=int((cnt != 0).sum()),
        draws=len(vals),
        delta=float(diff.mean()),
        more=int((diff > 0).sum()),
        less=int((diff < 0).sum()),
        interval=np.percentile(vals, [2.5, 97.5], method="linear").tolist(),
    )


def summarize(records):
    metrics = {}
    paired = {}
    for tag in PANELS:
        arms = defaultdict(list)
        for r in records:
            if r["panel"] == tag:
                arms[r["label"]].append(r)
        assert set(arms) == set(expected(tag))
        for data in arms.values():
            data.sort(key=lambda r: (r["i"], r["turn"]))
            assert len(data) == len({(r["i"], r["turn"]) for r in data})
        weights = resample(arms["shared"])
        metrics[tag] = {k: describe(data) for k, data in arms.items()}
        paired[tag] = {
            x + "-" + y: {
                kind: contrast(arms[x], arms[y], weights, kind == "later")
                for kind in ("all", "later")
            }
            for x, y in plan(tag)
        }
    return metrics, paired


def decision(scores, paired):
    def lower(a, key, kind="all"):
        panel = paired[a][key][kind]
        return panel["interval"][0] if panel else -1.0

    labels = PANELS[:2]

    def clean(k, arm):
        return scores[k][arm]["all"]

    number = {k: clean(k, "shared") for k in labels}
    coverage = {
        k: d["groups"] >= 32 and min(d["answers"], d["negatives"]) >= 24
        for k, d in number.items()
    }

    def checks(a):
        out = dict(coverage=all(coverage.values()))
        for k in (*labels, "coqa"):
            marks = clean(k, a)
            out[k + "_usable"] = marks["usable"] >= 0.95 * marks["n"]
            out[k + "_score"] = marks["f1"] > (0.55 if k == "zh" else 0.40)
            if k in labels:
                out[k + "_sensitive"] = lower(k, a + "-" + a + "_substitute") > 0
                out[k + "_refusal"] = (marks["recall"] or 0) >= 0.4
            out[k + "_retain"] = (
                lower(k, a + ("-words" if k == "coqa" else "-joint")) > -0.03
            )
        return out

    conditions = {a: checks(a) for a in s.ARMS}
    choice = next(
        (a for a in ("shared", "tagged") if all(conditions[a].values())), None
    )
    return dict(
        coverage=coverage,
        eligible=conditions,
        application=choice,
        advantage=all(coverage.values())
        and all(lower(z, "shared-tagged") > 0 for z in labels),
        history={
            a: coverage["en"] and lower("en", a + "-" + a + "_alone", "later") > 0
            for a in s.ARMS
        },
    )


def main(pin, native, companion):
    assert __debug__
    now, b = s.begin(
        "result",
        s.path("seal"),
        tm.s.path("check"),
        t.path("check"),
        s.R / "grade.py",
        s.R / "seal.py",
        s.R / "roster.py",
        tm.s.R / "grade.py",
        tm.s.R / "link.py",
        tm.s.R / "census.py",
        t.R / "score.py",
        t.R / "study.py",
        s.old.R / "reserve.py",
        c.check(tm.d.DEV, tm.d.d.DEV),
        c.check(tm.d.SCORER, tm.d.PIN),
    )
    opened = authenticate(pin, native, companion)
    c.verify(src.q.SRCS)
    b.update(src.q.SRCS)
    records = list(material(opened))
    metrics, pairs = summarize(records)
    result = decision(metrics, pairs)
    assert (
        len(records)
        == sum(
            v["questions"] for z in opened[0].values() for v in z["profile"].values()
        )
        + 7983
        + 800
    )
    print(result, flush=True)
    files = {TABLE: c.rows(s.W / TABLE, records)}
    s.finish(
        "result",
        now,
        b,
        seal=pin,
        native=native,
        companion=companion,
        decision=result,
        scores=metrics,
        pairs=pairs,
        files=files,
        seed=s.SEED,
        draws=REPS,
        n=len(records),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
