"""Score the complete output, including unavailable documents and unknown marks."""

from __future__ import annotations
from collections import Counter, defaultdict
from itertools import chain
import re
import string
import sys
from zipfile import ZipFile

import numpy as np

from . import study as s, papers, infer
from .study import c

LEDGER = "scores.jsonl.gz"
MEASURES = (
    "hit1",
    "hit3",
    "hit5",
    "reciprocal",
    "exact",
    "f1",
    "joint_exact",
    "joint_f1",
)
ROUTING = MEASURES[:4]
LOOK = ("match", "joint", "predict")
N = 10000
DELETE = str.maketrans("", "", string.punctuation)
ARTICLE = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def tokens(x):
    return ARTICLE.sub(" ", x.lower().translate(DELETE)).split()


def agreement(x, t):
    a = tokens(x)
    b = tokens(t)
    if not a or not b:
        return (int(a == b), float(a == b))
    same = sum((Counter(a) & Counter(b)).values())
    return int(a == b), 2 * same / (len(a) + len(b))


def reference(d, fields):
    r = d["answer"]
    choices = []
    if r.get("unanswerable"):
        choices.append(("missing", "unanswerable"))
    if r.get("extractive_spans"):
        choices.append(("extract", " ".join(r["extractive_spans"])))
    if r.get("free_form_answer"):
        choices.append(("free", r["free_form_answer"]))
    if r.get("yes_no") is not None:
        choices.append(("binary", "yes" if r["yes_no"] else "no"))
    if len(choices) > 1:
        raise ValueError("Conflicting categories in one reference")
    kind, target = choices[0] if choices else ("blank", "")
    raw = [v for v in r["evidence"] if v]
    accepted = papers.matches(fields, raw)
    return dict(
        kind=kind,
        target=target,
        valid=bool(target.strip()),
        sites=accepted,
        figure=any(v.startswith("FLOAT SELECTED") for v in raw),
        incomplete=any(
            not v.startswith("FLOAT SELECTED") and v not in fields for v in raw
        ),
    )


def rank(g, record, name, archive):
    if record["query"]["failure"]:
        assert not record["rank"][name]
        return []
    scores = np.frombuffer(archive.read(record["scores"][name]), "<f4")
    assert len(scores) == len(g["regions"])
    fields = {}
    for j in sorted(range(len(scores)), key=lambda j: (-float(scores[j]), j)):
        item = g["regions"][j]
        if item["failure"] is None:
            fields.setdefault(item["parent"], j)
    assert list(fields.values())[:5] == [u["location"] for u in record["rank"][name]]
    return list(fields)


def quality(fields, sites):
    first = next((j for j, k in enumerate(fields, 1) if k in sites), None)
    return {
        **{"hit" + str(m): int(first is not None and first <= m) for m in (1, 3, 5)},
        "reciprocal": 0.0 if first is None else 1.0 / first,
    }


def delivered(x, first, refs):
    readable = bool(x and not x["error"] and x["text"] and x["text"].strip())
    out = dict(
        kind=x["kind"] if x and not x["error"] else "missing",
        valid=bool(readable),
        first=first,
        original=x.get("original") if x else None,
        display=x.get("display") if x else None,
        exact=0,
        f1=0.0,
        joint_exact=0,
        joint_f1=0.0,
        unanswerable=0,
    )
    if readable:
        out["unanswerable"] = int(tokens(x["text"]) == ["unanswerable"])
        for obs in refs:
            if obs["valid"]:
                em, f1 = agreement(x["text"], obs["target"])
                for k, v in [("exact", em), ("f1", f1)]:
                    out[k] = max(out[k], v)
                    if first in obs["sites"]:
                        out["joint_" + k] = max(out["joint_" + k], v)
    return out


def authorized(pin):
    receipt = s.read("seal", pin)
    assert receipt["verified"] and set(receipt["runs"]) == set(s.MEDIA)
    roster = s.read("roster", receipt["roster"])
    runs = {}
    for v, h in receipt["runs"].items():
        tag = infer.stem(v)
        r = s.read(tag, h)
        assert (r["models"], r["roster"], r["system"]) == (
            receipt["models"],
            receipt["roster"],
            receipt["system"],
        )
        for x in ("archive.zip", "index.jsonl.gz"):
            s.file(r, tag + "/" + x)
        runs[v] = r
    return receipt, roster, runs


def ledger(roster, run):
    members, origin = papers.original("dev")
    assert members == roster["members"]["dev"]
    training = set()
    questions = set()
    for row in s.rows(roster, papers.path("train")):
        questions.update(papers.clean(q["body"]) for q in row["questions"])
        current = defaultdict(list)
        for f, a, v in row["locations"]:
            current[f].append(v)
        training.update(papers.clean("".join(raw)) for raw in current.values())
    tag = run["stage"]
    with ZipFile(s.file(run, tag + "/archive.zip")) as z:
        rows = s.rows(run, tag + "/index.jsonl.gz")
        src = s.rows(roster, papers.path("dev"))
        for i, ((key, r), field, g) in enumerate(
            zip(origin.items(), src, rows, strict=True)
        ):
            assert g["id"] == field["id"] == c.digest(key)
            paper = papers.fields(r)
            names = defaultdict(list)
            for j, v in enumerate(paper):
                names[v].append(j)
            size = sum(map(len, paper))
            assert len(paper) == g["fields"]
            usable = {w["parent"] for w in g["regions"] if w["failure"] is None}
            for j, (row, info, t) in enumerate(
                zip(r["qas"], g["queries"], field["questions"], strict=True)
            ):
                assert c.digest(row["question_id"]) == t["key"] == info["key"]
                assert (
                    j == t["at"] == info["at"]
                    and papers.coqa.ink(row["question"]) == t["body"]
                )
                refs = [reference(obs, names) for obs in row["answers"]]
                sites = set(chain.from_iterable(v["sites"] for v in refs))
                assigned = {v["kind"] for v in refs}
                other = info["other"]
                visible = bool(sites & usable) and not info["query"]["failure"]
                repeated = {k for k in sites if papers.clean(paper[k]) in training}
                meta = dict(
                    serial=i,
                    id=g["id"],
                    index=j,
                    marks=size,
                    field_count=len(paper),
                    group=len(r["qas"]),
                    prompt=t["key"],
                    repeat=papers.clean(t["body"]) in questions,
                    annotation_count=len(refs),
                    annotation_types=dict(Counter(z["kind"] for z in refs)),
                    kind=next(iter(assigned))
                    if len(assigned) == 1
                    else ("mixed" if assigned else "none"),
                    sites=sorted(sites),
                    shared=len(repeated),
                    mapped=bool(sites),
                    blanks=sum(not z["valid"] for z in refs),
                    visible=visible,
                    partial=any(z["incomplete"] for z in refs),
                    figure=any(z["figure"] for z in refs),
                    unavailable=sum(not z["sites"] for z in refs),
                    human_abstention="missing" in assigned,
                    rotation=other,
                    query_error=info["query"]["failure"],
                )
                assert all(0 <= q < len(paper) for q in sites)
                scored = {}
                for name in s.READERS:
                    choices = rank(g, info, name, z)
                    selected = info["rank"][name]
                    result = quality(choices, sites)
                    call = (
                        info["calls"].get(str(selected[0]["location"]))
                        if selected
                        else None
                    )
                    result.update(
                        delivered(call, choices[0] if choices else None, refs)
                    )
                    if other is not None:
                        donor = g["queries"][other]
                        assert donor["query"]["ink"] != info["query"]["ink"]
                        result["exchanged"] = quality(rank(g, donor, name, z), sites)
                    assert (
                        result["joint_f1"] <= result["f1"]
                        and result["joint_f1"] <= result["hit1"]
                    )
                    scored[name] = result
                yield meta | dict(arms=scored)


def parts(items):
    yield "all", items
    for key in ("mapped", "visible", "human_abstention", "figure", "partial", "repeat"):
        yield key, [r for r in items if r[key]]
    for category in sorted(set(z["kind"] for z in items)):
        yield "type_" + category, [r for r in items if r["kind"] == category]
    yield "unseen_question", [z for z in items if not z["repeat"]]
    yield "new_field", [z for z in items if z["mapped"] and not z["shared"]]
    yield (
        "both_unseen",
        [z for z in items if z["mapped"] and not z["shared"] and not z["repeat"]],
    )
    yield "three_or_more", [z for z in items if z["group"] >= 3]
    yield "longer_than_page", [z for z in items if z["marks"] > 4096]
    yield "within_page", [z for z in items if z["marks"] <= 4096]
    yield "above_25k", [z for z in items if z["marks"] > 25000]
    yield "unprintable", [z for z in items if z["query_error"]]
    yield "eligible_swap", [z for z in items if z["rotation"] is not None]


def aggregate(rows):
    n = len(rows)
    count = dict(
        questions=n,
        papers=len({r["id"] for r in rows}),
        mapped=sum(r["mapped"] for r in rows),
        visible=sum(r["visible"] for r in rows),
        rotate=sum(r["rotation"] is not None for r in rows),
        no_match=sum(not r["mapped"] for r in rows),
        repeated_field=sum(r["shared"] > 0 for r in rows),
        repeated_question=sum(r["repeat"] for r in rows),
        annotations=sum(r["annotation_count"] for r in rows),
        annotation_types=sum(
            (Counter(r["annotation_types"]) for r in rows), start=Counter()
        ),
        unmapped_annotations=sum(r["unavailable"] for r in rows),
        blanks=sum(r["blanks"] for r in rows),
    )
    if not n:
        return count
    scores = {}
    for a in s.READERS:
        values = [r["arms"][a] for r in rows]
        ex = [u["exchanged"] for u in values if "exchanged" in u]
        scores[a] = dict(
            counts={k: sum(z[k] for z in values) for k in MEASURES},
            means={k: sum(z[k] for z in values) / n for k in MEASURES},
            sources=Counter(z["kind"] for z in values),
            usable=sum(z["valid"] for z in values),
            abstain=sum(z["unanswerable"] for z in values),
            abstain_agreement=sum(
                bool(z["unanswerable"]) == row["human_abstention"] and z["valid"]
                for z, row in zip(values, rows, strict=True)
            ),
            exchanged={k: sum(v[k] for v in ex) / len(ex) for k in ROUTING}
            if ex
            else None,
        )
    return count | dict(scores=scores)


def draws(articles):
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    sample = rng.integers(articles, size=(N, articles))
    out = np.zeros((N, articles), np.float64)
    np.add.at(out, (np.arange(N)[:, None], sample), 1.0)
    assert (out.sum(1) == articles).all()
    return out


def comparisons():
    for a in s.READERS:
        yield a, "exchanged"
    for a in s.TREATMENTS:
        yield a, "bm25"
    for a in s.TREATMENTS[1:]:
        yield a, "match"
    for a in ("joint", "displaced"):
        yield "predict", a


def contrast(rows, weights):
    out = {}
    for a, b in comparisons():
        swap = b == "exchanged"
        selected = [z for z in rows if not swap or z["rotation"] is not None]
        names = ROUTING if swap else MEASURES
        data = np.zeros((weights.shape[1], len(names) + 1), np.float64)
        for z in selected:
            first = z["arms"][a]
            next_ = first["exchanged"] if swap else z["arms"][b]
            data[z["serial"]] += [1.0, *[first[k] - next_[k] for k in names]]
        totals = data.sum(0)
        sampled = weights @ data
        assert totals[0] and (sampled[:, 0] > 0).all()
        intervals = np.quantile(
            sampled[:, 1:] / sampled[:, 0:1], [0.025, 0.975], axis=0, method="linear"
        )
        out[a + "-" + b] = dict(
            n=len(selected),
            **{
                k: dict(
                    delta=float(totals[i + 1] / totals[0]), ci=intervals[:, i].tolist()
                )
                for i, k in enumerate(names)
            },
        )
    return out


def decide(reports, comparisons, certificate):
    def beats(a, b, mode, key="hit5", limit=0.0):
        return comparisons[mode][a + "-" + b][key]["ci"][0] > limit

    prediction = all(
        beats("predict", b, v) for v in s.MEDIA for b in ("joint", "displaced")
    )
    choice = None
    rules = {}
    for a in LOOK:
        tests = {}
        for v in s.MEDIA:
            t = reports[v]["all"]["scores"]
            tests[v] = dict(
                count=t[a]["means"]["hit5"] > 0.40,
                baseline=beats(a, "bm25", v),
                rotation=beats(a, "exchanged", v),
                protect=beats(a, "bm25", v, "joint_f1", -0.02),
            )
        rules[a] = tests
        if not choice and all(all(u.values()) for u in tests.values()):
            choice = a
    suggest = bool(
        choice
        and certificate["verified"]
        and certificate["system"]["task"] != "diagnostic"
        and all(beats(choice, "bm25", v, "joint_f1") for v in s.MEDIA)
    )
    return dict(
        predictive=prediction, locator=choice, short_replies=suggest, criteria=rules
    )


def main(pin):
    t, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "seal.py",
        s.path("seal"),
        c.check(s.ARCHIVE, s.SOURCE),
    )
    assert __debug__
    certificate, cfg, runs = authorized(pin)
    weights = draws(cfg["counts"]["dev"]["papers"])
    reports = {}
    contrasts = {}
    files = {}
    for v in s.MEDIA:
        rows = list(ledger(cfg, runs[v]))
        assert len(rows) == cfg["counts"]["dev"]["questions"]
        key = v + "-" + LEDGER
        files[key] = c.rows(s.W / key, rows)
        reports[v] = {k: aggregate(q) for k, q in parts(rows)}
        contrasts[v] = contrast(rows, weights)
        print(
            v,
            len(rows),
            {
                k: round(val["means"]["hit5"], 5)
                for k, val in reports[v]["all"]["scores"].items()
            },
            flush=True,
        )
    decision = decide(reports, contrasts, certificate)
    print(
        "selection",
        decision["locator"],
        decision["predictive"],
        decision["short_replies"],
        flush=True,
    )
    s.finish(
        "result",
        t,
        b,
        seal=pin,
        files=files,
        reports=reports,
        intervals=contrasts,
        decision=decision,
        draws=N,
        seed=s.SEED,
        weights=c.digest(weights.astype("<u2").tobytes()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
